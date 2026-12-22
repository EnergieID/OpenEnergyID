import asyncio
import datetime as dt

import pandas as pd
import pytest
from pydantic import ValidationError

from openenergyid import const
from openenergyid.models import TimeDataFrame
from openenergyid.pvsim.pvlib import main as pvlib_main_module
from openenergyid.pvsim.pvlib.main import PVLibSimulationInput, PVLibSimulator
from openenergyid.pvsim.pvlib.models import to_pv
from openenergyid.pvsim.pvlib.weather import (
    monthly_scaling_factors,
    prepare_supplied_weather,
)
from openenergyid.sim.years import simulate_year


def _hourly_weather(
    start: str, end: str, tz: str = "UTC", ghi: float = 300.0, **columns: float
) -> pd.DataFrame:
    """Hourly weather, each value the mean of the hour ending at its timestamp."""
    index = pd.date_range(
        pd.Timestamp(start, tz=tz) + pd.Timedelta(hours=1), pd.Timestamp(end, tz=tz), freq="1h"
    )
    values = {"ghi": ghi, "dni": ghi * 1.2, "dhi": ghi * 0.4, **columns}
    return pd.DataFrame({name: float(value) for name, value in values.items()}, index=index)


def _payload(start: str, end: str, tz: str = "UTC", **extra) -> dict:
    return {
        "type": "pvlibsimulation",
        "start": start,
        "end": end,
        "modelchain": {
            "type": "quickscan",
            "system": {
                "p_inverter": 3000,
                "p_module": 400,
                "arrays": [
                    {
                        "mount": {"kind": "fixed", "surface_tilt": 35, "surface_azimuth": 180},
                        "modules_per_string": 6,
                    }
                ],
            },
            "location": {"latitude": 51.2, "longitude": 4.4, "tz": tz},
        },
        **extra,
    }


def _input(start: str, end: str, weather: pd.DataFrame | None, tz: str = "UTC", **extra):
    if weather is not None:
        extra["weather"] = TimeDataFrame.from_pandas(weather).model_dump(mode="json")
    return PVLibSimulationInput.model_validate(_payload(start, end, tz, **extra))


def _monthly_sums(energy: pd.Series) -> pd.Series:
    index = pd.DatetimeIndex(energy.index)
    return energy.groupby(index.tz_localize(None).to_period("M")).sum()


# --- preparing the weather --------------------------------------------------------------


def test_constant_weather_gives_constant_quarter_hours() -> None:
    weather = prepare_supplied_weather(
        _hourly_weather("2024-06-01", "2024-06-02", temp_air=15.0),
        dt.date(2024, 6, 1),
        dt.date(2024, 6, 2),
        "UTC",
    )

    assert len(weather) == 96
    assert weather.index[0] == pd.Timestamp("2024-06-01 00:00", tz="UTC")
    assert weather.index[-1] == pd.Timestamp("2024-06-01 23:45", tz="UTC")
    assert (weather["ghi"] == 300.0).all()
    assert (weather["temp_air"] == 15.0).all()


def test_each_hour_is_centred_on_its_interval() -> None:
    hourly = _hourly_weather("2024-06-01", "2024-06-02", ghi=0.0)
    hourly.loc[pd.Timestamp("2024-06-01 12:00", tz="UTC"), "ghi"] = 100.0  # 11:00-12:00

    ghi = prepare_supplied_weather(hourly, dt.date(2024, 6, 1), dt.date(2024, 6, 2), "UTC")["ghi"]

    assert ghi[pd.Timestamp("2024-06-01 11:30", tz="UTC")] == pytest.approx(100.0)
    assert ghi[pd.Timestamp("2024-06-01 11:15", tz="UTC")] == pytest.approx(75.0)
    assert ghi[pd.Timestamp("2024-06-01 11:00", tz="UTC")] == pytest.approx(50.0)
    assert ghi[pd.Timestamp("2024-06-01 12:00", tz="UTC")] == pytest.approx(50.0)
    assert ghi[pd.Timestamp("2024-06-01 12:30", tz="UTC")] == pytest.approx(0.0)


def test_local_period_across_a_dst_change() -> None:
    tz = "Europe/Brussels"
    weather = prepare_supplied_weather(
        _hourly_weather("2024-03-31", "2024-04-01", tz=tz),
        dt.date(2024, 3, 31),
        dt.date(2024, 4, 1),
        tz,
    )

    assert len(weather) == 92
    assert str(weather.index.tz) == tz
    before = weather.index.get_loc(pd.Timestamp("2024-03-31 01:45+01:00"))
    assert weather.index[before + 1].isoformat() == "2024-03-31T03:00:00+02:00"


def test_local_period_across_the_autumn_dst_change() -> None:
    tz = "Europe/Brussels"
    weather = prepare_supplied_weather(
        _hourly_weather("2024-10-27", "2024-10-28", tz=tz),
        dt.date(2024, 10, 27),
        dt.date(2024, 10, 28),
        tz,
    )

    assert len(weather) == 100
    assert weather.index.is_unique
    stamps = [stamp.isoformat() for stamp in weather.index]
    assert "2024-10-27T02:00:00+02:00" in stamps
    assert "2024-10-27T02:00:00+01:00" in stamps


def test_weather_beyond_the_period_is_ignored() -> None:
    weather = prepare_supplied_weather(
        _hourly_weather("2024-05-31", "2024-06-03"),
        dt.date(2024, 6, 1),
        dt.date(2024, 6, 2),
        "UTC",
    )

    assert len(weather) == 96


def test_short_gap_is_interpolated() -> None:
    hourly = _hourly_weather("2024-06-01", "2024-06-02")
    hourly = hourly.drop(hourly.index[5:8])  # three hours

    weather = prepare_supplied_weather(hourly, dt.date(2024, 6, 1), dt.date(2024, 6, 2), "UTC")

    assert not weather.isna().any().any()
    assert (weather["ghi"] == 300.0).all()


def test_long_gap_is_refused() -> None:
    hourly = _hourly_weather("2024-06-01", "2024-06-02")
    hourly.loc[hourly.index[5:9], "dhi"] = None  # four hours

    with pytest.raises(ValueError, match="lacks dhi for 4 hour"):
        prepare_supplied_weather(hourly, dt.date(2024, 6, 1), dt.date(2024, 6, 2), "UTC")


def test_missing_coverage_is_refused() -> None:
    hourly = _hourly_weather("2024-06-01", "2024-06-02").iloc[1:]

    with pytest.raises(ValueError, match="edge of the simulated period"):
        prepare_supplied_weather(hourly, dt.date(2024, 6, 1), dt.date(2024, 6, 2), "UTC")


def test_off_hour_timestamps_are_refused() -> None:
    hourly = _hourly_weather("2024-06-01", "2024-06-02")
    hourly.index = hourly.index - pd.Timedelta(minutes=30)

    with pytest.raises(ValueError, match="must be hourly"):
        prepare_supplied_weather(hourly, dt.date(2024, 6, 1), dt.date(2024, 6, 2), "UTC")


def test_partly_filled_optional_column_keeps_the_gap_rule() -> None:
    hourly = _hourly_weather("2024-06-01", "2024-06-02", temp_air=15.0)
    hourly.loc[hourly.index[5:9], "temp_air"] = None  # four hours

    with pytest.raises(ValueError, match="lacks temp_air for 4 hour"):
        prepare_supplied_weather(hourly, dt.date(2024, 6, 1), dt.date(2024, 6, 2), "UTC")


def test_empty_required_column_is_refused() -> None:
    hourly = _hourly_weather("2024-06-01", "2024-06-02")
    hourly["dhi"] = float("nan")

    with pytest.raises(ValueError, match="lacks dhi for 24 hour"):
        prepare_supplied_weather(hourly, dt.date(2024, 6, 1), dt.date(2024, 6, 2), "UTC")


# --- the input model --------------------------------------------------------------------


def test_missing_column_is_a_validation_error() -> None:
    weather = _hourly_weather("2024-06-01", "2024-06-02").drop(columns="dhi")

    with pytest.raises(ValidationError, match="lacks the column"):
        _input("2024-06-01", "2024-06-02", weather)


def test_unknown_column_is_a_validation_error() -> None:
    weather = _hourly_weather("2024-06-01", "2024-06-02", humidity=80.0)

    with pytest.raises(ValidationError, match="unknown column"):
        _input("2024-06-01", "2024-06-02", weather)


def test_long_gap_is_a_validation_error() -> None:
    weather = _hourly_weather("2024-06-01", "2024-06-02")
    weather = weather.drop(weather.index[5:9])

    with pytest.raises(ValidationError, match="at most 3 missing hours"):
        _input("2024-06-01", "2024-06-02", weather)


@pytest.mark.parametrize(
    ("normals", "message"),
    [
        ({13: 100.0}, "Months must be 1 to 12"),
        ({6: 0.0}, "must be positive"),
        ({7: 100.0}, "lacks month 6"),
    ],
)
def test_bad_normals_are_a_validation_error(normals: dict, message: str) -> None:
    weather = _hourly_weather("2024-06-01", "2024-06-02")

    with pytest.raises(ValidationError, match=message):
        _input("2024-06-01", "2024-06-02", weather, monthly_normal_ghi=normals)


def test_normals_without_weather_are_a_validation_error() -> None:
    with pytest.raises(ValidationError, match="requires weather"):
        _input("2024-06-01", "2024-06-02", None, monthly_normal_ghi={6: 150.0})


def test_input_round_trips_through_json() -> None:
    input_ = _input(
        "2024-06-01",
        "2024-06-02",
        _hourly_weather("2024-06-01", "2024-06-02"),
        monthly_normal_ghi={6: 150.0},
    )

    again = PVLibSimulationInput.model_validate_json(input_.model_dump_json())

    assert again == input_
    schema = PVLibSimulationInput.model_json_schema()
    assert "weather" in schema["properties"]
    assert "monthly_normal_ghi" in schema["properties"]


# --- the simulator ----------------------------------------------------------------------


def test_supplied_weather_is_not_downloaded(monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_download(**_):
        raise AssertionError("weather must not be downloaded")

    monkeypatch.setattr(pvlib_main_module, "get_weather", no_download)
    simulator = PVLibSimulator.from_pydantic(
        _input("2024-06-01", "2024-06-02", _hourly_weather("2024-06-01", "2024-06-02"))
    )

    asyncio.run(simulator.load_resources())
    energy = simulator.simulate()

    assert len(energy) == 96
    assert energy.sum() > 0


@pytest.mark.parametrize("empty", ["temp_air", "wind_speed"])
def test_empty_optional_column_counts_as_left_out(empty: str) -> None:
    columns = {"temp_air": 5.0, "wind_speed": 3.0}
    hourly = _hourly_weather("2024-06-01", "2024-06-02", **columns)
    hourly[empty] = float("nan")

    def simulate(weather: pd.DataFrame) -> pd.Series:
        return PVLibSimulator.from_pydantic(_input("2024-06-01", "2024-06-02", weather)).simulate()

    pd.testing.assert_series_equal(simulate(hourly), simulate(hourly.drop(columns=empty)))


def test_simulator_refuses_weather_that_is_not_quarter_hourly() -> None:
    input_ = _input("2024-06-01", "2024-06-02", None)
    modelchain = to_pv(input_.modelchain)

    with pytest.raises(ValueError, match="15-minute"):
        PVLibSimulator(
            input_.start,
            input_.end,
            modelchain,
            weather=_hourly_weather("2024-06-01", "2024-06-02"),
        )


@pytest.mark.parametrize(
    ("start", "end"), [("2024-03-31", "2024-04-01"), ("2024-10-27", "2024-10-28")]
)
def test_simulator_accepts_quarter_hours_across_a_dst_change(start: str, end: str) -> None:
    tz = "Europe/Brussels"
    input_ = _input(start, end, None, tz)
    weather = prepare_supplied_weather(
        _hourly_weather(start, end, tz=tz), input_.start, input_.end, tz
    )

    simulator = PVLibSimulator(input_.start, input_.end, to_pv(input_.modelchain), weather=weather)

    assert len(simulator.simulate()) == len(weather)


def test_monthly_scaling_factors_compare_with_the_normal() -> None:
    hourly = pd.concat(
        [
            _hourly_weather("2024-07-01", "2024-08-01", ghi=220.0),
            _hourly_weather("2024-08-01", "2024-09-01", ghi=200.0),
        ]
    )
    july_actual = 220.0 * 24 * 31 / 1000
    august_actual = 200.0 * 24 * 31 / 1000

    factors = monthly_scaling_factors(
        hourly,
        {7: july_actual / 1.1, 8: august_actual},
        dt.date(2024, 7, 1),
        dt.date(2024, 9, 1),
        "UTC",
    )

    assert factors[pd.Period("2024-07", "M")] == pytest.approx(1 / 1.1)
    assert factors[pd.Period("2024-08", "M")] == pytest.approx(1.0)


def test_partial_month_is_compared_pro_rata() -> None:
    hourly = _hourly_weather("2024-07-16", "2024-08-01", ghi=100.0)
    covered = 100.0 * 24 * 16 / 1000
    normal = covered * 31 / 16 * 0.9  # a full normal July is 10 % darker

    factors = monthly_scaling_factors(
        hourly, {7: normal}, dt.date(2024, 7, 16), dt.date(2024, 8, 1), "UTC"
    )

    assert factors == {pd.Period("2024-07", "M"): pytest.approx(0.9)}


def test_normals_scale_production_per_month() -> None:
    hourly = pd.concat(
        [
            _hourly_weather("2024-07-30", "2024-08-01", ghi=220.0),
            _hourly_weather("2024-08-01", "2024-08-03", ghi=200.0),
        ]
    )
    july_normal = 220.0 * 24 * 31 / 1000 / 1.1
    august_normal = 200.0 * 24 * 31 / 1000

    def simulate(**extra) -> pd.Series:
        input_ = _input("2024-07-30", "2024-08-03", hourly, **extra)
        return PVLibSimulator.from_pydantic(input_).simulate()

    unscaled = _monthly_sums(simulate())
    scaled = _monthly_sums(simulate(monthly_normal_ghi={7: july_normal, 8: august_normal}))

    assert scaled[pd.Period("2024-07", "M")] == pytest.approx(
        unscaled[pd.Period("2024-07", "M")] / 1.1
    )
    assert scaled[pd.Period("2024-08", "M")] == pytest.approx(unscaled[pd.Period("2024-08", "M")])


def test_scaling_carries_into_degraded_years() -> None:
    hourly = _hourly_weather("2024-06-01", "2024-06-03", ghi=250.0)
    normal = 250.0 * 24 * 30 / 1000 / 1.25
    input_ = _input(
        "2024-06-01",
        "2024-06-03",
        hourly,
        monthly_normal_ghi={6: normal},
        degradation_rate=0.01,
    )
    simulator = PVLibSimulator.from_pydantic(input_)
    year_one = simulator.result_as_frame()
    unscaled = PVLibSimulator.from_pydantic(
        _input("2024-06-01", "2024-06-03", hourly)
    ).simulation_results
    ex_ante = pd.DataFrame({const.ELECTRICITY_DELIVERED: 0.0}, index=year_one.index, dtype=float)

    year_two = simulate_year(ex_ante, [year_one], [input_], year=2)

    assert year_two[const.ELECTRICITY_PRODUCED].sum() == pytest.approx(unscaled.sum() / 1.25 * 0.99)
