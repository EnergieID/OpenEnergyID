"""Tests for the PV and consumption forecasts, on synthetic data."""

import numpy as np
import pandas as pd
import pytest

from openenergyid.forecast import (
    LoadForecaster,
    clear_sky_envelope,
    generate_pv_forecast,
)
from openenergyid.forecast.load import WARM_UP_DAYS
from openenergyid.forecast.pv import _downscale_pv

TZ = "Europe/Brussels"


def _pv_hourly(days: int = 120, start: str = "2025-03-01") -> pd.Series:
    """Hourly PV of a 4 kWp system with cloudy and sunny days."""
    index = pd.date_range(start, periods=24 * days, freq="1h", tz=TZ)
    hour = np.asarray(index.hour)
    day = np.arange(len(index)) // 24
    clearness = 0.3 + 0.7 * (np.sin(day * 2.3) ** 2)
    return pd.Series(np.clip(np.sin((hour - 6) / 14 * np.pi), 0, None) * 3.0 * clearness, index)


def _load(days: int = 42, start: str = "2025-03-03") -> pd.Series:
    """Quarter-hourly consumption with an evening peak, more on weekends."""
    index = pd.date_range(start, periods=96 * days, freq="15min", tz=TZ)
    hour = np.asarray(index.hour)
    weekend = np.asarray(index.dayofweek >= 5)
    return pd.Series(0.1 + 0.3 * ((hour >= 18) & (hour < 21)) + 0.1 * weekend, index)


class TestPvForecast:
    def test_envelope_bounds_the_production(self) -> None:
        pv = _pv_hourly()
        envelope = clear_sky_envelope(pv, TZ)

        assert (envelope >= 0).all()
        assert (pv <= envelope * 1.0001).mean() > 0.9

    def test_forecast_is_plausible(self) -> None:
        pv = _pv_hourly()
        forecast = generate_pv_forecast(pv, TZ, rng=1)

        assert list(forecast.columns) == ["day0", "day1"]
        assert forecast.index.equals(pv.index)
        assert (forecast >= 0).all().all()
        assert (forecast.loc[pv == 0] == 0).all().all()
        for lead in ("day0", "day1"):
            error = (forecast[lead] - pv).abs().sum() / pv.sum()
            assert 0.05 < error < 0.6
            assert forecast[lead].sum() == pytest.approx(pv.sum(), rel=0.1)

    def test_the_seed_makes_it_reproducible(self) -> None:
        pv = _pv_hourly(days=30)

        pd.testing.assert_frame_equal(
            generate_pv_forecast(pv, TZ, rng=5), generate_pv_forecast(pv, TZ, rng=5)
        )
        assert not generate_pv_forecast(pv, TZ, rng=5).equals(generate_pv_forecast(pv, TZ, rng=6))

    def test_downscale_keeps_hour_totals_and_never_makes_consumption_negative(self) -> None:
        pv_hourly = _pv_hourly(days=7)
        index = pd.date_range(pv_hourly.index[0], periods=96 * 7, freq="15min", tz=TZ)
        injection = pd.Series(
            np.repeat(pv_hourly.to_numpy() * 0.6, 4)
            / 4
            * (1 + 0.5 * np.sin(np.arange(len(index)))),
            index,
        ).clip(lower=0)
        offtake = pd.Series(0.05, index)

        pv = _downscale_pv(pv_hourly, offtake, injection)

        np.testing.assert_allclose(pv.resample("1h").sum().to_numpy(), pv_hourly.to_numpy())
        assert (offtake + pv - injection >= -1e-9).all()


class TestLoadForecast:
    def test_warm_up_days_forecast_the_actual_load(self) -> None:
        load = _load()
        forecaster = LoadForecaster(load, TZ)
        stop = 96 * WARM_UP_DAYS

        np.testing.assert_array_equal(forecaster.forecast(0, stop), load.to_numpy()[:stop])

    def test_learns_a_repeating_week(self) -> None:
        load = _load()
        forecaster = LoadForecaster(load, TZ)
        issue = 96 * 35  # a Monday, five weeks in

        forecast = forecaster.forecast(issue, issue + 96 * 2)

        np.testing.assert_allclose(forecast, load.to_numpy()[issue : issue + 96 * 2], atol=1e-9)

    def test_does_not_look_ahead(self) -> None:
        load = _load()
        changed = load.copy()
        changed.iloc[96 * 30 :] *= 3
        issue = 96 * 30

        np.testing.assert_allclose(
            LoadForecaster(load, TZ).forecast(issue, issue + 96),
            LoadForecaster(changed, TZ).forecast(issue, issue + 96),
        )

    @pytest.mark.parametrize("days", [(1,), (21,), (19, 20, 21)])
    def test_a_gap_does_not_change_later_forecasts(self, days) -> None:
        load = _load()
        gappy = load.copy()
        gappy[np.isin(np.arange(len(load)) // 96, days)] = np.nan
        whole, holed = LoadForecaster(load, TZ), LoadForecaster(gappy, TZ)

        for day in range(22, 42):
            issue = 96 * day
            np.testing.assert_allclose(
                holed.forecast(issue, issue + 96), whole.forecast(issue, issue + 96), atol=1e-9
            )

    def test_the_first_days_forecast_something_in_a_gap(self) -> None:
        load = _load()
        load.iloc[96 * 2 : 96 * 3] = np.nan

        assert LoadForecaster(load, TZ).forecast(96 * 2, 96 * 3).min() > 0

    def test_respects_the_cap(self) -> None:
        load = _load()
        forecaster = LoadForecaster(load, TZ, cap=0.2)

        assert forecaster.forecast(96 * 20, 96 * 22).max() <= 0.2
