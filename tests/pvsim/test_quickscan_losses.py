import pandas as pd
import pytest
from pvlib.location import Location
from pvlib.pvsystem import pvwatts_losses

from openenergyid.pvsim.pvlib.main import PVLibSimulationInput, PVLibSimulator
from openenergyid.pvsim.pvlib.quickscan import QUICKSCAN_LOSSES_PARAMETERS


def _input(**modelchain_overrides) -> PVLibSimulationInput:
    modelchain = {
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
        "location": {"latitude": 51.2, "longitude": 4.4, "tz": "Europe/Brussels"},
    }
    system_overrides = modelchain_overrides.pop("system", {})
    modelchain.update(modelchain_overrides)
    modelchain["system"].update(system_overrides)
    return PVLibSimulationInput.model_validate(
        {
            "type": "pvlibsimulation",
            "start": "2024-06-01",
            "end": "2024-06-02",
            "modelchain": modelchain,
        }
    )


def _clear_sky_weather() -> pd.DataFrame:
    index = pd.date_range("2024-06-01", periods=96, freq="15min", tz="UTC")
    weather = Location(51.2, 4.4).get_clearsky(index)
    weather["temp_air"] = 20.0
    weather["wind_speed"] = 2.0
    return weather


def _energy(input_: PVLibSimulationInput) -> float:
    simulator = PVLibSimulator.from_pydantic(input_)
    simulator.weather = _clear_sky_weather()
    return float(simulator.simulate().sum())


def test_quickscan_applies_pvwatts_losses_by_default():
    input_ = _input()
    assert input_.modelchain.losses_model == "pvwatts"
    assert input_.modelchain.system.losses_parameters == QUICKSCAN_LOSSES_PARAMETERS

    with_losses = _energy(input_)
    without_losses = _energy(_input(losses_model="no_loss"))

    # Losses act on DC power; the PVWatts inverter efficiency curve is not linear,
    # so the AC ratio is close to, not exactly, the DC loss factor
    expected = 1 - pvwatts_losses(**QUICKSCAN_LOSSES_PARAMETERS) / 100
    assert with_losses / without_losses == pytest.approx(expected, abs=0.01)


def test_quickscan_default_losses_total():
    assert pvwatts_losses(**QUICKSCAN_LOSSES_PARAMETERS) == pytest.approx(16.29, abs=0.01)


def test_quickscan_losses_parameters_can_be_overridden():
    no_shading = _input(system={"losses_parameters": {"shading": 0}})
    assert no_shading.modelchain.system.losses_parameters == {"shading": 0}
    assert _energy(no_shading) > _energy(_input())


def test_quickscan_default_losses_are_not_shared_between_instances():
    first = _input()
    first.modelchain.system.losses_parameters["shading"] = 50
    assert _input().modelchain.system.losses_parameters == QUICKSCAN_LOSSES_PARAMETERS
