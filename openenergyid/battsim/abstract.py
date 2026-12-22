"""Abstract base classes for battery simulators."""

from abc import ABC
from typing import Self, cast

import pandas as pd
from aiohttp import ClientSession
from pydantic import Field, model_validator

from openenergyid.models import TimeDataFrame

from .. import const
from ..abstractsim import SimulationInputAbstract, SimulationWarning, Simulator


class BatterySimulationInputAbstract(SimulationInputAbstract):
    """
    Input parameters for the battery simulation.
    """

    result_resolution: str = Field(
        "15min",
        description="Resolution of the simulation results",
        examples=["15min", "1h", "D", "MS"],
    )
    degradation_rate: float = Field(
        0.0,
        ge=0,
        lt=1,
        description=(
            "Yearly loss of usable capacity as a fraction (0.02 is 2 % per year). Only "
            "used to project the savings over the years (`financial`); the simulated "
            "period itself is year 1, without degradation."
        ),
        examples=[0.0, 0.02],
    )


class BatteryParametersInput(BatterySimulationInputAbstract):
    """
    The battery itself: capacity, power, initial charge and losses.
    """

    capacity: float = Field(
        ...,
        description="Battery capacity in kWh",
        examples=[10.0, 20.0, 50.0],
    )
    power: float | None = Field(
        None,
        ge=0,
        description=(
            "Battery power in kW, for both charging and discharging. "
            "Required unless `charge_power` and `discharge_power` are both given."
        ),
        examples=[5.0, 10.0, 20.0],
    )
    charge_power: float | None = Field(
        None,
        ge=0,
        description="Maximum charge power in kW. Defaults to `power`.",
        examples=[5.0, 10.0, 20.0],
    )
    discharge_power: float | None = Field(
        None,
        ge=0,
        description="Maximum discharge power in kW. Defaults to `power`.",
        examples=[5.0, 10.0, 20.0],
    )
    initial_charge: float = Field(
        0.0,
        description="Initial state of charge in kWh",
        examples=[0.0, 5.0, 10.0],
    )
    loss_factor: float = Field(
        0.05,
        ge=0,
        lt=1,
        description=(
            "Battery loss factor, applied once on charging and once on discharging: "
            "charging stores (1 - l) of the energy, discharging takes (1 + l) from the "
            "battery per kWh delivered. The round-trip efficiency is (1 - l) / (1 + l)."
        ),
        examples=[0.01, 0.05, 0.1],
    )

    @model_validator(mode="after")
    def _resolve_powers(self) -> Self:
        if self.charge_power is None:
            self.charge_power = self.power
        if self.discharge_power is None:
            self.discharge_power = self.power
        if self.charge_power is None or self.discharge_power is None:
            raise ValueError("Supply `power`, or both `charge_power` and `discharge_power`.")
        return self


class BatterySimulator(Simulator, ABC):
    """
    An abstract base class for battery simulators.
    """

    def __init__(self, data: pd.DataFrame, result_resolution: str = "15min", **kwargs) -> None:
        self.data = data
        self._simulation_results: pd.DataFrame | None = None
        self.result_resolution = result_resolution
        self.warnings: list[SimulationWarning] = []
        """Caveats about this simulation's result, filled in by `simulate`."""

    async def load_resources(self, session: ClientSession | None = None) -> None:
        return

    def result_as_frame(self) -> pd.DataFrame:
        return self.simulation_results

    @property
    def simulation_results(self) -> pd.DataFrame:
        """The results of the simulation."""
        if self._simulation_results is None:
            results = self.simulate()
            self._simulation_results = cast(pd.DataFrame, results)
        return self._simulation_results

    def result_to_timedataframe(self) -> TimeDataFrame:
        """
        Convert the simulation results to a TimeDataFrame object.
        """
        result = self.simulation_results.resample(self.result_resolution).agg(
            {
                const.ELECTRICITY_DELIVERED: "sum",
                const.ELECTRICITY_EXPORTED: "sum",
                const.STATE_OF_ENERGY: "mean",
                const.BATTERY_CYCLES: "sum",
                const.ELECTRICITY_CHARGED: "sum",
                const.ELECTRICITY_DISCHARGED: "sum",
            }
        )
        return TimeDataFrame.from_pandas(result)
