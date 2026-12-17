"""Battery Simulation Module."""

from typing import Annotated, Union

import pandas as pd
from pydantic import Field

from .. import const
from ..cost.models import ContractCostSettings
from .abstract import BatterySimulator
from .selfconsumption import (
    SelfConsumptionBatterySimulationInput,
    SelfConsumptionBatterySimulator,
)
from .smart import SmartBatterySimulationInput, SmartBatterySimulator

BATTERY_FLOW_COLUMNS = (
    const.ELECTRICITY_CHARGED,
    const.ELECTRICITY_DISCHARGED,
    const.ELECTRICITY_CURTAILED,
    const.ELECTRICITY_CHARGED_FROM_GRID,
    const.ELECTRICITY_DISCHARGED_TO_GRID,
)

BatterySimulationInput = Annotated[
    Union[SelfConsumptionBatterySimulationInput, SmartBatterySimulationInput],
    Field(discriminator="type"),
]


def get_simulator(
    input_: BatterySimulationInput,
    data: pd.DataFrame,
    cost: ContractCostSettings | None = None,
    timezone: str = "Europe/Brussels",
) -> BatterySimulator:
    """Get an instance of the battery simulator based on the input data.

    A smart battery prices its decisions with the contract in `cost` (or with price columns in `data`) and
    plans in local time (`timezone`); the self-consumption battery needs neither.
    """
    if isinstance(input_, SelfConsumptionBatterySimulationInput):
        return SelfConsumptionBatterySimulator.from_pydantic(input_, data=data)
    if isinstance(input_, SmartBatterySimulationInput):
        return SmartBatterySimulator.from_pydantic(input_, data=data, cost=cost, timezone=timezone)
    raise ValueError(f"Unknown battery simulator type: {input_.type}")


def apply_simulation(input_data: pd.DataFrame, simulation_results: pd.DataFrame) -> pd.DataFrame:
    """Apply simulation results to input data."""
    df = input_data.copy()

    # Simply overwrite the relevant columns
    for col in df.columns:
        if col in simulation_results.columns and col not in BATTERY_FLOW_COLUMNS:
            df[col] = simulation_results[col]

    # Carry the battery flows along, so later evaluation knows what went into storage (and,
    # for a smart battery, what came from or went to the grid, and what PV was curtailed).
    # Summed, in case the chain holds more than one battery.
    for col in BATTERY_FLOW_COLUMNS:
        if col in simulation_results.columns:
            df[col] = simulation_results[col] + (df[col] if col in df.columns else 0.0)

    return df
