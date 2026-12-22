"""Input of the smart battery simulation."""

from typing import Literal

from pydantic import Field

from ..abstract import BatteryParametersInput

ReplanHours = Literal[1, 2, 3, 4, 6, 12]
"""The supported hours between plans."""


class SmartBatterySimulationInput(BatteryParametersInput):
    """A battery that plans on prices, the capacity tariff and forecasts (beta).

    Every few hours it plans the rest of the known price horizon with forecasts of consumption and PV, and
    carries the plan out against what really happens. Prices come from the contract in `cost`, or from the
    price columns of the data.
    """

    type: Literal["smartbatterysimulation"] = Field("smartbatterysimulation", frozen=True)  # tag
    wear_cost: float = Field(
        0.08,
        ge=0,
        description=(
            "Cost of battery wear per kWh discharged, in EUR: roughly the investment divided by the "
            "energy the battery delivers over its life. The battery only cycles when that pays."
        ),
        examples=[0.0, 0.08],
    )
    peak_shaving: bool = Field(
        True,
        description=(
            "Plan for the capacity tariff and keep the monthly offtake peak down in real time. Ignored "
            "(with a warning) when the contract has no capacity tariff."
        ),
    )
    grid_limit_kw: float | None = Field(
        None,
        gt=0,
        description=(
            "Power limit of the grid connection in kW, both ways. Leave empty when unknown: only the "
            "battery's power then limits its flows."
        ),
        examples=[9.2, 17.3],
    )
    allow_grid_charging: bool = Field(
        True, description="May the battery charge from the grid, when it is cheap?"
    )
    allow_export_from_battery: bool = Field(
        True, description="May the battery discharge to the grid, when that pays?"
    )
    curtail: bool = Field(
        True,
        description=(
            "Curtail PV production that would be injected at a negative price, or above "
            "`grid_limit_kw`."
        ),
    )
    foresight: Literal["forecast", "perfect"] = Field(
        "forecast",
        description=(
            "`forecast`: plan with forecasts of consumption and PV, as a real energy management system "
            "does. `perfect`: plan knowing them exactly, an upper bound for what the battery could earn."
        ),
    )
    replan_hours: ReplanHours = Field(
        4,
        description=(
            "How often the plan is made again with fresh forecasts, in hours. 12 plans at 05:00 and 13:00 "
            "only. Every interval still acts on what really happens. Fewer plans run faster and earn a "
            "little less."
        ),
    )
    capacity_price: float = Field(
        0.0,
        ge=0,
        description=(
            "Only with price columns instead of a contract: EUR per kW of monthly offtake peak, per "
            "month. A contract carries its own."
        ),
    )
    peak_floor_kw: float = Field(
        0.0,
        ge=0,
        description="Only with `capacity_price`: the minimum monthly peak that is billed, in kW.",
    )
    seed: int = Field(
        0, description="Seed of the forecast errors: the same seed gives the same result."
    )
