"""Constants for the Open Energy ID package."""

from typing import Literal

# METRICS

ELECTRICITY_DELIVERED: Literal["electricity_delivered"] = "electricity_delivered"
ELECTRICITY_EXPORTED: Literal["electricity_exported"] = "electricity_exported"
ELECTRICITY_PRODUCED: Literal["electricity_produced"] = "electricity_produced"
ELECTRICITY_CONSUMED: Literal["electricity_consumed"] = "electricity_consumed"
ELECTRICITY_SELF_CONSUMED: Literal["electricity_self_consumed"] = "electricity_self_consumed"
ELECTRICITY_SELF_CONSUMED_DIRECT: Literal["electricity_self_consumed_direct"] = (
    "electricity_self_consumed_direct"
)
ELECTRICITY_CHARGED: Literal["electricity_charged"] = "electricity_charged"
ELECTRICITY_DISCHARGED: Literal["electricity_discharged"] = "electricity_discharged"
ELECTRICITY_CURTAILED: Literal["electricity_curtailed"] = "electricity_curtailed"
"""PV production that was curtailed (positive)."""
ELECTRICITY_CHARGED_FROM_GRID: Literal["electricity_charged_from_grid"] = (
    "electricity_charged_from_grid"
)
"""The part of the battery charge that came from the grid, not from a PV surplus (positive)."""
ELECTRICITY_DISCHARGED_TO_GRID: Literal["electricity_discharged_to_grid"] = (
    "electricity_discharged_to_grid"
)
"""The part of the battery discharge that went to the grid, not to the site (positive)."""

STATE_OF_ENERGY: Literal["state_of_energy"] = "state_of_energy"
BATTERY_CYCLES: Literal["battery_cycles"] = "battery_cycles"

PRICE_DAY_AHEAD: Literal["price_day_ahead"] = "price_day_ahead"
PRICE_IMBALANCE_UPWARD: Literal["price_imbalance_upward"] = "price_imbalance_upward"
PRICE_IMBALANCE_DOWNWARD: Literal["price_imbalance_downward"] = "price_imbalance_downward"
PRICE_ELECTRICITY_DELIVERED: Literal["price_electricity_delivered"] = "price_electricity_delivered"
PRICE_ELECTRICITY_EXPORTED: Literal["price_electricity_exported"] = "price_electricity_exported"

RLP: Literal["RLP"] = "RLP"
SPP: Literal["SPP"] = "SPP"

COST_ELECTRICITY_DELIVERED: Literal["cost_electricity_delivered"] = "cost_electricity_delivered"
EARNINGS_ELECTRICITY_EXPORTED: Literal["earnings_electricity_exported"] = (
    "earnings_electricity_exported"
)
COST_ELECTRICITY_NET: Literal["cost_electricity_net"] = "cost_electricity_net"

RATIO_SELF_CONSUMPTION: Literal["ratio_self_consumption"] = "ratio_self_consumption"
RATIO_SELF_CONSUMPTION_DIRECT: Literal["ratio_self_consumption_direct"] = (
    "ratio_self_consumption_direct"
)
RATIO_SELF_SUFFICIENCY: Literal["ratio_self_sufficiency"] = "ratio_self_sufficiency"

# Weather

SOLAR_RADIATION: Literal["solar_radiation"] = "solar_radiation"
"""Irradiance on a tilted plane, typically 35 degrees facing south."""
SOLAR_RADIATION_HORIZONTAL: Literal["solar_radiation_horizontal"] = "solar_radiation_horizontal"
"""Global horizontal irradiance, in the same unit as SOLAR_RADIATION."""
