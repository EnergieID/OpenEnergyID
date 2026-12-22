"""Marginal prices of a contract: what one more kWh, or one more kW of peak, costs.

A battery that optimises against a tariff needs prices per interval, not a bill. They are read off the contract
itself, by costing a profile more than once and dividing the difference by the extra volume. That captures every
component (supplier, network, levies, VAT), whatever the region:

* **energy:** a tiny flat profile, then the same with a little more offtake (or injection) everywhere;
* **capacity:** a flat profile carrying the site's own yearly offtake, with every monthly peak set to a series of
  levels (up to 20 kW). The capacity charge at those levels traces its curve: flat up to the **minimum** billed
  peak, rising at the **price** per kW per month, and possibly flat again above a **ceiling**. In Flanders the
  capacity charge is capped at a maximum price per kWh taken from the grid, so the ceiling depends on the
  offtake: that is why the profile carries the site's own. The price includes the taxes on it.

A contract without a capacity tariff gets a capacity price of zero.
"""

import copy
import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import const
from .main import TOTAL_COLUMN, _column_path, compute_cost
from .meters import detect_frame_resolution, frame_to_meters
from .models import ContractCostSettings

EPSILON_KWH = 0.01
"""Extra energy per interval for the energy prices: small enough to stay under any capacity minimum."""
PEAK_LEVELS_KW = (0.0, 1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0)
"""Monthly peaks at which the capacity charge is sampled.

2.5 kW is the Flemish minimum. With little offtake the ceiling lies just above it, and the price only shows
between two levels that are both on the rising part. A ceiling above the last level is not found (None): shaving
peaks above it is then valued although it is free.
"""


@dataclass(frozen=True)
class MarginalPrices:
    """Marginal prices on the index of the frame they were derived for."""

    offtake: pd.Series
    """EUR per kWh taken from the grid, per interval."""
    injection: pd.Series
    """EUR per kWh fed into the grid, per interval (positive: you are paid)."""
    capacity_price: float = 0.0
    """EUR per kW of monthly offtake peak, per month, between the minimum and the ceiling."""
    peak_floor_kw: float = 0.0
    """The minimum monthly peak that is billed, in kW."""
    peak_ceiling_kw: float | None = None
    """The (average) monthly peak above which the capacity charge stops rising, in kW; None: no ceiling."""


def _settings(settings: ContractCostSettings, **update) -> ContractCostSettings:
    # Validating a contract can mutate it: always cost a copy.
    return settings.model_copy(
        update={"contract": copy.deepcopy(settings.contract), "month_peaks": None, **update}
    )


def _frame(delivered, exported, index: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(
        {const.ELECTRICITY_DELIVERED: delivered, const.ELECTRICITY_EXPORTED: exported},
        index=index,
    )


def _per_interval(frame: pd.DataFrame, settings: ContractCostSettings) -> pd.Series:
    """The total cost of every interval of `frame`."""
    resolution = detect_frame_resolution(frame.index)
    consumption, injection, _ = frame_to_meters(
        frame, meter_type=settings.meter_type, resolution=resolution
    )
    start = frame.index[0].to_pydatetime()
    end = frame.index[-1].to_pydatetime() + resolution
    out = _settings(settings).contract.apply(
        consumption=consumption,
        injection=injection,
        start=start,
        end=end,
        output_resolution=resolution,
    )
    total = [c for c in out.columns if _column_path(c) == TOTAL_COLUMN][0]
    stamp = [c for c in out.columns if _column_path(c) == ("timestamp",)][0]
    series = pd.Series(out[total].to_numpy(), index=pd.DatetimeIndex(out[stamp]))
    return series.tz_convert(frame.index.tz).reindex(frame.index)


def _bill(frame: pd.DataFrame, settings: ContractCostSettings) -> tuple[float, float]:
    """The total bill and its capacity part (before taxes) over the whole billing periods of `frame`."""
    result, _ = compute_cost(
        frame, _settings(settings, include_periods=False, include_breakdown=True), preflight=False
    )
    capacity = sum(
        value or 0.0
        for groups in result.breakdown.values()
        for group, types in groups.items()
        if group == "capacity"
        for name, value in types.items()
        if name == "total"
    )
    return result.total or 0.0, capacity


def _capacity_curve(
    index: pd.DatetimeIndex, offtake: pd.Series, settings: ContractCostSettings, mean_kwh: float
) -> tuple[float, float, float | None]:
    """Price (EUR per kW per month, taxes included), minimum and ceiling (kW) of the capacity charge."""
    hours = detect_frame_resolution(index) / dt.timedelta(hours=1)
    months = np.asarray(index.tz_localize(None).to_period("M"))
    first = pd.Series(np.arange(len(index))).groupby(months).first().to_numpy()
    n_months = len(first)
    base = max(mean_kwh, EPSILON_KWH)
    totals, charges = [], []
    for level in PEAK_LEVELS_KW:
        profile = np.full(len(index), base)
        profile[first] = max(level * hours, base)
        total, capacity = _bill(_frame(profile, 0.0, index), settings)
        energy = float((offtake.to_numpy()[first] * (profile[first] - base)).sum())
        totals.append(total - energy)
        charges.append(capacity)
    levels = np.asarray(PEAK_LEVELS_KW)
    charges = np.asarray(charges) / n_months  # per month, before taxes
    totals = np.asarray(totals) / n_months  # per month, taxes included, energy removed
    slopes = np.diff(charges) / np.diff(levels)
    slope = float(slopes.max()) if len(slopes) else 0.0
    if slope <= 1e-9:
        return 0.0, 0.0, None
    rising = slopes > 0.5 * slope
    i, j = int(np.argmax(rising)), int(len(rising) - 1 - np.argmax(rising[::-1]))
    price = float((totals[j + 1] - totals[i]) / (charges[j + 1] - charges[i]) * slope)
    floor = float(charges[0] / slope)
    ceiling = float(charges.max() / slope) if not rising[-1] else None
    return max(price, 0.0), floor, ceiling


def marginal_prices(
    index: pd.DatetimeIndex, settings: ContractCostSettings, offtake_kwh: float = 0.0
) -> MarginalPrices:
    """The marginal prices of `settings.contract` over `index` (a regular, tz-aware index).

    Args:
        offtake_kwh: The site's own grid offtake over `index`, which a capacity ceiling may depend on.
    """
    zero = _per_interval(_frame(0.0, 0.0, index), settings)
    offtake = (_per_interval(_frame(EPSILON_KWH, 0.0, index), settings) - zero) / EPSILON_KWH
    injection = -(_per_interval(_frame(0.0, EPSILON_KWH, index), settings) - zero) / EPSILON_KWH
    price, floor, ceiling = _capacity_curve(index, offtake, settings, offtake_kwh / len(index))
    return MarginalPrices(
        offtake=offtake.rename(const.PRICE_ELECTRICITY_DELIVERED),
        injection=injection.rename(const.PRICE_ELECTRICITY_EXPORTED),
        capacity_price=price,
        peak_floor_kw=floor,
        peak_ceiling_kw=ceiling,
    )
