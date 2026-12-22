"""Smart battery simulation (beta): plan on prices, the capacity tariff and forecasts, then act on reality.

**Planning.** Like a home energy management system, the battery plans ahead (model predictive control). Every
`replan_hours`, and always at 13:00, it solves a linear program (`planner.py`) over the rest of the known
prices: to midnight before 13:00, to midnight tomorrow after 13:00, when tomorrow's day-ahead prices are
published. It plans with forecasts of consumption and PV (`openenergyid.forecast`), not with the actual data.
Before 13:00 the plan must end the day holding the energy the last 13:00 plan meant to carry into tomorrow, so the
battery does not empty itself just because it cannot see past midnight.

**Acting.** Every interval runs on what really happens. The plan gives each interval a mode:

* *charge*: the plan charges more than the forecast PV surplus, so the battery charges from the grid at the
  planned rate (and stores any extra surplus);
* *export*: the plan discharges more than the forecast consumption, so it discharges to the grid at the planned
  rate (and still covers the site);
* otherwise the plan's **value of stored energy** decides: discharge into the site when offtake costs more than
  that value plus losses and wear, store a PV surplus when that is worth more than injecting it.

With a capacity tariff, a real-time guard then keeps the offtake under the month's peak target: first by
charging less, then by discharging. PV is curtailed when injecting it would cost money.

**Without PV production data** but with injection, the battery cannot tell consumption from production. It
then plans with offtake as consumption and injection as PV: the net, which is all the battery sees, is the
same. The result says so in a warning.
"""

import datetime as dt
from typing import Literal, get_args

import numpy as np
import pandas as pd

from ... import const
from ...abstractsim import SimulationWarning, SimulationWarningCode
from ...cost.marginal import MarginalPrices, marginal_prices
from ...cost.models import ContractCostSettings
from ...forecast import LoadForecaster, generate_pv_forecast
from ..abstract import BatterySimulator
from .models import ReplanHours
from .planner import InfeasiblePlan, Plan, Planner, PlanningBattery

TOLERANCE = 1e-4
PRICE_TOLERANCE = 1e-6
PUBLICATION_HOUR = 13
"""Day-ahead prices for tomorrow are known from this local hour on."""
MORNING_HOUR = 5
HIDDEN_PV_SHARE = 0.01
"""Warn about hidden PV when consumption comes out negative in more than this share of intervals."""

RESULT_COLUMNS_SUMMED = (
    const.ELECTRICITY_DELIVERED,
    const.ELECTRICITY_EXPORTED,
    const.BATTERY_CYCLES,
    const.ELECTRICITY_CHARGED,
    const.ELECTRICITY_DISCHARGED,
    const.ELECTRICITY_CURTAILED,
    const.ELECTRICITY_CHARGED_FROM_GRID,
    const.ELECTRICITY_DISCHARGED_TO_GRID,
)


def _local_positions(index: pd.DatetimeIndex, local: pd.DatetimeIndex, hour: int) -> np.ndarray:
    """For every local day of `index`, the position of `hour`:00 that day (len(index) if past the end)."""
    days = pd.DatetimeIndex(np.unique(local.normalize().tz_localize(None)))
    stamps = (days + pd.Timedelta(hours=hour)).tz_localize(
        local.tz, ambiguous=np.zeros(len(days), dtype=bool), nonexistent="shift_forward"
    )
    return index.searchsorted(stamps)


class SmartBatterySimulator(BatterySimulator):
    """Simulates a battery that plans on prices, the capacity tariff and forecasts (beta)."""

    def __init__(
        self,
        capacity: float,
        power: float | None = None,
        initial_charge: float = 0.0,
        loss_factor: float = 0.05,
        charge_power: float | None = None,
        discharge_power: float | None = None,
        wear_cost: float = 0.08,
        peak_shaving: bool = True,
        grid_limit_kw: float | None = None,
        allow_grid_charging: bool = True,
        allow_export_from_battery: bool = True,
        curtail: bool = True,
        foresight: Literal["forecast", "perfect"] = "forecast",
        replan_hours: ReplanHours = 4,
        capacity_price: float = 0.0,
        peak_floor_kw: float = 0.0,
        seed: int = 0,
        cost: ContractCostSettings | None = None,
        timezone: str = "Europe/Brussels",
        **kwargs,
    ):
        super().__init__(**kwargs)
        charge_power = power if charge_power is None else charge_power
        discharge_power = power if discharge_power is None else discharge_power
        if charge_power is None or discharge_power is None:
            raise ValueError("Supply `power`, or both `charge_power` and `discharge_power`.")
        if replan_hours not in get_args(ReplanHours):
            raise ValueError(f"`replan_hours` must be one of {get_args(ReplanHours)}.")
        self.capacity = capacity
        self.charge_power = charge_power
        self.discharge_power = discharge_power
        self.initial_charge = initial_charge
        self.loss_factor = loss_factor
        self.wear_cost = wear_cost
        self.peak_shaving = peak_shaving
        self.grid_limit_kw = grid_limit_kw
        self.allow_grid_charging = allow_grid_charging
        self.allow_export_from_battery = allow_export_from_battery
        self.curtail = curtail
        self.foresight = foresight
        self.replan_hours = replan_hours
        self.capacity_price = capacity_price
        self.peak_floor_kw = peak_floor_kw
        self.seed = seed
        self.cost = cost
        self.timezone = timezone

    # ---------------------------------------------------------------------------------- inputs
    def _prices(self, offtake_kwh: float) -> MarginalPrices:
        columns = self.data.columns
        if const.PRICE_ELECTRICITY_DELIVERED in columns:
            p_off = self.data[const.PRICE_ELECTRICITY_DELIVERED].ffill().bfill()
            p_inj = (
                self.data[const.PRICE_ELECTRICITY_EXPORTED].ffill().bfill()
                if const.PRICE_ELECTRICITY_EXPORTED in columns
                else pd.Series(0.0, index=self.data.index)
            )
            return MarginalPrices(
                offtake=p_off,
                injection=p_inj,
                capacity_price=self.capacity_price,
                peak_floor_kw=self.peak_floor_kw if self.capacity_price > 0 else 0.0,
            )
        if self.cost is None:
            raise ValueError(
                "A smart battery needs prices: a tariff contract in `cost`, or "
                f"'{const.PRICE_ELECTRICITY_DELIVERED}' (and '{const.PRICE_ELECTRICITY_EXPORTED}') "
                "columns in the data."
            )
        return marginal_prices(self.data.index, self.cost, offtake_kwh)

    def _site(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
        """Consumption and PV to plan with, where the balance and the consumption are unknown, and whether
        there is production data."""
        data = self.data
        delivered = data[const.ELECTRICITY_DELIVERED]
        exported = (
            data[const.ELECTRICITY_EXPORTED]
            if const.ELECTRICITY_EXPORTED in data.columns
            else pd.Series(0.0, index=data.index)
        )
        missing = (delivered.isna() | exported.isna()).to_numpy()
        gi, ge = delivered.fillna(0.0).to_numpy(), exported.fillna(0.0).to_numpy()
        has_production = (
            const.ELECTRICITY_PRODUCED in data.columns
            and not data[const.ELECTRICITY_PRODUCED].isna().all()
        )
        if has_production:
            unknown_load = missing | data[const.ELECTRICITY_PRODUCED].isna().to_numpy()
            pv = data[const.ELECTRICITY_PRODUCED].fillna(0.0).clip(lower=0).to_numpy()
            load = gi + pv - ge
            hidden = load < -TOLERANCE
            if hidden.mean() > HIDDEN_PV_SHARE:
                self._warn_net_forecast(
                    "The site injects more than its known production in "
                    f"{int(hidden.sum())} intervals: part of its PV is not in "
                    f"'{const.ELECTRICITY_PRODUCED}'. That part is forecast from the net offtake and "
                    "injection, which is less accurate."
                )
            pv = pv + np.maximum(-load, 0.0)  # what cannot be consumption is unknown PV
            load = np.maximum(load, 0.0)
        else:
            if ge.sum() > 0:
                self._warn_net_forecast(
                    f"No PV production in '{const.ELECTRICITY_PRODUCED}', so consumption and PV are "
                    "unknown: the battery plans with offtake and injection instead (the net it sees is "
                    "the same). The forecasts, and with them the result, are less accurate."
                )
            pv, load, unknown_load = ge, gi, missing
        return load, pv, missing, unknown_load, has_production

    def _warn_net_forecast(self, message: str) -> None:
        self.warnings.append(
            SimulationWarning(
                code=SimulationWarningCode.NO_PRODUCTION_DATA_NET_FORECAST, message=message
            )
        )

    def _pv_forecasts(self, pv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per interval, the PV forecast made that day (day0) and the day before (day1)."""
        index = self.data.index
        utc_hour = index.tz_convert("UTC").floor("1h")
        series = pd.Series(pv, index=index)
        hourly = series.groupby(utc_hour).sum()
        forecast = generate_pv_forecast(hourly, self.timezone, self.seed)
        share = series.groupby(utc_hour).transform("size").to_numpy()
        day0 = forecast["day0"].reindex(utc_hour).to_numpy() / share
        day1 = forecast["day1"].reindex(utc_hour).to_numpy() / share
        return np.nan_to_num(day0), np.nan_to_num(day1)

    # ---------------------------------------------------------------------------------- simulate
    def simulate(self, **kwargs) -> pd.DataFrame:
        self.warnings = []
        index = self.data.index
        n = len(index)
        hours = (index[1] - index[0]) / dt.timedelta(hours=1) if n > 1 else 0.25
        load, pv, missing, unknown_load, has_production = self._site()

        delivered = self.data[const.ELECTRICITY_DELIVERED]
        metered_kw = delivered.to_numpy(dtype=float) / hours
        exported_in = (
            self.data[const.ELECTRICITY_EXPORTED]
            if const.ELECTRICITY_EXPORTED in self.data.columns
            else pd.Series(0.0, index=index)
        )
        prices = self._prices(float(np.maximum(load - pv, 0.0).sum()))
        p_off = prices.offtake.to_numpy(dtype=float)
        p_inj = prices.injection.to_numpy(dtype=float)
        month_code = np.asarray(
            index.tz_convert(self.timezone).year * 12 + index.tz_convert(self.timezone).month
        )
        plan_peaks = self.peak_shaving and self._worth_shaving(prices, load - pv, month_code, hours)

        grid = None if self.grid_limit_kw is None else self.grid_limit_kw * hours
        if self.foresight == "perfect":
            load_fc = None
            pv_day0 = pv_day1 = pv
        else:
            # a gap is unknown, not zero: the forecaster fills it with what it expected
            known_load = pd.Series(np.where(unknown_load, np.nan, load), index=index)
            load_fc = LoadForecaster(known_load, self.timezone, cap=grid)
            pv_day0, pv_day1 = self._pv_forecasts(pv)

        battery = PlanningBattery(
            capacity=self.capacity,
            charge_max=self.charge_power * hours if self.capacity > 0 else 0.0,
            discharge_max=self.discharge_power * hours if self.capacity > 0 else 0.0,
            loss=self.loss_factor,
            wear=self.wear_cost,
        )
        planner = Planner(
            battery, hours, prices.capacity_price if plan_peaks else 0.0, prices.peak_floor_kw
        )

        local = index.tz_convert(self.timezone)
        local_hour = np.asarray(local.hour)
        local_minute = np.asarray(local.minute)
        day_codes = pd.factorize(local.normalize().tz_localize(None))[0]
        day_first = np.append(_local_positions(index, local, 0), [n, n])
        at_13 = np.append(_local_positions(index, local, PUBLICATION_HOUR), [n, n])
        at_05 = np.append(_local_positions(index, local, MORNING_HOUR), [n, n])
        steps_per_hour = max(int(round(1 / hours)), 1)

        out = np.zeros((n, 6))  # c, d, s (end of interval), gi, ge, k
        cap, loss = battery.capacity, battery.loss
        cmax, dmax = battery.charge_max, battery.discharge_max
        s, carry, t = min(self.initial_charge, cap), 0.0, 0
        month_peak: dict[int, float] = {}
        target: dict[int, float] = {}
        grid_cap = np.inf if grid is None else grid

        def count_peak(month_i: int, kw: float) -> None:
            """The month's peak is now at least `kw`: staying below it no longer saves anything."""
            peak = max(month_peak.get(month_i, prices.peak_floor_kw), kw)
            month_peak[month_i] = peak
            target[month_i] = max(target.get(month_i, peak), peak)

        while t < n:
            d0 = day_codes[t]
            after_publication = local_hour[t] >= PUBLICATION_HOUR
            end = day_first[d0 + (2 if after_publication else 1)]
            end = n if end <= t else end
            sl = slice(t, end)
            f_load = load[sl] if load_fc is None else load_fc.forecast(t, end)
            same_day = day_codes[sl] == d0
            f_pv = np.where(same_day, pv_day0[sl], pv_day1[sl])
            f_need, f_surplus = np.maximum(f_load - f_pv, 0.0), np.maximum(f_pv - f_load, 0.0)

            peaks_kw = month = None
            if plan_peaks:
                codes = month_code[sl]
                month = codes - codes.min()
                peaks_kw = np.array(
                    [
                        month_peak.get(int(c), prices.peak_floor_kw)
                        for c in range(codes.min(), codes.max() + 1)
                    ]
                )
            plan = self._plan(
                planner,
                f_load,
                f_pv,
                p_off[sl],
                p_inj[sl],
                s,
                month,
                peaks_kw,
                # before 13:00 the horizon ends at tonight's midnight, the moment `carry` was planned for
                carry if not after_publication else 0.0,
                grid,
                None if self.allow_grid_charging else f_surplus,
                None if self.allow_export_from_battery else f_need,
            )
            if local_hour[t] == PUBLICATION_HOUR and local_minute[t] == 0:
                last_today = min(day_first[d0 + 1], end) - 1 - t
                carry = float(plan.s[last_today]) if last_today >= 0 else 0.0

            if self.replan_hours == 12:
                candidates = [x for x in (at_05[d0], at_13[d0], at_05[d0 + 1]) if x > t]
            else:
                candidates = [
                    t + self.replan_hours * steps_per_hour,
                    at_13[d0] if at_13[d0] > t else at_13[d0 + 1],
                ]
            step = max(min(min(candidates), end) - t, 1)

            if plan_peaks:
                planned = pd.Series(plan.gi / hours).groupby(month_code[sl]).max()
                for code, kw in planned.items():
                    target[int(code)] = max(month_peak.get(int(code), prices.peak_floor_kw), kw)

            for j in range(step):
                i = t + j
                if missing[i]:  # the balance is unknown: the battery idles
                    out[i] = (0.0, 0.0, s, 0.0, 0.0, 0.0)
                    if plan_peaks and not np.isnan(metered_kw[i]):  # but its offtake is billed
                        count_peak(int(month_code[i]), metered_kw[i])
                    continue
                pc, pdis, value = plan.c[j], plan.d[j], plan.value[j]
                na = load[i] - pv[i]
                room, avail = (cap - s) / (1 - loss), s / (1 + loss)
                c = d = 0.0
                if pc - f_surplus[j] > TOLERANCE:  # charge from the grid
                    c = min(max(pc, -na), cmax, room, max(grid_cap - na, 0.0))
                elif pdis - f_need[j] > TOLERANCE:  # discharge to the grid
                    d = min(max(pdis, na), dmax, avail)
                elif na > 0 and p_off[i] >= (1 + loss) * value + battery.wear - PRICE_TOLERANCE:
                    d = min(na, dmax, avail)
                elif na < 0 and (1 - loss) * value >= p_inj[i] - PRICE_TOLERANCE:
                    c = min(-na, cmax, room)
                if not self.allow_grid_charging:
                    c = min(c, max(-na, 0.0))
                if not self.allow_export_from_battery:
                    d = min(d, max(na, 0.0))
                if plan_peaks:  # the guard: stop charging, then discharge, to stay under the target
                    month_i = int(month_code[i])
                    goal = target.get(month_i, prices.peak_floor_kw)
                    excess = na + c - d - goal * hours
                    if excess > 0:
                        cut = min(c, excess)
                        c, excess = c - cut, excess - cut
                        if excess > 0:
                            d = min(d + excess, dmax, avail)
                net_i = na + c - d
                gi, ge, k = max(net_i, 0.0), max(-net_i, 0.0), 0.0
                if self.curtail and ge > 0:
                    if p_inj[i] < 0:  # curtail rather than pay to inject
                        k = min(ge, pv[i])
                    elif ge > grid_cap:
                        k = min(ge - grid_cap, pv[i])
                ge -= k
                s = min(max(s + (1 - loss) * c - (1 + loss) * d, 0.0), cap)
                out[i] = (c, d, s, gi, ge, k)
                if plan_peaks:
                    count_peak(int(month_code[i]), gi / hours)
            t += step

        return self._result(out, load, pv, missing, delivered, exported_in, has_production)

    def _worth_shaving(
        self, prices: MarginalPrices, net: np.ndarray, month_code: np.ndarray, hours: float
    ) -> bool:
        """Is there a capacity charge the battery can lower? Warns when there is not."""
        if not self.peak_shaving:
            return False
        reason = None
        if prices.capacity_price <= 0:
            reason = (
                "The capacity charge does not depend on the monthly peak here (the contract has no capacity "
                "tariff, or this site always pays its minimum or maximum), so there are no peaks to shave."
            )
        elif prices.peak_ceiling_kw is not None:
            peaks = pd.Series(np.maximum(net, 0.0) / hours).groupby(month_code).max()
            # The charge follows the average of the monthly peaks, each counted as at least the minimum. What
            # matters is how low the battery could bring that average, not where it is without battery.
            power = self.discharge_power if self.capacity > 0 else 0.0
            lowest = float((peaks - power).clip(lower=prices.peak_floor_kw).mean())
            if lowest >= prices.peak_ceiling_kw:
                reason = (
                    f"Even at full power the battery cannot bring the site's monthly peaks (then {lowest:.1f} kW "
                    f"on average) below the capacity charge's ceiling ({prices.peak_ceiling_kw:.1f} kW), so "
                    "shaving them saves nothing."
                )
        if reason is None:
            return True
        self.warnings.append(
            SimulationWarning(code=SimulationWarningCode.NO_CAPACITY_TARIFF, message=reason)
        )
        return False

    def _plan(
        self,
        planner: Planner,
        load: np.ndarray,
        pv: np.ndarray,
        p_off: np.ndarray,
        p_inj: np.ndarray,
        s0: float,
        month: np.ndarray | None,
        peaks_kw: np.ndarray | None,
        s_end_min: float,
        grid: float | None,
        charge_max: np.ndarray | None,
        discharge_max: np.ndarray | None,
    ) -> Plan:
        """Plan, relaxing what makes the plan impossible: first the energy for tomorrow, then the grid limit."""
        common = dict(
            month=month,
            peak_min=peaks_kw,
            curtail=self.curtail,
            charge_max=charge_max,
            discharge_max=discharge_max,
        )
        for end_min, limit in ((s_end_min, grid), (0.0, grid), (0.0, None)):
            try:
                return planner.plan(
                    load, pv, p_off, p_inj, s0, s_end_min=end_min, grid_max=limit, **common
                )
            except InfeasiblePlan:
                continue
        raise InfeasiblePlan("No battery plan is feasible, even without grid limit.")

    def _result(
        self,
        out: np.ndarray,
        load: np.ndarray,
        pv: np.ndarray,
        missing: np.ndarray,
        delivered: pd.Series,
        exported: pd.Series,
        has_production: bool,
    ) -> pd.DataFrame:
        index = self.data.index
        c, d, s_end, gi, ge, k = out.T
        s_start = np.concatenate([[min(self.initial_charge, self.capacity)], s_end[:-1]])
        result = pd.DataFrame(
            {
                const.STATE_OF_ENERGY: s_start,
                const.ELECTRICITY_CHARGED: -c,
                const.ELECTRICITY_DISCHARGED: d,
                const.ELECTRICITY_DELIVERED: np.where(missing, delivered.to_numpy(), gi),
                const.ELECTRICITY_EXPORTED: np.where(missing, exported.to_numpy(), ge),
                const.ELECTRICITY_CURTAILED: k,
                const.ELECTRICITY_CHARGED_FROM_GRID: np.maximum(
                    c - np.maximum(pv - load, 0.0), 0.0
                ),
                const.ELECTRICITY_DISCHARGED_TO_GRID: np.maximum(
                    d - np.maximum(load - pv, 0.0), 0.0
                ),
            },
            index=index,
        )
        result[const.BATTERY_CYCLES] = (c + d) / (2 * self.capacity) if self.capacity > 0 else 0.0
        if has_production:
            result[const.ELECTRICITY_PRODUCED] = self.data[const.ELECTRICITY_PRODUCED] - k
        return result

    def result_to_timedataframe(self):
        from ...models import TimeDataFrame

        aggregation = {column: "sum" for column in RESULT_COLUMNS_SUMMED}
        aggregation[const.STATE_OF_ENERGY] = "mean"
        result = self.simulation_results.resample(self.result_resolution).agg(aggregation)
        return TimeDataFrame.from_pandas(result)
