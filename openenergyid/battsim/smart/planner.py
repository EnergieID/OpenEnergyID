"""The battery's plan: a linear program over the known future, solved with HiGHS.

Per interval *t* (energies in kWh per interval) the plan picks:

| variable | meaning |
|---|---|
| `c`, `d` | energy into the battery (charge), out of the battery (discharge, as delivered) |
| `s` | state of energy at the end of the interval |
| `gi`, `ge` | grid offtake and grid injection of the site |
| `k` | curtailed PV |
| `P_m` | the offtake peak of month *m*, in kW (only when the capacity tariff is planned for) |

subject to

* state of energy: `s_t = s_{t-1} + (1 - l) c_t - (1 + l) d_t`, `0 <= s_t <= capacity` (the loss convention of
  the self-consumption battery);
* power: `c_t / c_max + d_t / d_max <= 1`: charging and discharging share the interval;
* site balance: `gi_t - ge_t = load_t - (pv_t - k_t) + c_t - d_t`;
* grid: `gi_t` and `ge_t` stay under what the site and the battery can take or give, and under the grid limit
  `G` if there is one. Without these bounds, offtake cheaper than injection would make importing and exporting
  at once an endless profit;
* peaks `gi_t / dt <= P_m` with `P_m >= ` the month's peak so far;

and minimises `sum(p_off gi - p_inj ge + wear d) + capacity price * sum(P_m)`.

The constraint matrix only depends on the horizon length and on where months begin, so it is built once per
shape and reused; each solve only passes new costs and bounds.
"""

from dataclasses import dataclass

import highspy
import numpy as np

INF = highspy.kHighsInf
INFEASIBLE = (
    highspy.HighsModelStatus.kInfeasible,
    # presolve's undecided answer: every cost is bounded here, so it can only mean infeasible
    highspy.HighsModelStatus.kUnboundedOrInfeasible,
)


@dataclass(frozen=True)
class PlanningBattery:
    """The battery as the planner sees it, in energy per interval."""

    capacity: float
    charge_max: float
    """kWh per interval."""
    discharge_max: float
    """kWh per interval."""
    loss: float
    wear: float
    """EUR per kWh discharged."""


@dataclass
class Plan:
    """The planned flows per interval, and the value of stored energy."""

    c: np.ndarray
    d: np.ndarray
    s: np.ndarray
    gi: np.ndarray
    ge: np.ndarray
    k: np.ndarray
    value: np.ndarray
    """What one more kWh in the battery at the end of each interval is worth to the plan (EUR/kWh)."""


class InfeasiblePlan(RuntimeError):
    """The linear program has no solution."""


class Planner:
    """Solves the battery's linear program over any horizon.

    Args:
        battery: Capacity, power and costs of the battery.
        hours: The length of one interval in hours.
        capacity_price: EUR per kW of monthly peak (0: the plan ignores peaks).
        peak_floor_kw: The minimum peak billed each month.
    """

    def __init__(
        self,
        battery: PlanningBattery,
        hours: float,
        capacity_price: float = 0.0,
        peak_floor_kw: float = 0.0,
    ):
        self.battery = battery
        self.hours = hours
        self.capacity_price = capacity_price
        self.peak_floor_kw = peak_floor_kw
        self._shapes: dict[tuple, tuple] = {}
        self._highs = highspy.Highs()
        self._highs.setOptionValue("output_flag", False)

    def _matrix(self, n: int, month_of: tuple[int, ...] | None) -> tuple:
        """Column-wise constraint matrix and row bounds' structure for a horizon of n intervals."""
        key = (n, month_of)
        if key in self._shapes:
            return self._shapes[key]
        b = self.battery
        nm = 0 if month_of is None else max(month_of) + 1
        rows, cols, vals = [], [], []
        t = np.arange(n)
        C, D, S, GI, GE, K, P = (i * n for i in range(7))

        def add(r, c, v):
            rows.append(np.asarray(r))
            cols.append(np.asarray(c))
            vals.append(np.broadcast_to(np.asarray(v, dtype=float), np.shape(r)))

        # rows 0..n-1: state of energy, s_t - s_{t-1} - (1 - l) c_t + (1 + l) d_t = s0 (t = 0) or 0
        add(t, S + t, 1.0)
        add(t[1:], S + t[1:] - 1, -1.0)
        add(t, C + t, -(1 - b.loss))
        add(t, D + t, 1 + b.loss)
        # rows n..2n-1: balance, gi - ge - c + d - k = load - pv
        r = n + t
        for col, v in ((GI, 1.0), (GE, -1.0), (C, -1.0), (D, 1.0), (K, -1.0)):
            add(r, col + t, v)
        n_rows = 2 * n
        if b.charge_max > 0 and b.discharge_max > 0:  # power sharing
            r = n_rows + t
            add(r, C + t, 1 / b.charge_max)
            add(r, D + t, 1 / b.discharge_max)
            n_rows += n
        if nm:  # peaks: gi / dt - P_m <= 0
            r = n_rows + t
            add(r, GI + t, 1 / self.hours)
            add(r, P + np.asarray(month_of), -1.0)
            n_rows += n
        rows_a, cols_a, vals_a = (np.concatenate(x) for x in (rows, cols, vals))
        order = np.lexsort((rows_a, cols_a))
        n_cols = 6 * n + nm
        start = np.searchsorted(cols_a[order], np.arange(n_cols + 1)).astype(np.int32)
        shape = (n_cols, n_rows, nm, start, rows_a[order].astype(np.int32), vals_a[order])
        self._shapes[key] = shape
        return shape

    def plan(
        self,
        load: np.ndarray,
        pv: np.ndarray,
        p_off: np.ndarray,
        p_inj: np.ndarray,
        s0: float,
        *,
        month: np.ndarray | None = None,
        peak_min: np.ndarray | None = None,
        s_end_min: float = 0.0,
        grid_max: float | None = None,
        curtail: bool = True,
        charge_max: np.ndarray | None = None,
        discharge_max: np.ndarray | None = None,
    ) -> Plan:
        """Plan over the horizon given by the arrays (energies per interval).

        Args:
            month: Per interval, the month (0, 1, ... within the horizon). With `peak_min`, plans the peaks.
            peak_min: Per month in the horizon, the peak (kW) already reached: only a higher peak costs.
            s_end_min: The energy the battery must hold at the end of the horizon.
            grid_max: Grid limit per interval (kWh), both ways.
            curtail: Whether PV may be curtailed.
            charge_max, discharge_max: Per-interval limits below the battery's power (e.g. no grid charging).
        """
        b, n = self.battery, len(load)
        plan_peaks = month is not None and peak_min is not None and self.capacity_price > 0
        month_of = tuple(int(m) for m in month) if plan_peaks else None
        n_cols, n_rows, nm, start, index, value = self._matrix(n, month_of)

        g = INF if grid_max is None else grid_max
        load, pv = np.asarray(load, dtype=float), np.asarray(pv, dtype=float)
        # curtailing PV leaves the whole load to the grid
        gi_max = np.maximum(load - (0.0 if curtail else pv) + b.charge_max, 0.0)
        ge_max = np.maximum(pv - load + b.discharge_max, 0.0)
        upper = np.concatenate(
            [
                np.full(n, b.charge_max)
                if charge_max is None
                else np.minimum(charge_max, b.charge_max),
                np.full(n, b.discharge_max)
                if discharge_max is None
                else np.minimum(discharge_max, b.discharge_max),
                np.full(n, b.capacity),
                np.minimum(gi_max, g),
                np.minimum(ge_max, g),
                np.maximum(pv, 0.0) if curtail else np.zeros(n),
                np.full(nm, INF),
            ]
        )
        lower = np.zeros(n_cols)
        if nm:
            lower[6 * n :] = np.maximum(np.asarray(peak_min, dtype=float), self.peak_floor_kw)
        if s_end_min > 0:
            lower[3 * n - 1] = min(s_end_min, b.capacity)
        cost = np.concatenate(
            [
                np.zeros(n),
                np.full(n, b.wear),
                np.zeros(n),
                np.asarray(p_off, dtype=float),
                -np.asarray(p_inj, dtype=float),
                np.zeros(n),
                np.full(nm, self.capacity_price),
            ]
        )
        row_lo = np.full(n_rows, -INF)
        row_hi = np.zeros(n_rows)
        row_lo[:n] = 0.0
        row_lo[0] = row_hi[0] = s0
        row_lo[n : 2 * n] = row_hi[n : 2 * n] = load - pv
        if n_rows > 2 * n and b.charge_max > 0 and b.discharge_max > 0:
            row_hi[2 * n : 3 * n] = 1.0

        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = n_cols, n_rows
        lp.col_cost_, lp.col_lower_, lp.col_upper_ = cost, lower, upper
        lp.row_lower_, lp.row_upper_ = row_lo, row_hi
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = start, index, value
        h = self._highs
        h.clearSolver()
        h.passModel(lp)
        h.run()
        status = h.getModelStatus()
        if status in INFEASIBLE:
            raise InfeasiblePlan(h.modelStatusToString(status))
        if status != highspy.HighsModelStatus.kOptimal:
            raise RuntimeError(f"The battery plan failed: {h.modelStatusToString(status)}.")
        solution = h.getSolution()
        x = np.clip(np.asarray(solution.col_value), 0.0, None)
        duals = np.asarray(solution.row_dual)
        return Plan(
            c=x[:n],
            d=x[n : 2 * n],
            s=x[2 * n : 3 * n],
            gi=x[3 * n : 4 * n],
            ge=x[4 * n : 5 * n],
            k=x[5 * n : 6 * n],
            value=-duals[:n],
        )
