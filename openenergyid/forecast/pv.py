"""PV forecasts with a realistic error, for any PV profile.

A battery that plans ahead knows tomorrow's PV only from a weather forecast. To simulate that on a measured or
simulated PV profile, for which no archived forecast exists, the generator here adds a forecast error to the
profile itself:

1. **A common unit.** Errors are expressed in units of the profile's own *clear-sky envelope*: an upper quantile
   of the PV at the same local hour over the surrounding month. It needs nothing but the profile: no
   orientation, size or location.
2. **A parametric error model**, fitted offline on real forecast errors (`_pv_error_params.py`). Per day, by
   season and clearness, it draws the day's mean error from its fitted distribution, then an hour-to-hour
   AR(1) error around it whose size grows towards sunrise and sunset. The errors for today (`day0`) and for
   tomorrow (`day1`) are correlated.
3. **The forecaster's own calibration.** Like a real energy management system, the forecast is rescaled by the
   ratio of actual to forecast PV over the 30 days before (never later ones).
"""

from statistics import NormalDist

import numpy as np
import pandas as pd

from ._pv_error_params import CLASSES, CLEARNESS_EDGES, QUANTILES

ENVELOPE_QUANTILE = 0.95
ENVELOPE_HALF_WINDOW_DAYS = 15
HEADROOM = 1.3
"""A forecast may exceed the clear-sky envelope by this factor."""
CALIBRATION_DAYS = 30
EDGE_BINS = 5
LEADS = ("day0", "day1")

_NORMAL = NormalDist()
_LEVELS = np.asarray(QUANTILES)


def clear_sky_envelope(pv_hourly: pd.Series, timezone: str) -> pd.Series:
    """The empirical clear-sky envelope of an hourly PV profile, in the same unit.

    For each day and local hour, the 95% quantile of the PV at that hour over ±15 days. A profile shorter than
    that falls back on the quantile over the whole profile.
    """
    local = pv_hourly.tz_convert(timezone)
    key = pd.DataFrame({"v": local.to_numpy(), "date": local.index.date, "hour": local.index.hour})
    pivot = key.pivot_table(index="date", columns="hour", values="v", aggfunc="sum")
    env = pivot.rolling(
        2 * ENVELOPE_HALF_WINDOW_DAYS + 1, center=True, min_periods=ENVELOPE_HALF_WINDOW_DAYS
    ).quantile(ENVELOPE_QUANTILE)
    env = env.fillna(pivot.quantile(ENVELOPE_QUANTILE)).fillna(0.0)
    env = env.stack().rename("env").reset_index()
    merged = key.merge(env, on=["date", "hour"], how="left")
    return pd.Series(merged["env"].to_numpy(), index=pv_hourly.index).fillna(0.0)


def calibrate(forecast: pd.Series, actual: pd.Series, timezone: str) -> pd.Series:
    """Rescale a forecast by actual / forecast over the previous `CALIBRATION_DAYS` days (no look-ahead)."""
    day = actual.index.tz_convert(timezone).normalize()
    daily = (
        pd.DataFrame({"f": forecast.to_numpy(), "a": actual.to_numpy()}, index=actual.index)
        .groupby(day)
        .sum()
    )
    trail = daily.rolling(CALIBRATION_DAYS, min_periods=14).sum().shift(1)
    scale = (trail["a"] / trail["f"]).clip(0.5, 2.0).fillna(1.0)
    return forecast * scale.reindex(day).to_numpy()


def _season(day_of_year: int) -> int:
    return int(np.searchsorted([60, 152, 244, 335], day_of_year, side="right") % 4)


def _clearness_bin(clearness: float) -> int:
    return int(np.searchsorted(CLEARNESS_EDGES, clearness))


def _edge_distance(n: int) -> np.ndarray:
    i = np.arange(n)
    return np.minimum(np.minimum(i, i[::-1]), EDGE_BINS - 1)


def _daily_error(quantiles: list[float], z: float) -> float:
    """Inverse CDF of the stored quantiles at the normal score z, extrapolated linearly in the tails."""
    q, p = np.asarray(quantiles), _NORMAL.cdf(z)
    if p < _LEVELS[0]:
        return float(q[0] - (q[1] - q[0]) / (_LEVELS[1] - _LEVELS[0]) * (_LEVELS[0] - p))
    if p > _LEVELS[-1]:
        return float(q[-1] + (q[-1] - q[-2]) / (_LEVELS[-1] - _LEVELS[-2]) * (p - _LEVELS[-1]))
    return float(np.interp(p, _LEVELS, q))


def generate_pv_forecast(
    pv_hourly: pd.Series, timezone: str, rng: np.random.Generator | int | None = None
) -> pd.DataFrame:
    """Forecast versions of an hourly PV profile: `day0` as known that morning, `day1` the day before.

    Args:
        pv_hourly: PV production per hour (any energy unit), with a tz-aware index.
        timezone: The local timezone, which sets the days and hours of the error model.
        rng: A numpy Generator or a seed, for reproducible errors.

    Returns:
        A frame with columns `day0` and `day1`, on the index of `pv_hourly`, never negative.
    """
    rng = np.random.default_rng(rng)
    actual = pv_hourly.clip(lower=0).fillna(0.0)
    env = clear_sky_envelope(actual, timezone)
    local = actual.index.tz_convert(timezone)
    act, env_v = actual.to_numpy(), env.to_numpy()
    out = {lead: np.zeros(len(actual)) for lead in LEADS}
    days = pd.Series(np.arange(len(actual))).groupby(local.date)
    for date, positions in days:
        pos = positions.to_numpy()
        e = env_v[pos]
        if e.sum() <= 0:
            continue
        cls = CLASSES[
            f"{_season(pd.Timestamp(date).dayofyear)}-{_clearness_bin(act[pos].sum() / e.sum())}"
        ]
        z0 = rng.standard_normal()
        z1 = cls["rho"] * z0 + np.sqrt(max(1 - cls["rho"] ** 2, 0.0)) * rng.standard_normal()
        sunlit = e > 0.02 * e.max()
        n = int(sunlit.sum())
        for lead, z in zip(LEADS, (z0, z1)):
            c = cls[lead]
            r = np.zeros(n)
            if n:
                innovations = rng.standard_normal(n) * np.sqrt(max(1 - c["phi"] ** 2, 0.0))
                r[0] = rng.standard_normal()
                for i in range(1, n):
                    r[i] = c["phi"] * r[i - 1] + innovations[i]
                r *= np.asarray(c["sigma"])[_edge_distance(n)]
                r -= np.average(r, weights=e[sunlit])
            delta = np.zeros(len(pos))
            delta[sunlit] = _daily_error(c["daily"], z) + r
            out[lead][pos] = np.clip(act[pos] + delta * e, 0.0, HEADROOM * e)
    forecast = pd.DataFrame(out, index=actual.index)
    return pd.DataFrame({lead: calibrate(forecast[lead], actual, timezone) for lead in LEADS})


def _downscale_pv(pv_hourly: pd.Series, offtake: pd.Series, injection: pd.Series) -> pd.Series:
    """Spread hourly PV over its quarter-hours: at least what the grid meter proves, the rest evenly.

    Each quarter first gets the PV the meter proves (`max(injection - offtake, 0)`, scaled down if it exceeds
    the hour's PV), then the rest of the hour's PV is spread evenly over the hour's quarters. The hour total is
    kept, and consumption (`offtake + PV - injection`) never goes negative.

    Args:
        pv_hourly: PV per hour, indexed by hour start.
        offtake, injection: Grid offtake and injection per quarter-hour, on the same (15-minute) index.
    """
    index = offtake.index
    hour = index.tz_convert("UTC").floor("1h")  # in UTC: a local floor is ambiguous on DST days
    hourly = pv_hourly.tz_convert("UTC").reindex(hour).fillna(0.0).to_numpy()
    quarters = pd.Series(1.0, index=index).groupby(hour).transform("sum").to_numpy()
    proven = (injection - offtake).clip(lower=0).to_numpy()
    proven_hour = pd.Series(proven, index=index).groupby(hour).transform("sum").to_numpy()
    scale = np.where(
        proven_hour > hourly, hourly / np.where(proven_hour > 0, proven_hour, 1.0), 1.0
    )
    floor = proven * scale
    rest = hourly - pd.Series(floor, index=index).groupby(hour).transform("sum").to_numpy()
    return pd.Series(floor + rest / quarters, index=index)
