"""Consumption forecasts from a household's own past.

The *zoom-in* forecast builds a day in three steps, each from days of the same kind (weekday or weekend) before
the issue time:

1. **the day's total**: the median daily total of the last 14 such days;
2. **its split over 4-hour blocks**: each block's share over those 14 days;
3. **the shape inside each block**: from the last 28 such days.

During the day it adapts to what already happened: the rest of today is scaled by the surprise so far
(`alpha`). On residential data `alpha = -0.25` fits best: a quiet morning tends to mean a slightly quieter
afternoon, rather than consumption that comes later.

All profiles are computed once, up front; a forecast is then an array lookup.
"""

import numpy as np
import pandas as pd

ALPHA = -0.25
BLOCK_QUARTERS = 16
TOTAL_DAYS = 14
SHAPE_DAYS = 28
WARM_UP_DAYS = 7
SLOTS = 96


def _blocks(x: np.ndarray) -> np.ndarray:
    return x.reshape(*x.shape[:-1], -1, BLOCK_QUARTERS).sum(axis=-1)


class LoadForecaster:
    """Zoom-in consumption forecasts for one quarter-hourly series, issued at any of its quarters.

    Args:
        load: Consumption per quarter-hour, tz-aware index. NaN where unknown.
        timezone: The local timezone, which sets days, weekends and the quarter of the day.
        alpha: How the rest of today follows the surprise so far (0: ignore it, 1: catch up, < 0: follow it).
        cap: An upper bound per quarter (same unit as `load`), e.g. what the grid connection allows.

    The first `WARM_UP_DAYS` days have no history to learn from: there the forecast is the actual consumption.
    """

    def __init__(
        self, load: pd.Series, timezone: str, alpha: float = ALPHA, cap: float | None = None
    ):
        local = load.index.tz_convert(timezone)
        dates = pd.Index(local.date)
        self.days = pd.Index(dates.unique())
        self.day_of = self.days.get_indexer(dates)
        self.slot_of = np.asarray(local.hour * 4 + local.minute // 15)
        self.actual = load.to_numpy(dtype=float)
        self.alpha, self.cap = alpha, cap

        matrix = (
            pd.DataFrame({"v": self.actual, "day": self.day_of, "slot": self.slot_of})
            .pivot_table(index="day", columns="slot", values="v", aggfunc="first")
            .reindex(index=range(len(self.days)), columns=range(SLOTS))
        )
        self.matrix = matrix.to_numpy(dtype=float, copy=True)
        weekend = np.array([pd.Timestamp(d).dayofweek >= 5 for d in self.days])
        # profile[d, k]: the zoom-in day for day d, of kind k (0 weekday, 1 weekend), from days before d
        self.profile = np.zeros((len(self.days), 2, SLOTS))
        for d in range(len(self.days)):
            for kind in (0, 1):
                before = np.flatnonzero(weekend[:d] == bool(kind))
                if len(before) == 0:
                    continue
                recent = self.matrix[before[-TOTAL_DAYS:]]
                longer = self.matrix[before[-SHAPE_DAYS:]].sum(axis=0)
                total = np.median(recent.sum(axis=1))
                shares = _blocks(recent.sum(axis=0)) / max(recent.sum(), 1e-9)
                shape = longer / np.repeat(_blocks(longer), BLOCK_QUARTERS).clip(1e-9)
                self.profile[d, kind] = total * np.repeat(shares, BLOCK_QUARTERS) * shape
            self._fill_gaps(d, int(weekend[d]))  # before a later day learns from this one
        self.actual = np.where(
            np.isnan(self.actual), self.matrix[self.day_of, self.slot_of], self.actual
        )
        self.kind = weekend.astype(int)

    def _fill_gaps(self, d: int, kind: int) -> None:
        """Fill the missing quarters of day `d` with the profile expected for it, so that a gap teaches nothing.

        Without earlier days of its kind, the other kind's profile serves; without any, the day's own quarters.
        """
        day = self.matrix[d]
        gap = np.isnan(day)
        if not gap.any():
            return
        for profile in (self.profile[d, kind], self.profile[d, 1 - kind]):
            if profile.any():
                day[gap] = profile[gap]
                return
        day[:] = pd.Series(day).interpolate(limit_direction="both").fillna(0.0)

    def forecast(self, issue: int, stop: int) -> np.ndarray:
        """Forecast quarters `issue .. stop-1` (positions in `load`), knowing only what came before `issue`."""
        d0 = self.day_of[issue]
        if d0 < WARM_UP_DAYS:
            out = self.actual[issue:stop].copy()
        else:
            days = self.day_of[issue:stop]
            slots = self.slot_of[issue:stop]
            today = self._today(d0, self.slot_of[issue])
            out = np.empty(stop - issue)
            same_day = days == d0
            out[same_day] = today[slots[same_day]]
            for d in np.unique(days[~same_day]):
                sel = days == d
                out[sel] = self.profile[d0, self.kind[d]][slots[sel]]
        if self.cap is not None:
            out = np.minimum(out, self.cap)
        return out

    def _today(self, d: int, slot: int) -> np.ndarray:
        """Today's profile, the rest of it scaled by the surprise before `slot`."""
        today = self.profile[d, self.kind[d]]
        rest = today[slot:].sum()
        if self.alpha == 0 or rest <= 0 or slot == 0:
            return today
        surprise = self.matrix[d, :slot].sum() - today[:slot].sum()
        out = today.copy()
        out[slot:] = np.clip(today[slot:] * (1 - self.alpha * surprise / rest), 0, None)
        return out
