"""Long-term PV evolution analysis implementation.

The method is described in ``docs/specs/pv-long-term-evolution.md``.
"""

import datetime as dt
import math

import numpy as np
import pandas as pd

from openenergyid import const
from openenergyid.utils import (
    fit_linear_regression,
    linear_regression_coefficients,
    linear_regression_diagnostics,
    predict_linear_regression,
)

from .models import (
    PVBaselinePeriod,
    PVBaselineSource,
    PVLongTermAnalysisInput,
    PVLongTermAnalysisOutput,
    PVPerformanceLabel,
    PVRegressionDiagnostics,
    PVTrend,
    PVWarning,
    PVWarningCode,
    PVYearResult,
)


class _NotEnoughValidDaysError(ValueError):
    """A reference period has too few valid days to form month-like buckets."""


class LongTermPVAnalyzer:
    """Analyze long-term PV production using a month-like baseline regression model.

    Production in a reference (baseline) period is regressed on irradiance, summed
    per month-like bucket, without intercept and with non-negative coefficients.
    Each calendar year is then predicted from its own monthly irradiance and
    compared with the actual production.

    The predictor is `solar_radiation` (tilted-plane irradiance). When the input
    also carries `solar_radiation_horizontal`, both series are used, so each
    system gets a non-negative mix of the two. The mix lets the model follow the
    system's own seasonal profile, which a single tilted series cannot, and
    removes most of the seasonal bias of an incomplete year. See
    ``docs/specs/pv-long-term-evolution.md``.

    Each yearly result carries an uncertainty derived from the residual noise of the
    reference fit, and the output carries the trend of the yearly results with its
    standard error.

    Without an explicit reference period, the earliest clean 12-month window after
    the system's start-up is picked, and each year gets a performance label against
    the decline expected since the reference period.
    """

    minimum_bucket_days = 25
    maximum_bucket_days = 35
    minimum_usable_buckets = 6
    target_bucket_days = 30.4375
    minimum_trend_years = 3

    # Automatic reference period.
    startup_window_days = 7
    """Days in the forward window that decides whether production has started."""
    startup_minimum_days = 5
    """Days with data needed in that window."""
    startup_ratio = 0.4
    """Production has started once production per irradiance over the forward window
    reaches this share of the series' median."""
    picker_months = 18
    """Month starts after the first real day that are tried as reference start."""
    picker_r_squared_tolerance = 0.005
    """The earliest window within this of the best R² wins."""
    picker_accept_r_squared: float | None = None
    """Optional R² from which a window is accepted outright, so the earliest one that
    reaches it wins even when a later window fits better. It never rejects a window.
    Off by default: on real data a value of 0.97 kept start-up months in the reference
    that a manual review left out."""

    # Performance label.
    expected_annual_decline = 0.01
    """Expected loss of performance per year since the reference period."""
    better_threshold = 0.02
    """Relative error above which a year is better than expected, measured from zero."""
    normal_tolerance = 0.03
    """How far below the expected decline a year still counts as normal degradation."""
    severe_tolerance = 0.10
    """How far below the normal tolerance a year can go before it is severe."""
    minimum_label_days = 120
    """Days with irradiance a year needs to get a label. With fewer, the relative error
    mostly reflects which months are present."""

    def _prepare_daily_frame(self, input_data: PVLongTermAnalysisInput) -> pd.DataFrame:
        """Normalize validated input into daily local-midnight rows."""
        frame = input_data.to_pandas(timezone=input_data.timezone).sort_index().copy()
        frame.index = frame.index.normalize()  # type: ignore
        return frame

    def _predictor_columns(self, frame: pd.DataFrame) -> list[str]:
        """Return the irradiance columns used as regression predictors.

        The horizontal series is used only when present with at least one value;
        otherwise the model falls back to the single tilted series.
        """
        if (
            const.SOLAR_RADIATION_HORIZONTAL in frame.columns
            and frame[const.SOLAR_RADIATION_HORIZONTAL].notna().any()
        ):
            return [const.SOLAR_RADIATION, const.SOLAR_RADIATION_HORIZONTAL]
        return [const.SOLAR_RADIATION]

    def _horizontal_gap_warnings(
        self, frame: pd.DataFrame, predictors: list[str]
    ) -> list[PVWarning]:
        """Warn about days left out only because the horizontal series is missing.

        With two predictors a day needs both, so a horizontal series that starts later
        than the tilted one removes the earlier days, and possibly whole years.
        """
        if const.SOLAR_RADIATION_HORIZONTAL not in predictors:
            return []
        gaps = frame[const.SOLAR_RADIATION].notna() & frame[const.SOLAR_RADIATION_HORIZONTAL].isna()
        if not gaps.any():
            return []
        gap_days = frame.index[gaps]
        days_per_year = {
            int(year): int(count)
            for year, count in gap_days.year.value_counts().sort_index().items()
        }  # type: ignore[attr-defined]
        per_year = ", ".join(f"{year}: {count}" for year, count in days_per_year.items())
        return [
            PVWarning(
                code=PVWarningCode.HORIZONTAL_IRRADIANCE_INCOMPLETE,
                message=(
                    f"Left out {len(gap_days)} days that have {const.SOLAR_RADIATION} but no "
                    f"{const.SOLAR_RADIATION_HORIZONTAL} ({per_year})."
                ),
                context={
                    "days": len(gap_days),
                    "first_day": gap_days[0].date(),
                    "last_day": gap_days[-1].date(),
                    "days_per_year": days_per_year,
                },
            )
        ]

    def _default_baseline_period(self, first_day: dt.date) -> tuple[dt.date, dt.date]:
        """Return the default first-12-month baseline period."""
        baseline_end = (
            pd.Timestamp(first_day) + pd.DateOffset(months=12) - pd.Timedelta(days=1)
        ).date()
        return first_day, baseline_end

    def _is_exact_year_period(self, start: dt.date, end: dt.date) -> bool:
        """Return whether `start` to `end` spans exactly 12 calendar months inclusive."""
        expected_end = (
            pd.Timestamp(start) + pd.DateOffset(months=12) - pd.Timedelta(days=1)
        ).date()
        return end == expected_end

    def _is_calendar_year_period(self, start: dt.date, end: dt.date) -> bool:
        """Return whether `start` to `end` matches one full calendar year."""
        return start == dt.date(start.year, 1, 1) and end == dt.date(start.year, 12, 31)

    def _resolve_baseline_period(
        self,
        input_data: PVLongTermAnalysisInput,
        frame: pd.DataFrame,
        predictors: list[str] | None = None,
    ) -> tuple[dt.date, dt.date, PVBaselineSource, list[PVWarning]]:
        """Resolve the inclusive reference period: custom, picked, or the default.

        Returns the period, how it was chosen, and warnings about the data left out of it.
        """
        if input_data.baseline_start is not None and input_data.baseline_end is not None:
            start, end = input_data.baseline_start, input_data.baseline_end
            first_day = frame.index[0].date()
            warnings: list[PVWarning] = []
            if start > first_day:
                warnings.append(
                    self._skipped_warning(
                        first_day,
                        start - dt.timedelta(days=1),
                        "custom",
                        "before the start of the custom reference period",
                    )
                )
            return start, end, PVBaselineSource.CUSTOM, warnings

        picked = self._pick_baseline_period(frame, predictors or [const.SOLAR_RADIATION])
        if picked is not None:
            return picked

        start, end = self._default_baseline_period(frame.index[0].date())
        return start, end, PVBaselineSource.DEFAULT, []

    def _local_day_series(self, frame: pd.DataFrame, column: str) -> pd.Series:
        """Return `column` on a gap-free naive local-date index, NaN on missing days."""
        series = frame[column].copy()
        series.index = pd.DatetimeIndex(frame.index).tz_localize(None)
        full_index = pd.date_range(series.index[0], series.index[-1], freq="D")
        return series.reindex(full_index)

    def _first_real_day(self, frame: pd.DataFrame) -> dt.date:
        """Return the first day the system produces at its normal level.

        Production per irradiance is measured over a forward window of
        :attr:`startup_window_days`. The first real day is the first day with production
        whose window reaches :attr:`startup_ratio` of the series' median, so days of zero
        or near-zero production before the system is fully running are skipped.
        """
        production = self._local_day_series(frame, const.ELECTRICITY_PRODUCED)
        irradiance = self._local_day_series(frame, const.SOLAR_RADIATION)
        window, minimum = self.startup_window_days, self.startup_minimum_days
        shift = -(window - 1)
        production_sum = production.rolling(window, min_periods=minimum).sum().shift(shift)
        irradiance_sum = irradiance.rolling(window, min_periods=minimum).sum().shift(shift)
        ratio = production_sum / irradiance_sum.where(irradiance_sum > 0)
        median = ratio.median()
        first_day = frame.index[0].date()
        if pd.isna(median) or median <= 0:
            return first_day
        real = production.index[(production > 0) & (ratio >= self.startup_ratio * median)]
        return real[0].date() if len(real) else first_day

    def _fit_reference(
        self,
        frame: pd.DataFrame,
        baseline_start: dt.date,
        baseline_end: dt.date,
        predictors: list[str],
    ):
        """Fit the reference model; return the regression, its buckets, intercept and R²."""
        reference = self._reference_dataset(
            frame,
            baseline_start=baseline_start,
            baseline_end=baseline_end,
            predictors=predictors,
        )
        # No intercept and non-negative weights: production is a non-negative mix
        # of the irradiance series. The predictors are strongly correlated, so an
        # unconstrained fit could return large weights of opposite sign that cancel
        # on the reference period and extrapolate badly to other years.
        regression = fit_linear_regression(
            reference,
            x_name=predictors,
            y_name=const.ELECTRICITY_PRODUCED,
            positive=True,
            fit_intercept=False,
        )
        _, intercept, r_squared = linear_regression_diagnostics(
            regression,
            reference,
            x_name=predictors,
            y_name=const.ELECTRICITY_PRODUCED,
        )
        return regression, reference, float(intercept), float(r_squared)

    def _pick_baseline_period(
        self, frame: pd.DataFrame, predictors: list[str]
    ) -> tuple[dt.date, dt.date, PVBaselineSource, list[PVWarning]] | None:
        """Pick the earliest clean 12-month reference window after start-up.

        Candidates start on the first real day (:meth:`_first_real_day`) and on each of
        the next :attr:`picker_months` month starts. The earliest window within
        :attr:`picker_r_squared_tolerance` of the best R² wins (or, with
        :attr:`picker_accept_r_squared` set, the earliest that reaches it). Preferring early
        windows keeps the years of results a marginally better later window would drop;
        the month cap bounds what can be lost. None when no window can be fitted.
        """
        first_day = frame.index[0].date()
        last_day = frame.index[-1].date()
        real_start = self._first_real_day(frame)
        starts = [pd.Timestamp(real_start)] + list(
            pd.date_range(
                pd.Timestamp(real_start) + pd.offsets.MonthBegin(1),
                periods=self.picker_months,
                freq="MS",
            )
        )

        fits: list[tuple[dt.date, dt.date, float]] = []
        for start in starts:
            start_day, end_day = self._default_baseline_period(start.date())
            if end_day > last_day:
                break
            try:
                *_, r_squared = self._fit_reference(frame, start_day, end_day, predictors)
            except _NotEnoughValidDaysError:
                continue
            if not math.isnan(r_squared):
                fits.append((start_day, end_day, r_squared))
        if not fits:
            return None

        best = max(r_squared for _, _, r_squared in fits)
        accept = self.picker_accept_r_squared
        start_day, end_day, r_squared = next(
            fit
            for fit in fits
            if (accept is not None and fit[2] >= accept)
            or fit[2] >= best - self.picker_r_squared_tolerance
        )

        warnings: list[PVWarning] = []
        if real_start > first_day:
            warnings.append(
                self._skipped_warning(
                    first_day,
                    real_start - dt.timedelta(days=1),
                    "startup",
                    "production near zero (start-up)",
                )
            )
        if start_day > real_start:
            first_fit = fits[0]
            warnings.append(
                self._skipped_warning(
                    real_start,
                    start_day - dt.timedelta(days=1),
                    "better_fit",
                    f"a later 12-month window fits better (R² {r_squared:.3f} "
                    f"against {first_fit[2]:.3f} from {first_fit[0]})",
                )
            )
        return start_day, end_day, PVBaselineSource.AUTOMATIC, warnings

    def _skipped_warning(
        self, start: dt.date, end: dt.date, reason: str, explanation: str
    ) -> PVWarning:
        """Return a warning about days left out before the reference period."""
        return PVWarning(
            code=PVWarningCode.REFERENCE_DATA_SKIPPED,
            message=f"{start} to {end} left out of the reference period: {explanation}.",
            context={
                "start": start,
                "end": end,
                "days": (end - start).days + 1,
                "reason": reason,
            },
        )

    def _label(
        self,
        relative_error: float | None,
        year_frame: pd.DataFrame,
        baseline_start: dt.date,
        baseline_end: dt.date,
    ) -> PVPerformanceLabel | None:
        """Judge a year's relative error against the decline expected since the reference.

        The expected decline is :attr:`expected_annual_decline` per year between the
        middle of the reference period and the middle of the year's data. Down to
        :attr:`normal_tolerance` below it is normal degradation; more than
        :attr:`severe_tolerance` further down it is severe. A year with fewer than
        :attr:`minimum_label_days` days gets no label.
        """
        if relative_error is None or len(year_frame) < self.minimum_label_days:
            return None
        year_start, year_end = year_frame.index[0].date(), year_frame.index[-1].date()
        # Ordinals, since halving a timedelta and adding it to a date drops the half day.
        reference_middle = (baseline_start.toordinal() + baseline_end.toordinal()) / 2
        year_middle = (year_start.toordinal() + year_end.toordinal()) / 2
        years = max(0.0, (year_middle - reference_middle) / 365.25)
        expected = -self.expected_annual_decline * years
        if relative_error > self.better_threshold:
            return PVPerformanceLabel.BETTER_THAN_EXPECTED
        normal_floor = expected - self.normal_tolerance
        if relative_error >= normal_floor:
            return PVPerformanceLabel.NORMAL_DEGRADATION
        if relative_error >= normal_floor - self.severe_tolerance:
            return PVPerformanceLabel.HIGHER_THAN_NORMAL
        return PVPerformanceLabel.SEVERE

    def _choose_bucket_count(self, span_days: int) -> int:
        """Choose how many month-like buckets to create for a baseline span.

        The regression is still intentionally a "monthly point" regression, but the
        baseline period is no longer required to line up with true calendar months.
        A site can start mid-month, and a user can also provide an explicit baseline
        start/end range. To keep the model month-like without creating awkward edge
        buckets, we:

        1. First remove baseline days that are unusable for regression because
           an irradiance predictor or `electricity_produced` is missing.
        2. Partition the remaining valid baseline days, in chronological order,
           into contiguous buckets.
        3. Require those bucket sizes to stay in a month-like range of 25-35 days.
        4. Require the bucket sizes to be as balanced as possible, so adjacent
           buckets differ by at most one day and we never end up with a tiny
           dangling tail bucket.

        This ordering matters. If we bucketed first and only then dropped missing
        baseline days, a long outage could leave one regression point representing
        just a handful of valid days. By choosing the bucket count from the
        remaining valid baseline days instead, each regression point still
        represents a month-like amount of usable data.

        When multiple bucket counts satisfy the size constraints, we choose the one
        whose average bucket length is closest to :attr:`target_bucket_days`
        (roughly one twelfth of a year). If there is still a tie, we prefer the
        larger bucket count so that longer baselines can naturally produce more
        month-like regression points, such as ~24 buckets for a two-year baseline.
        """
        feasible_counts: list[int] = []

        for bucket_count in range(self.minimum_usable_buckets, span_days + 1):
            minimum_size = span_days // bucket_count
            maximum_size = minimum_size + (1 if span_days % bucket_count else 0)
            # The balanced split produced by `_bucket_sizes` can only yield these
            # two sizes, so checking their bounds is enough to validate the whole
            # partition for this candidate bucket count.
            if (
                minimum_size >= self.minimum_bucket_days
                and maximum_size <= self.maximum_bucket_days
            ):
                feasible_counts.append(bucket_count)

        if not feasible_counts:
            raise _NotEnoughValidDaysError(
                "Baseline period must contain enough valid days to form at least 6 "
                "balanced month-like buckets between 25 and 35 days."
            )

        return min(
            feasible_counts,
            key=lambda bucket_count: (
                # Prefer the candidate whose average size is closest to a
                # real-world month length.
                abs((span_days / bucket_count) - self.target_bucket_days),
                # If two candidates are equally close, keep more buckets so
                # longer baselines retain more month-like regression points.
                -bucket_count,
            ),
        )

    def _bucket_sizes(self, valid_day_count: int, bucket_count: int) -> list[int]:
        """Split valid baseline days into contiguous balanced bucket sizes."""
        minimum_size, extra_days = divmod(valid_day_count, bucket_count)
        # Spread the remainder over the earliest buckets so all bucket sizes stay
        # within one day of each other.
        return [minimum_size + 1] * extra_days + [minimum_size] * (bucket_count - extra_days)

    def _has_complete_baseline_data(
        self,
        baseline_frame: pd.DataFrame,
        baseline_start: dt.date,
        baseline_end: dt.date,
        predictors: list[str] | None = None,
    ) -> bool:
        """Return whether the baseline slice has every day and no missing regression inputs."""
        columns = [*(predictors or [const.SOLAR_RADIATION]), const.ELECTRICITY_PRODUCED]
        expected_days = (baseline_end - baseline_start).days + 1
        if len(baseline_frame) != expected_days:
            return False

        if baseline_frame[columns].isna().any().any():
            return False

        baseline_index = baseline_frame.index
        return (
            baseline_index[0].date() == baseline_start and baseline_index[-1].date() == baseline_end
        )

    def _reference_dataset(
        self,
        frame: pd.DataFrame,
        baseline_start: dt.date,
        baseline_end: dt.date,
        predictors: list[str] | None = None,
    ) -> pd.DataFrame:
        """Aggregate usable baseline days into month-like regression buckets."""
        predictors = predictors or [const.SOLAR_RADIATION]
        columns = [*predictors, const.ELECTRICITY_PRODUCED]
        frame_tz = frame.index.tz  # type: ignore
        assert frame_tz is not None

        start_ts = pd.Timestamp(baseline_start, tz=frame_tz)
        end_ts = pd.Timestamp(baseline_end, tz=frame_tz)
        baseline_frame = frame.loc[
            start_ts:end_ts,
            columns,
        ]

        # The common happy path is a full 12-month baseline with complete data.
        # In that case we can keep true calendar-month regression points, which
        # makes the reference easier to interpret and avoids unnecessary custom
        # bucketing. As soon as the baseline is irregular or any baseline day is
        # unusable, we fall back to the balanced month-like bucketing logic.
        if self._is_exact_year_period(
            baseline_start, baseline_end
        ) and self._has_complete_baseline_data(
            baseline_frame,
            baseline_start=baseline_start,
            baseline_end=baseline_end,
            predictors=predictors,
        ):
            return baseline_frame.resample("MS").sum()

        baseline_frame = baseline_frame.dropna(subset=columns)
        baseline_index = baseline_frame.index
        bucket_count = self._choose_bucket_count(len(baseline_index))
        bucket_sizes = self._bucket_sizes(len(baseline_index), bucket_count)

        bucket_labels: list[int] = []
        bucket_starts: list[pd.Timestamp] = []
        cursor = 0

        for bucket_id, bucket_size in enumerate(bucket_sizes):
            bucket_labels.extend([bucket_id] * bucket_size)
            bucket_starts.append(baseline_index[cursor])
            cursor += bucket_size
        bucket_start_map = pd.Series(bucket_starts, index=range(bucket_count))

        reference = (
            baseline_frame
            # Buckets are assigned after dropping invalid baseline days, so each
            # bucket represents a balanced amount of usable data rather than a
            # calendar slice that may be mostly outage.
            .assign(bucket=bucket_labels)
            .groupby("bucket", sort=True)[columns]
            .sum()
        )

        reference.index = pd.DatetimeIndex(bucket_start_map.loc[reference.index].to_list())
        return reference

    def _is_complete_calendar_year(self, yearly_frame: pd.DataFrame) -> bool:
        """Return whether a grouped yearly frame covers a full calendar year."""
        yearly_index = yearly_frame.index
        year = int(yearly_index[0].year)
        first_day = yearly_index[0].date()
        last_day = yearly_index[-1].date()
        expected_last_day = dt.date(year, 12, 31)

        if first_day != dt.date(year, 1, 1) or last_day != expected_last_day:
            return False

        expected_days = 366 if pd.Timestamp(year=year, month=1, day=1).is_leap_year else 365
        return len(yearly_frame) == expected_days

    def _relative_noise(
        self,
        reference: pd.DataFrame,
        reference_prediction: pd.Series,
        weight_count: int,
    ) -> float | None:
        """Return the relative noise `s` of the reference fit.

        The residual of each bucket is assumed to scale with its predicted
        production: `s² = Σ r² / Σ P̂² · n / (n − k)`. Pooling this way keeps the
        small winter buckets from dominating, as a mean of per-bucket ratios would.
        None when there are not more buckets than weights, or no prediction.
        """
        bucket_count = len(reference)
        degrees_of_freedom = bucket_count - weight_count
        if degrees_of_freedom <= 0:
            return None

        residuals = reference[const.ELECTRICITY_PRODUCED] - reference_prediction
        predicted_squares = float((reference_prediction**2).sum())
        if predicted_squares <= 0:
            return None

        variance = float((residuals**2).sum()) / predicted_squares
        return math.sqrt(variance * bucket_count / degrees_of_freedom)

    def _period_noise(self, relative_noise: float | None, prediction: pd.Series) -> float | None:
        """Return the relative noise of a period's total production.

        With independent month-like residuals of relative size `s`, the sum over the
        period has `σ = s · √(Σ P̂²) / Σ P̂`: about `s / √12` for a full year and wider
        for a year with fewer months.
        """
        if relative_noise is None:
            return None
        total = float(prediction.sum())
        if total <= 0:
            return None
        return relative_noise * math.sqrt(float((prediction**2).sum())) / total

    def _trend(
        self,
        points: list[tuple[int, float, float | None]],
        reference_year: int | None,
        reference_noise: float | None,
        warnings: list[PVWarning],
    ) -> PVTrend | None:
        """Fit a straight line through `(year, relative error, noise)` of complete years.

        The reference year counts as a point at zero when it is a calendar year not
        already among the points, since the other years are measured against it.
        The noise excludes the uncertainty of the reference fit itself: that is the
        same offset in every year and does not change the slope.
        The fit is weighted by `1 / σ²`. Its standard error is scaled up by the
        scatter of the points around the line when that scatter is larger than the
        uncertainties predict, so year-to-year noise the monthly residuals miss is
        not hidden. Without uncertainties, the fit is unweighted, the standard
        error comes from the scatter alone, and a `trend_unweighted` warning is added.
        """
        points = list(points)
        if reference_year is not None and all(year != reference_year for year, _, _ in points):
            points.append((reference_year, 0.0, reference_noise))
        if len(points) < self.minimum_trend_years:
            return None

        points.sort()
        years = np.array([year for year, _, _ in points], dtype=float)
        values = np.array([value for _, value, _ in points], dtype=float)
        sigmas = [sigma for _, _, sigma in points]
        weighted = all(sigma is not None and sigma > 0 for sigma in sigmas)
        weights = 1 / np.array(sigmas, dtype=float) ** 2 if weighted else np.ones(len(points))
        if not weighted:
            unweighted_years = [year for year, _, sigma in points if sigma is None or sigma <= 0]
            warnings.append(
                PVWarning(
                    code=PVWarningCode.TREND_UNWEIGHTED,
                    message=(
                        "The trend is an unweighted fit: years "
                        f"{', '.join(str(year) for year in unweighted_years)} have no "
                        "uncertainty, so its standard error comes from the scatter alone."
                    ),
                    context={"years": unweighted_years},
                )
            )

        mean_year = float(np.sum(weights * years) / np.sum(weights))
        mean_value = float(np.sum(weights * values) / np.sum(weights))
        spread = float(np.sum(weights * (years - mean_year) ** 2))
        slope = float(np.sum(weights * (years - mean_year) * (values - mean_value)) / spread)
        residuals = values - (mean_value + slope * (years - mean_year))
        reduced_chi_square = float(np.sum(weights * residuals**2)) / (len(points) - 2)

        if weighted:
            standard_error = math.sqrt(max(1.0, reduced_chi_square) / spread)
        else:
            standard_error = math.sqrt(reduced_chi_square / spread)

        first_year = int(years[0])
        return PVTrend(
            slope=slope,
            slope_standard_error=standard_error,
            intercept=mean_value + slope * (first_year - mean_year),
            first_year=first_year,
            last_year=int(years[-1]),
            year_count=len(points),
        )

    def analyze(self, input_data: PVLongTermAnalysisInput) -> PVLongTermAnalysisOutput:
        """Run the analysis and return typed yearly metrics and diagnostics."""
        frame = self._prepare_daily_frame(input_data)
        predictors = self._predictor_columns(frame)
        warnings = self._horizontal_gap_warnings(frame, predictors)
        # A day without irradiance cannot contribute to the regression predictors,
        # so we exclude the whole day from analysis even if production happened to
        # be present. With two predictors, a day needs both.
        frame = frame.dropna(subset=predictors).copy()
        if frame.empty:
            raise ValueError("Input must contain at least one day with solar_radiation data.")
        baseline_start, baseline_end, baseline_source, baseline_warnings = (
            self._resolve_baseline_period(input_data, frame, predictors)
        )
        warnings.extend(baseline_warnings)
        # Days before the reference period are not analysed: they are start-up, or data
        # the reference was chosen to leave out. So no result year lies before the
        # reference period, though the first one can overlap it.
        frame = frame[frame.index >= pd.Timestamp(baseline_start, tz=frame.index.tz)]  # type: ignore[attr-defined]

        regression, reference, intercept, r_squared = self._fit_reference(
            frame, baseline_start, baseline_end, predictors
        )
        coefficients = linear_regression_coefficients(regression, predictors)
        reference_prediction = predict_linear_regression(regression, reference, x_name=predictors)
        relative_noise = self._relative_noise(
            reference, reference_prediction, weight_count=len(predictors)
        )
        # The noise of the reference fit is a shared offset in every year's result.
        reference_noise = self._period_noise(relative_noise, reference_prediction)
        trend_points: list[tuple[int, float, float | None]] = []

        yearly_results: list[PVYearResult] = []
        year_index = frame.index.year  # type: ignore
        first_year = int(year_index[0])
        reference_year = (
            baseline_start.year
            if self._is_calendar_year_period(baseline_start, baseline_end)
            else None
        )

        for year, yearly_frame in frame.groupby(year_index):
            complete_year = self._is_complete_calendar_year(yearly_frame)
            if year == first_year and not complete_year:
                continue
            if not yearly_results and reference_year == int(year):
                continue

            actual_monthly = (
                yearly_frame[const.ELECTRICITY_PRODUCED].fillna(0.0).resample("MS").sum()
            )
            irradiance_monthly = (
                yearly_frame[predictors]
                .resample("MS")
                .sum()
                .reindex(actual_monthly.index, fill_value=0.0)
            )

            prediction_series = predict_linear_regression(
                regression,
                irradiance_monthly,
                x_name=predictors,
            )

            actual = float(actual_monthly.sum())
            prediction = float(prediction_series.sum())
            error = actual - prediction
            # Relative to the prediction, so a year with an outage bottoms out at -100%
            # instead of dividing by a near-zero actual. The fit has no intercept and
            # non-negative weights, so the prediction is never negative. It is zero only
            # when the year's irradiance is all zero, and then there is no ratio.
            if prediction > 0:
                relative_error = error / prediction
            else:
                relative_error = 0.0 if actual == 0 else None
            year_noise = self._period_noise(relative_noise, prediction_series)
            uncertainty = (
                math.hypot(year_noise, reference_noise)
                if relative_error is not None
                and year_noise is not None
                and reference_noise is not None
                else None
            )
            if complete_year and relative_error is not None:
                trend_points.append((int(year), relative_error, year_noise))

            yearly_results.append(
                PVYearResult(
                    year=int(year),
                    actual_production=actual,
                    predicted_production=prediction,
                    error=error,
                    relative_error=relative_error,
                    complete_year=complete_year,
                    relative_error_uncertainty=uncertainty,
                    label=self._label(relative_error, yearly_frame, baseline_start, baseline_end),
                )
            )

        trend = self._trend(
            trend_points,
            reference_year=reference_year,
            reference_noise=reference_noise,
            warnings=warnings,
        )

        return PVLongTermAnalysisOutput(
            reference=input_data.reference,
            baseline_period=PVBaselinePeriod(
                start=baseline_start, end=baseline_end, source=baseline_source
            ),
            yearly_results=yearly_results,
            regression_diagnostics=PVRegressionDiagnostics(
                coefficient=coefficients[const.SOLAR_RADIATION],
                coefficient_horizontal=coefficients.get(const.SOLAR_RADIATION_HORIZONTAL),
                intercept=intercept,
                r_squared=r_squared,
            ),
            trend=trend,
            warnings=warnings,
        )
