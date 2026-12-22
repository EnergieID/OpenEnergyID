# Long-term PV evolution

## Problem Statement

A PV system's production varies from year to year mainly because the weather varies. To see
whether a system itself is performing worse — degradation, soiling, a failing string, an
inverter that trips — the weather has to be taken out first. `openenergyid.pv_evolution`
answers one question per calendar year:

> Given the irradiance this year, how much should this system have produced, judged by how it
> behaved in its own reference period, and how far was it off?

The system's own history is the reference, so the analysis needs no metadata: no peak power,
tilt, azimuth or shading description.

## Method

### 1. Daily input

One row per local calendar day, with:

| Column | Meaning | Required |
| --- | --- | --- |
| `electricity_produced` | PV production | yes |
| `solar_radiation` | irradiance on a tilted plane (typically 35° facing south) | yes |
| `solar_radiation_horizontal` | global horizontal irradiance, same unit | no |

A day without irradiance cannot be predicted, so it is dropped from both the actual and the
predicted totals. When `solar_radiation_horizontal` is used, a day needs both series; the days
that have the tilted series but not the horizontal one are reported in a
`horizontal_irradiance_incomplete` warning, since a horizontal series that starts late removes
whole years. A day without production is left out of the reference fit, but counts as zero in the yearly totals
(an outage is real lost production).

### 2. Reference period and buckets

The reference period is an explicit `baselineStart` / `baselineEnd`, or else picked from the
data (see [Automatic reference period](#automatic-reference-period)). Days before it are not
analysed. `baselinePeriod.source` says which: `custom`, `automatic`, or `default` (the first
12 months of data, when no window can be picked). Its usable days are summed into about twelve month-like buckets (25–35 days
each; true calendar months when the period is exactly one complete year). Daily data is too
noisy to fit on directly. Monthly sums average out clouds and timing, and still keep the
seasonal shape that the model has to learn.

### 3. The model

Production per bucket is fitted as a weighted sum of irradiance, with no intercept and with
non-negative weights:

```
P = a · G_tilted                      (tilted series only)
P = a · G_tilted + b · G_horizontal   (both series)
a, b ≥ 0
```

This is non-negative least squares (`LinearRegression(positive=True, fit_intercept=False)`).
No intercept, because no light means no production. Non-negative, because a system cannot
produce less when there is more light.

### 4. Yearly result

Each calendar year's monthly irradiance sums go through the fitted model to give the predicted
production. The output per year is:

- `error = actual − predicted`
- `relativeError = error / predicted`, so −1 means no production at all
- `completeYear`, false for the current (incomplete) year or a year with dropped days

The first, partial year is skipped. A complete calendar year that is the reference period
itself is skipped as well, since it would trivially match. Since days before the reference
period are not analysed, no result year lies before it, so a report can show
`baselinePeriod` as the row above the results. The first result year can overlap the
reference period: one that starts mid-year runs into the next year, and a custom period of
several years contains its own first results.

Each year also gets a `label`, its relative error judged against the decline that is
expected since the reference period:

| Label | Relative error |
| --- | --- |
| `better_than_expected` | above +2% |
| `normal_degradation` | from +2% down to 3 points below the expected decline |
| `higher_than_normal` | down to 10 points further |
| `severe` | lower |

The expected decline is 1% per year between the middle of the reference period and the
middle of the year's data: about −2% two years on. The 3-point tolerance holds a year's noise
and the small step a fit often shows outside its own reference period; without it, most
healthy systems came out below the line. There is no label for bad data: a meter that
reports too little and a system that produces too little look the same. All thresholds are
attributes of `LongTermPVAnalyzer`.

An incomplete year is labelled too, once it has 120 days with irradiance: a system that
stops producing in June should not have to wait for the end of the year, and one missing day
of irradiance should not hide the label of a finished year. With fewer days the relative
error mostly reflects which months are present, so the label is null. On 240 complete
system-years, cut off partway through the year:

| Data up to the end of | Same label as the full year | `severe` | of which the full year was normal or better |
| --- | ---: | ---: | ---: |
| February | 46% | 58 | 14 |
| April | 70% | 18 | 1 |
| June | 85% | 19 | 1 |
| August | 90% | 20 | 1 |
| October | 94% | 17 | 0 |

The label is also null when `relativeError` is null.

`regressionDiagnostics` reports the weights (`coefficient` = `a`, `coefficientHorizontal` =
`b`, or null without the horizontal series), the intercept (always 0) and the R² of the fit on
the reference buckets.

### 5. Uncertainty and trend

A single year is off by a few percent from noise alone, so a yearly result means little
without its uncertainty. And the slow decline the analysis is meant to show is better read
from the trend over the years than from any one year.

**Residual noise.** The reference buckets do not fit exactly. Their residuals
`r = P − P̂` give the relative noise of the fit, assuming a bucket's residual scales with its
predicted production:

```
s² = Σ r² / Σ P̂² · n / (n − k)      n buckets, k weights
```

Pooling this way keeps the small winter buckets from dominating, as an average of per-bucket
ratios would.

**Per-year uncertainty.** With independent monthly residuals, a period's total has a relative
noise of `s · √(Σ P̂²) / Σ P̂` over its predicted months: about `s / √12` for a full year,
wider for a year with fewer months. A year's result is measured against the reference fit,
which carries the same kind of noise over its own buckets. `relativeErrorUncertainty` is the
two combined (`√(σ_year² + σ_reference²)`), as one standard deviation in the unit of
`relativeError`: about two thirds of the time the true deviation lies within ±1σ, and about
95% within ±2σ.

**Trend.** `trend` is a straight line through the relative errors of the complete years,
fitted by weighted least squares with weight `1 / σ_year²`. The reference fit's noise is left
out of these weights: it shifts every year by the same amount and does not change the slope.
When the reference period is a calendar year that is not itself among the results, it counts
as a point at zero, since every other year is measured against it.

- `slope` is the change in relative error per year, so −0.01 is a loss of 1% per year.
- `slopeStandardError` is the standard error of the weighted fit, scaled up by
  `√χ²_red` when the years scatter around the line more than their uncertainties predict.
  Year-to-year noise that the monthly residuals miss, such as a bias in one year's irradiance
  data, then widens the error instead of being hidden.
- `intercept` is the fitted relative error in `firstYear`; the line is
  `intercept + slope · (year − firstYear)`.
- `trend` is null with fewer than three points.

On 42 residential systems with five to six years of data, about two thirds of the yearly
points fell within one standard deviation of their trend line. Well-fitting systems
(R² above 0.97) had a yearly uncertainty of about 1–3.5% and a slope standard error of about
0.3–1.5% per year.

## Why two irradiance series

### The bias of one tilted series

With only `solar_radiation`, the weight `a` is a single ratio of production to irradiance for
the whole year. That assumes the system follows the seasonal shape of a 35° south-facing
plane. That plane gains a lot in winter from its tilt toward the low sun, so its seasonal
curve is flatter than what many real systems see. Flatter roofs, east/west layouts, and
systems shaded in winter all produce relatively less in winter than the tilted series implies.

For a complete year this cancels: `a` was fitted on a complete year, so the winter
over-prediction and the summer under-prediction sum to roughly zero. For an incomplete year
it does not cancel. After January and February, the prediction is mostly winter months and
too high, and the year-to-date result reads far too low. By late summer it has swung the other
way.

### The mix

Horizontal irradiance has the opposite shape: strong in summer, weak in winter. A fitted mix
`a · G_tilted + b · G_horizontal` can produce any seasonal curve between the two. The ratio
`a : b` is chosen per system from its own reference period. In effect this is an orientation
fit, without asking anyone for the tilt or azimuth.

The weights are not a physical orientation and should not be read as one. They are the
combination of the two daily series that best reproduces the system's seasonal profile.

### Why the weights must be non-negative

The two series are strongly correlated (both follow the sun). With only about twelve buckets,
an unconstrained fit can choose a large positive weight on one and a large negative weight on
the other. These cancel on the reference period and extrapolate badly to any other year. With
the non-negativity constraint, the worst case is that one weight is zero. That is the
single-series model, so the mix can only match or improve on it within the reference period.

### Evidence

Evaluated on 215 systems with daily data from 2019 to 2025, comparing each
year-to-date result with the full-year result for the same year (median gap):

| Year-to-date after | Tilted series only | Tilted + horizontal |
| --- | ---: | ---: |
| February | −22% | −7% |
| April | −6% | −1% |
| August | +3% | +0.5% |

Complete-year results barely change. A full fit on hourly east, south and west plane-of-array
irradiance gave the same improvement, so the two daily series are enough.

## Automatic reference period

The first 12 months of data are often a poor reference: a system that starts mid-month, or
runs at a fraction of its power for a few weeks, or has a bad month in its first year, gives
a reference fit that makes every later year look too good or too bad. Picking a period by
hand fixes that, but it does not scale. Without an explicit period, the analyzer picks one:

1. **Start-up.** The first real day is the first day with production whose next 7 days
   (at least 5 with data) reach 40% of the series' median production per unit of tilted
   irradiance. Days before it are left out.
2. **Candidates.** 12-month windows starting on the first real day and on each of the next
   18 month starts, as far as the data reaches. Each is fitted as described above.
3. **Pick.** The earliest window whose R² is within 0.005 of the best candidate's.

Preferring the earliest window keeps the years of results that a marginally better later
window would drop; the 18-month cap bounds what can be lost. The tolerance is what made
the picks agree with a manual review: on two portfolios of 155 systems, 64 of which had a
hand-picked reference period, the pick gave the same yearly results (within 1 point) as the
hand-picked period for 57 of the 64. Optionally, `picker_accept_r_squared` (off by default)
also accepts the earliest window above a fixed R². It never rejects a window; at 0.97 it kept
start-up months that the manual review had left out, in a third of the cases.

When no window can be fitted, the default first 12 months are used. Each stretch left out is
reported in a `reference_data_skipped` warning, with `start`, `end`, `days` and a `reason`:
`startup` for near-zero production, `better_fit` when a later window fit better, or `custom`
for the days before an explicit `baselineStart`.

## What this does not fix

- **Long-term drift.** A slow decline over the years is what the analysis is meant to show,
  whether it comes from the panels or from a trend in the irradiance source.
- **Changes to the installation.** Extra panels, a replaced inverter or a meter that changes
  scope break the comparison with the reference period. The analysis assumes one unchanged
  system.
- **Short incomplete years.** Two months of data remain noisier than a full year. The mix
  removes most of the systematic bias (see the table above), not the noise.

## Backward compatibility

`solar_radiation_horizontal` is optional. Without it, or when it holds no values, the model is
the single-series fit and the output is identical to before, with
`coefficientHorizontal: null`.

`relativeErrorUncertainty` and `trend` are new fields; clients that ignore unknown fields are
unaffected.

Since 0.8.0:

- Without an explicit period, the reference period is picked automatically instead of being
  the first 12 months, so results change for systems with a poor first year. Pass
  `baselineStart` / `baselineEnd` to keep a period fixed.
- Days before an explicit `baselineStart` are no longer analysed, so a year before the
  reference period no longer gets a result. A `reference_data_skipped` warning reports them.
- `baselinePeriod.source`, the yearly `label` and the `reference_data_skipped` warning are
  new; clients that ignore unknown fields are unaffected.
