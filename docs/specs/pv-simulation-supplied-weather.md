# PV simulation on supplied weather, scaled to a normal year

## Problem Statement

`pvlibsimulation` downloads a typical meteorological year from PVGIS for every request. That
is a good estimate of the long-term yield, but its hours are not those of any real year. When
the simulated production is combined with measured data of a real period (consumption,
day-ahead prices), the two do not line up hour by hour: a sunny hour in the typical year can
fall on an overcast, expensive hour in reality. Prices and solar production are correlated, so
this misstates the value of the production.

Simulating on the weather of the real period fixes the alignment, but makes the yield that of
one particular year, which can be well above or below the long-term average.

## Approach

Two optional fields on `PVLibSimulationInput`:

| Field | Meaning |
| --- | --- |
| `weather` | Hourly weather of the simulated period. Replaces the PVGIS download. |
| `monthly_normal_ghi` | Long-term normal global horizontal irradiation per calendar month, kWh/m². Requires `weather`. |

With both, the simulation keeps the hourly pattern of the real period and the monthly yield
of a normal year. Without either, nothing changes.

### Supplied weather

A `TimeDataFrame` with columns `ghi`, `dni` and `dhi` (W/m², required) and `temp_air` (°C)
and `wind_speed` (m/s, optional; pvlib uses 20 °C and 0 m/s when a column is left out or
entirely empty). Each value is the mean of the hour that **ends** at its timestamp, as
satellite products and reanalyses such as SARAH3 and ERA5 report it. It has to cover `start` to `end` in the location's timezone.

`prepare_supplied_weather` turns it into the quarter-hourly frame the model chain runs on:

1. Reindex to a complete hourly grid. Gaps of up to 3 hours are interpolated in time; a
   longer gap, or a missing hour at either end of the period, is a validation error.
2. Move each value to the middle of its hour.
3. Interpolate to quarter hours. The first and last quarter hours of the period take the
   nearest value.

### Scaling to a normal year

For every month, `monthly_scaling_factors` computes

```
factor = normal GHI of the month / GHI of the supplied weather in that month
```

and the simulated production of that month is multiplied by it. A month only partly inside
the period is compared with the normal pro rata to the hours it covers. Production of the
later years of a financial projection is derived from the year-1 result, so it is scaled as
well.

Scaling production by a horizontal irradiance ratio is an approximation: the irradiance on a
tilted plane does not change in exactly the same proportion. Over a month the difference is
small.

## Example

A 3.2 kWp south-facing system at 35° in Brussels, 1 December 2025 to 1 December 2026, with
SARAH3 irradiance and ERA5 temperature and wind (Open-Meteo archive), and the SARAH3 monthly
mean of 2000–2024 as the normal:

| Weather | Yield (kWh) |
| --- | --- |
| PVGIS typical year | 3256 |
| SARAH3, the period itself | 3589 |
| SARAH3, scaled to the 2000–2024 normal | 3209 |

The period had 11.6 % more horizontal irradiation than the 2000–2024 average; scaling takes
10.6 % off the yield.
