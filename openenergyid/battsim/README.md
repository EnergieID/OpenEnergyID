# Battery Simulation (`battsim`)

This module simulates behind-the-meter battery behavior and integrates it into the generic OpenEnergyID simulation
pipeline.

## What `battsim` does

`battsim` models how a battery changes:

- grid offtake (`electricity_delivered`)
- grid injection (`electricity_exported`)
- battery state and usage metrics (`state_of_energy`, `electricity_charged`, `electricity_discharged`,
  `battery_cycles`)

There are two battery types, chosen by the `type` of the battery parameters:

- `selfconsumptionbatterysimulation` charges from the local surplus (`electricity_exported`) and discharges to
  reduce grid offtake (`electricity_delivered`), within the battery's `capacity`, power and `loss_factor`.
- `smartbatterysimulation` (beta) plans on energy prices, the capacity tariff and forecasts, like a home energy
  management system. See [Smart battery (beta)](#smart-battery-beta) below.

## Where it fits in the full simulation flow

`run_simulation(...)` executes four outputs:

1. `ex_ante`: evaluation of original input data
2. `simulation_result`: evaluation of raw battery simulator output
3. `ex_post`: evaluation after applying battery impact onto original data
4. `comparison`: `ex_post - ex_ante`

Important:

- `simulation_result` answers: "What did the battery model produce?"
- `ex_post` answers: "What would the metered profile look like after applying the simulation?"

## Public API

- Input models:
  - `SelfConsumptionBatterySimulationInput`
  - `SmartBatterySimulationInput`
- Simulators:
  - `SelfConsumptionBatterySimulator`
  - `SmartBatterySimulator`
- Entry helpers:
  - `get_simulator(...)`
  - `apply_simulation(...)`

## Input requirements

Expected time-indexed columns:

- `electricity_delivered`
- `electricity_exported`
- optional: `electricity_produced` (passed through if present). Not needed for the battery simulation on its own, but needed to calculate selfconsumption in the ex-ante and ex-post.
- optional: `price_electricity_delivered` & `price_electricity_exported`. If included, cost calculations are included in the evaluation.

Parameters:

- `capacity` (kWh)
- `power` (kW), or `charge_power` and `discharge_power`
- `initial_charge` (kWh, default `0.0`)
- `loss_factor` (fraction, at least 0 and below 1, default `0.05`)
- `result_resolution` (default `15min`)

## Output columns (simulator results)

- `electricity_delivered`: residual grid offtake after battery discharge
- `electricity_exported`: residual grid export after battery charging
- `state_of_energy`: battery state of energy (kWh)
- `electricity_charged`: charged energy (negative sign convention in final result)
- `electricity_discharged`: discharged energy
- `battery_cycles`: equivalent full cycles
- `electricity_produced`: passed through, less any curtailment (smart battery only)

The smart battery adds:

- `electricity_curtailed`: PV production that was curtailed
- `electricity_charged_from_grid`: the part of the charged energy that came from the grid, not from PV
- `electricity_discharged_to_grid`: the part of the discharged energy that was fed into the grid, not consumed

## Sign conventions

- `electricity_charged` is negative in final simulator output
- `electricity_discharged` is positive

## Current behavior and caveats

- The self-consumption simulator is deterministic and rule-based (not market-optimized).
- Both apply power/energy constraints per time step.
- Losses are represented with a simple factor (`loss_factor`).

## Smart battery (beta)

The smart battery behaves like a battery under a home energy management system. It saves money in three ways
that a self-consumption battery cannot:

- **time-shifting** on a dynamic tariff: charging from the grid when energy is cheap and discharging (to the site
  or to the grid) when it is expensive;
- **peak shaving** under a capacity tariff: keeping the monthly offtake peak down;
- **curtailment** of PV that would be injected at a negative price.

### How it decides

Every `replan_hours` (default 4), and always at 13:00, when tomorrow's day-ahead prices are published, it solves
a linear program over the prices it knows: to midnight before 13:00, to the next midnight after. The plan uses
forecasts of consumption and PV, not the actual data. Every interval then runs on what really happens: the plan
sets a mode (charge from the grid, discharge to the grid, or neither), and otherwise the plan's value of stored
energy decides whether to discharge into the site or to store a PV surplus. A real-time guard keeps the offtake
under the month's peak target, first by charging less, then by discharging.

The forecasts come from `openenergyid.forecast`:

- **consumption:** a "zoom-in" forecast from the site's own history (the median day total of the last 14 days of
  the same kind, weekday or weekend; its spread over the day from the last 14 and 28 days), corrected during the
  day for the surprise so far;
- **PV:** the actual production with a realistic forecast error added. The error is drawn from a parametric model
  fitted on day-ahead and same-day forecasts of a panel of residential PV systems: per season and kind of day
  (clear to overcast), the daily error, its spread over the hours and its correlation between the two leads.
  `seed` makes it reproducible.

`foresight="perfect"` plans with the actual data instead: the upper bound of what the battery could earn.

### Prices

The smart battery needs prices. Either:

- pass a tariff contract in `cost` (contract-based costing): the marginal prices per interval and the capacity
  price are read off the contract (`openenergyid.cost.marginal`), whatever the region; or
- include `price_electricity_delivered` and `price_electricity_exported` columns in the data, and set
  `capacity_price` (EUR per kW per month) and `peak_floor_kw` yourself if there is a capacity tariff.

Without either, the simulation fails. When the contract has no capacity tariff, or the battery cannot bring the
site's peaks below the level where the maximum capacity charge applies, the battery does not shave peaks and the
result carries a `no_capacity_tariff` warning.

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `capacity`, `power`, `charge_power`, `discharge_power`, `initial_charge`, `loss_factor` | as above | the battery |
| `wear_cost` | 0.08 | EUR per kWh discharged: the battery only cycles when that pays |
| `peak_shaving` | `true` | plan for the capacity tariff and guard the monthly peak |
| `grid_limit_kw` | none | the connection's power limit, both ways; leave empty when unknown |
| `allow_grid_charging` | `true` | may the battery charge from the grid |
| `allow_export_from_battery` | `true` | may the battery discharge to the grid |
| `curtail` | `true` | curtail PV at a negative injection price, or above `grid_limit_kw` |
| `foresight` | `"forecast"` | `"perfect"` for the hindsight upper bound |
| `replan_hours` | 4 | 1, 2, 3, 4, 6 or 12 (12: at 05:00 and 13:00 only) |
| `seed` | 0 | seed of the PV forecast error |

Replanning every 4 hours costs only a few euros a year compared with every hour, and a year of quarter-hours
takes about 10 seconds.

### Without PV production data

The battery needs consumption and PV separately to forecast them. Without `electricity_produced`, but with
injection, it plans with offtake as consumption and injection as PV. The net that the battery sees is the same,
but the forecasts are less accurate. The result then carries a `no_production_data_net_forecast` warning, as it
does when the site injects more than its known production in more than 1% of the intervals.

### Gaps in the data

The battery idles in an interval without offtake or injection data, because the balance is unknown there. If the
offtake is known, it still counts for the month's peak, as it does on the bill. The consumption forecast fills a
gap with what it expected at that moment, so a gap does not lower later forecasts.

### Financial projection

A financial projection re-simulates every year with the degraded battery. A smart battery is slower to
simulate, so only the first and the last year are simulated and the years in between are interpolated.

### Example

```python
input_ = FullSimulationInput.model_validate(
    {
        "ex_ante_data": ...,
        "timezone": "Europe/Brussels",
        "simulation_parameters": {"type": "smartbatterysimulation", "capacity": 10, "power": 5},
        "cost": {"contract": ..., "output_resolution": "P1M"},
    }
)
result = await run_simulation(input_)
```

## Example (high-level)

```python
from openenergyid.sim import FullSimulationInput, run_simulation

# input_ = FullSimulationInput(...)
result = await run_simulation(input_, session=None)

print(result.simulation_result["total"])
print(result.ex_post["total"])
```
