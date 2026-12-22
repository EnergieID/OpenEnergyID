"""Tests for the smart battery simulator, on synthetic data only."""

import asyncio
import time

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from openenergyid import const
from openenergyid.abstractsim import SimulationWarningCode
from openenergyid.battsim import BatterySimulationInput
from openenergyid.battsim.main import get_simulator
from openenergyid.battsim.selfconsumption import (
    SelfConsumptionBatterySimulationInput,
    SelfConsumptionBatterySimulator,
)
from openenergyid.battsim.smart import (
    SmartBatterySimulationInput,
    SmartBatterySimulator,
)
from openenergyid.battsim.smart.planner import InfeasiblePlan, Planner, PlanningBattery
from openenergyid.cost.marginal import MarginalPrices
from openenergyid.models import TimeDataFrame
from openenergyid.sim import FullSimulationInput, run_simulation, simulate_frames

from ..cost.conftest import isolate_index_registry, make_contract  # noqa: F401

TZ = "Europe/Brussels"
BATTERY = {"capacity": 10.0, "power": 5.0, "loss_factor": 0.05}


def _site(days: int = 28, start: str = "2025-05-01", produced: bool = True) -> pd.DataFrame:
    """A PV home on a dynamic tariff: midday surplus, an evening peak, cheap nights and middays."""
    index = pd.date_range(start, periods=96 * days, freq="15min", tz=TZ)
    hour = np.asarray(index.hour + index.minute / 60)
    day = np.asarray((index.normalize() - index[0].normalize()).days)
    weather = 0.6 + 0.4 * np.sin(day * 1.7) ** 2  # some days sunnier than others
    pv = np.clip(np.sin((hour - 6) / 14 * np.pi), 0, None) * 1.2 * weather
    load = 0.1 + 0.4 * ((hour >= 17) & (hour < 21)) + 0.05 * np.cos(hour)
    net = load - pv
    frame = pd.DataFrame(
        {
            const.ELECTRICITY_DELIVERED: np.maximum(net, 0.0),
            const.ELECTRICITY_EXPORTED: np.maximum(-net, 0.0),
            const.PRICE_ELECTRICITY_DELIVERED: np.select(
                [hour < 6, (hour >= 11) & (hour < 15), (hour >= 17) & (hour < 21)],
                [0.15, 0.10, 0.45],
                0.30,
            ),
            const.PRICE_ELECTRICITY_EXPORTED: np.where((hour >= 12) & (hour < 14), -0.02, 0.03),
        },
        index=index,
    )
    if produced:
        frame[const.ELECTRICITY_PRODUCED] = pv
    return frame


def _simulator(frame: pd.DataFrame, **params) -> SmartBatterySimulator:
    return SmartBatterySimulator(data=frame, timezone=TZ, **(BATTERY | params))


def _energy_cost(frame: pd.DataFrame, result: pd.DataFrame) -> float:
    """The grid bill of `result` at the price columns of `frame`."""
    return float(
        (result[const.ELECTRICITY_DELIVERED] * frame[const.PRICE_ELECTRICITY_DELIVERED]).sum()
        - (result[const.ELECTRICITY_EXPORTED] * frame[const.PRICE_ELECTRICITY_EXPORTED]).sum()
    )


def _codes(simulator: SmartBatterySimulator) -> set[SimulationWarningCode]:
    return {w.code for w in simulator.warnings}


@pytest.fixture(scope="module")
def site() -> pd.DataFrame:
    return _site()


@pytest.fixture(scope="module")
def forecast_run(site: pd.DataFrame) -> pd.DataFrame:
    return _simulator(site).simulation_results


class TestInput:
    def test_parses_from_the_union(self) -> None:
        from pydantic import TypeAdapter

        input_ = TypeAdapter(BatterySimulationInput).validate_python(
            {"type": "smartbatterysimulation", "capacity": 10, "power": 5}
        )

        assert isinstance(input_, SmartBatterySimulationInput)
        assert (input_.charge_power, input_.discharge_power) == (5, 5)
        assert input_.replan_hours == 4
        assert input_.grid_limit_kw is None

    def test_rejects_an_unsupported_replan_interval(self) -> None:
        with pytest.raises(ValidationError):
            SmartBatterySimulationInput(capacity=10, power=5, replan_hours=5)

        with pytest.raises(ValueError, match="replan_hours"):
            _simulator(_site(days=1), replan_hours=0)

    @pytest.mark.parametrize(
        "input_type", [SmartBatterySimulationInput, SelfConsumptionBatterySimulationInput]
    )
    @pytest.mark.parametrize("loss_factor", [-0.1, 1.0, 1.5])
    def test_rejects_an_impossible_loss_factor(self, input_type, loss_factor: float) -> None:
        with pytest.raises(ValidationError):
            input_type(capacity=10, power=5, loss_factor=loss_factor)

    def test_factory_builds_the_smart_simulator(self, site: pd.DataFrame) -> None:
        input_ = SmartBatterySimulationInput(capacity=10, power=5, seed=3)

        simulator = get_simulator(input_, site, timezone=TZ)

        assert isinstance(simulator, SmartBatterySimulator)
        assert simulator.seed == 3


class TestPhysics:
    def test_energy_balance_holds_every_interval(
        self, site: pd.DataFrame, forecast_run: pd.DataFrame
    ) -> None:
        r = forecast_run
        before = site[const.ELECTRICITY_DELIVERED] - site[const.ELECTRICITY_EXPORTED]
        after = r[const.ELECTRICITY_DELIVERED] - r[const.ELECTRICITY_EXPORTED]
        battery = -r[const.ELECTRICITY_CHARGED] - r[const.ELECTRICITY_DISCHARGED]

        np.testing.assert_allclose(
            after, before + battery + r[const.ELECTRICITY_CURTAILED], atol=1e-9
        )
        assert (r[const.ELECTRICITY_DELIVERED] >= 0).all()
        assert (r[const.ELECTRICITY_EXPORTED] >= -1e-12).all()

    def test_state_of_energy_stays_in_bounds_and_follows_the_flows(
        self, forecast_run: pd.DataFrame
    ) -> None:
        r = forecast_run
        s = r[const.STATE_OF_ENERGY].to_numpy()
        c, d = -r[const.ELECTRICITY_CHARGED].to_numpy(), r[const.ELECTRICITY_DISCHARGED].to_numpy()

        assert s.min() >= -1e-9 and s.max() <= BATTERY["capacity"] + 1e-9
        np.testing.assert_allclose(s[1:], s[:-1] + 0.95 * c[:-1] - 1.05 * d[:-1], atol=1e-9)
        assert c.max() <= BATTERY["power"] * 0.25 + 1e-9
        assert d.max() <= BATTERY["power"] * 0.25 + 1e-9

    def test_curtails_only_at_a_negative_injection_price(
        self, site: pd.DataFrame, forecast_run: pd.DataFrame
    ) -> None:
        curtailed = forecast_run[const.ELECTRICITY_CURTAILED]

        assert curtailed.sum() > 0
        assert (site.loc[curtailed > 0, const.PRICE_ELECTRICITY_EXPORTED] < 0).all()
        np.testing.assert_allclose(
            forecast_run[const.ELECTRICITY_PRODUCED],
            site[const.ELECTRICITY_PRODUCED] - curtailed,
        )

    def test_curtailment_does_not_change_consumption(self, site: pd.DataFrame) -> None:
        r = _simulator(site, capacity=0.0).simulation_results

        assert r[const.ELECTRICITY_CURTAILED].sum() > 0
        before, after = (
            f[const.ELECTRICITY_DELIVERED]
            + f[const.ELECTRICITY_PRODUCED]
            - f[const.ELECTRICITY_EXPORTED]
            for f in (site, r)
        )
        np.testing.assert_allclose(after, before, atol=1e-9)

    def test_missing_intervals_pass_through_with_the_battery_idle(self) -> None:
        frame = _site(days=10)
        gap = frame.index[96 * 8 : 96 * 8 + 8]
        frame.loc[gap, const.ELECTRICITY_DELIVERED] = np.nan

        r = _simulator(frame).simulation_results

        assert r.loc[gap, const.ELECTRICITY_DELIVERED].isna().all()
        assert (r.loc[gap, const.ELECTRICITY_CHARGED] == 0).all()
        assert (r.loc[gap, const.ELECTRICITY_DISCHARGED] == 0).all()


class TestPlanner:
    BATTERY = PlanningBattery(capacity=10, charge_max=1.25, discharge_max=1.25, loss=0.05, wear=0.0)

    @pytest.mark.parametrize("capacity_price", [0.0, 4.0])
    def test_offtake_cheaper_than_injection_is_bounded(self, capacity_price: float) -> None:
        n = 96
        load, pv = np.full(n, 0.2), np.full(n, 0.5)

        plan = Planner(self.BATTERY, 0.25, capacity_price).plan(
            load,
            pv,
            np.full(n, -0.10),
            np.full(n, 0.03),
            0.0,
            month=np.zeros(n, dtype=int),
            peak_min=np.zeros(1),
        )

        assert plan.gi.max() <= 0.2 + 1.25 + 1e-9
        np.testing.assert_allclose(
            plan.gi - plan.ge, load - pv + plan.k + plan.c - plan.d, atol=1e-6
        )

    def test_an_impossible_plan_is_infeasible(self) -> None:
        n = 4
        with pytest.raises(InfeasiblePlan):
            Planner(self.BATTERY, 0.25).plan(
                np.ones(n), np.zeros(n), np.ones(n), np.zeros(n), 0.0, grid_max=0.5
            )

    def test_another_failure_is_not_reported_as_infeasible(self) -> None:
        n = 4
        planner = Planner(self.BATTERY, 0.25)
        planner._highs.setOptionValue("time_limit", 0.0)

        with pytest.raises(RuntimeError, match="failed") as excinfo:
            planner.plan(np.ones(n), np.zeros(n), np.ones(n), np.zeros(n), 0.0)
        assert not isinstance(excinfo.value, InfeasiblePlan)


class TestValue:
    @pytest.mark.parametrize("capacity_price", [0.0, 4.0])
    def test_runs_on_a_negative_offtake_price(self, capacity_price: float) -> None:
        frame = _site(days=10)
        frame[const.PRICE_ELECTRICITY_DELIVERED] = -0.10

        r = _simulator(frame, capacity_price=capacity_price).simulation_results

        assert r[const.ELECTRICITY_CHARGED_FROM_GRID].sum() > 0

    def test_perfect_foresight_beats_forecasts_beats_self_consumption(
        self, site: pd.DataFrame, forecast_run: pd.DataFrame
    ) -> None:
        perfect = _simulator(site, foresight="perfect").simulation_results
        self_consumption = SelfConsumptionBatterySimulator(
            data=site, capacity=10.0, power=5.0, loss_factor=0.05
        ).simulation_results

        costs = [_energy_cost(site, r) for r in (perfect, forecast_run, self_consumption)]

        assert costs[0] <= costs[1] + 0.5  # a few cents of slack: wear is not in this bill
        assert costs[1] < costs[2]

    def test_respects_disallowed_grid_flows(self, site: pd.DataFrame) -> None:
        r = _simulator(
            site, allow_grid_charging=False, allow_export_from_battery=False
        ).simulation_results

        assert r[const.ELECTRICITY_CHARGED_FROM_GRID].max() <= 1e-9
        assert r[const.ELECTRICITY_DISCHARGED_TO_GRID].max() <= 1e-9

    def test_allowed_grid_flows_are_used_on_a_dynamic_tariff(
        self, forecast_run: pd.DataFrame
    ) -> None:
        assert forecast_run[const.ELECTRICITY_CHARGED_FROM_GRID].sum() > 0

    def test_a_grid_limit_caps_offtake_when_the_site_allows_it(self, site: pd.DataFrame) -> None:
        r = _simulator(site, grid_limit_kw=2.0).simulation_results

        assert r[const.ELECTRICITY_DELIVERED].max() <= 2.0 * 0.25 + 1e-6
        assert r[const.ELECTRICITY_EXPORTED].max() <= 2.0 * 0.25 + 1e-6


class TestPeakShaving:
    @staticmethod
    def _spiky() -> pd.DataFrame:
        """Flat prices, a 6 kW cooking spike every evening: only the capacity tariff rewards the battery."""
        frame = _site(days=35, start="2025-01-01", produced=False)
        hour = np.asarray(frame.index.hour)
        frame[const.ELECTRICITY_DELIVERED] = np.where(hour == 18, 1.5, 0.2)
        frame[const.ELECTRICITY_EXPORTED] = 0.0
        frame[const.PRICE_ELECTRICITY_DELIVERED] = 0.30
        frame[const.PRICE_ELECTRICITY_EXPORTED] = 0.0
        return frame

    def test_the_guard_keeps_the_monthly_peak_down(self) -> None:
        frame = self._spiky()
        r = _simulator(frame, capacity_price=4.0, peak_floor_kw=2.5).simulation_results

        month = frame.index.tz_convert(TZ).month
        before = (frame[const.ELECTRICITY_DELIVERED] * 4).groupby(month).max()
        after = (r[const.ELECTRICITY_DELIVERED] * 4).groupby(month).max()
        assert (before == 6.0).all()
        assert (after <= 2.5 + 1e-6).all()

    @pytest.mark.parametrize("days", [(3,), (12,), (12, 13, 14)])
    @pytest.mark.parametrize("whole_day", [False, True])
    def test_an_offtake_gap_does_not_cost_the_peak_shaving(self, days, whole_day: bool) -> None:
        frame = self._spiky()
        gap = np.isin((frame.index - frame.index[0]).days, days)
        gap &= whole_day | (frame.index.hour == 18)
        frame.loc[gap, const.ELECTRICITY_DELIVERED] = np.nan

        r = _simulator(frame, capacity_price=4.0, peak_floor_kw=2.5).simulation_results

        assert r[const.ELECTRICITY_DELIVERED].max() * 4 <= 2.5 + 1e-6

    def test_a_metered_peak_in_an_injection_gap_counts(self) -> None:
        """The battery cannot shave it, and then has no reason to stay below it that month."""
        frame = self._spiky()
        gap = (frame.index.day == 13) & (frame.index.month == 1) & (frame.index.hour == 18)
        frame.loc[gap, const.ELECTRICITY_EXPORTED] = np.nan

        r = _simulator(frame, capacity_price=4.0, peak_floor_kw=2.5).simulation_results

        kw = r[const.ELECTRICITY_DELIVERED] * 4
        january = frame.index.month == 1
        assert kw[january & (frame.index.day < 13)].max() <= 2.5 + 1e-6
        assert kw[gap].max() == 6.0
        assert r.loc[january & (frame.index.day > 14), const.ELECTRICITY_DISCHARGED].sum() < 1e-6
        assert kw[~january].max() <= 2.5 + 1e-6

    @pytest.mark.parametrize(
        ("peaks", "worth_it"),
        [
            ([3.0] * 11 + [40.0], True),  # one month over, eleven under
            ([6.5] * 12, True),  # all slightly over, and within the battery's reach
            ([20.0] * 12, False),  # all out of reach
        ],
    )
    def test_shaves_unless_the_ceiling_is_out_of_reach(self, peaks, worth_it: bool) -> None:
        simulator = _simulator(_site(days=1))
        prices = MarginalPrices(pd.Series(), pd.Series(), 4.0, 2.5, peak_ceiling_kw=6.0)

        shaves = simulator._worth_shaving(prices, np.array(peaks) / 4, np.arange(12), 0.25)

        assert shaves == worth_it
        assert (SimulationWarningCode.NO_CAPACITY_TARIFF in _codes(simulator)) != worth_it

    def test_no_capacity_tariff_means_no_shaving_and_a_warning(self) -> None:
        frame = self._spiky()
        simulator = _simulator(frame, capacity_price=0.0, wear_cost=0.0)
        r = simulator.simulation_results

        assert SimulationWarningCode.NO_CAPACITY_TARIFF in _codes(simulator)
        assert r[const.ELECTRICITY_DISCHARGED].sum() == pytest.approx(0.0, abs=1e-9)

    def test_switched_off_peak_shaving_does_not_warn(self) -> None:
        simulator = _simulator(self._spiky(), peak_shaving=False)
        simulator.simulation_results

        assert SimulationWarningCode.NO_CAPACITY_TARIFF not in _codes(simulator)


class TestInputsAndWarnings:
    def test_injection_without_production_forecasts_the_net_and_warns(self) -> None:
        frame = _site(days=14, produced=False)
        simulator = _simulator(frame)
        r = simulator.simulation_results

        assert SimulationWarningCode.NO_PRODUCTION_DATA_NET_FORECAST in _codes(simulator)
        assert const.ELECTRICITY_PRODUCED not in r.columns

    def test_production_below_injection_warns(self) -> None:
        frame = _site(days=14)
        frame[const.ELECTRICITY_PRODUCED] *= 0.5
        simulator = _simulator(frame)
        simulator.simulation_results

        assert SimulationWarningCode.NO_PRODUCTION_DATA_NET_FORECAST in _codes(simulator)

    def test_full_production_data_does_not_warn(self, site: pd.DataFrame) -> None:
        simulator = _simulator(site)
        simulator.simulation_results

        assert SimulationWarningCode.NO_PRODUCTION_DATA_NET_FORECAST not in _codes(simulator)

    def test_needs_prices(self, site: pd.DataFrame) -> None:
        frame = site.drop(
            columns=[const.PRICE_ELECTRICITY_DELIVERED, const.PRICE_ELECTRICITY_EXPORTED]
        )

        with pytest.raises(ValueError, match="needs prices"):
            _simulator(frame).simulation_results

    def test_the_same_seed_gives_the_same_result(self) -> None:
        frame = _site(days=14)
        first = _simulator(frame, seed=7).simulation_results
        again = _simulator(frame, seed=7).simulation_results
        other = _simulator(frame, seed=8).simulation_results

        pd.testing.assert_frame_equal(first, again)
        assert not first.equals(other)

    @pytest.mark.parametrize("replan_hours", [1, 12])
    def test_every_replan_interval_runs(self, replan_hours: int) -> None:
        frame = _site(days=10)
        r = _simulator(frame, replan_hours=replan_hours).simulation_results

        assert len(r) == len(frame)
        assert r[const.ELECTRICITY_DISCHARGED].sum() > 0


class TestFullSimulation:
    def test_runs_through_the_simulation_chain_with_a_contract(self) -> None:
        frame = _site(days=31, start="2025-01-01").drop(
            columns=[const.PRICE_ELECTRICITY_DELIVERED, const.PRICE_ELECTRICITY_EXPORTED]
        )
        input_ = FullSimulationInput.model_validate(
            {
                "ex_ante_data": TimeDataFrame.from_pandas(frame).model_dump(mode="json"),
                "simulation_parameters": [
                    {"type": "smartbatterysimulation", "capacity": 5, "power": 2.5}
                ],
                "timezone": TZ,
                "return_frequencies": ["MS"],
                "cost": {
                    "contract": make_contract().model_dump(mode="json"),
                    "output_resolution": "P1M",
                },
            }
        )

        frames = asyncio.run(simulate_frames(input_))
        summary = asyncio.run(run_simulation(input_))

        for column in (
            const.ELECTRICITY_CURTAILED,
            const.ELECTRICITY_CHARGED_FROM_GRID,
            const.ELECTRICITY_DISCHARGED_TO_GRID,
        ):
            assert column in frames.ex_post.columns
        assert frames.ex_post[const.ELECTRICITY_DISCHARGED].sum() > 0
        assert summary.cost is not None
        assert summary.cost.ex_post.total < summary.cost.ex_ante.total


def test_a_year_at_the_default_replan_interval_takes_under_a_minute() -> None:
    frame = _site(days=365, start="2025-01-01")
    started = time.perf_counter()

    _simulator(frame).simulation_results

    assert time.perf_counter() - started < 60


def test_the_financial_projection_simulates_only_the_first_and_last_year(monkeypatch) -> None:
    from openenergyid.sim import years

    calls: list[int] = []
    original = years.simulate_year

    def counting(*args, **kwargs):
        calls.append(args[3])
        return original(*args, **kwargs)

    monkeypatch.setattr(years, "simulate_year", counting)
    frame = _site(days=31, start="2025-01-01").drop(
        columns=[const.PRICE_ELECTRICITY_DELIVERED, const.PRICE_ELECTRICITY_EXPORTED]
    )
    input_ = FullSimulationInput.model_validate(
        {
            "ex_ante_data": TimeDataFrame.from_pandas(frame).model_dump(mode="json"),
            "simulation_parameters": {
                "type": "smartbatterysimulation",
                "capacity": 5,
                "power": 2.5,
                "degradation_rate": 0.02,
            },
            "timezone": TZ,
            "cost": {
                "contract": make_contract().model_dump(mode="json"),
                "output_resolution": "P1M",
            },
            "financial": {"investment": 3000.0, "discount_rate": 0.03, "horizon_years": 10},
        }
    )

    summary = asyncio.run(run_simulation(input_))

    assert summary.financial is not None
    assert calls == [10]
