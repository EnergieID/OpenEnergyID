"""Tests for the marginal prices of a contract."""

import pandas as pd
import pytest
from energy_cost import Contract

from openenergyid.cost.marginal import marginal_prices
from openenergyid.cost.models import ContractCostSettings

from .conftest import make_contract, make_index

INDEX = pd.date_range("2024-01-01", periods=96 * 62, freq="15min", tz="Europe/Brussels")
OFFTAKE_KWH = 0.2 * len(INDEX)  # a household taking 0.8 kW on average


def _prices(contract: Contract, offtake_kwh: float = OFFTAKE_KWH):
    return marginal_prices(
        INDEX, ContractCostSettings(contract=contract, output_resolution="P1M"), offtake_kwh
    )


def _without_capacity_tariff() -> Contract:
    contract = make_contract().model_dump(mode="json", exclude_none=True)
    for version in contract["distributor"]:
        version.pop("capacity", None)
    return Contract.model_validate(contract)


def test_energy_prices_include_more_than_the_supplier() -> None:
    prices = _prices(make_contract(supplier_consumption=100.0, supplier_injection=-50.0))

    assert prices.offtake.index.equals(INDEX)
    # 0.10 EUR/kWh from the supplier, plus network costs, levies and VAT
    assert prices.offtake.min() > 0.10
    assert prices.injection.to_numpy() == pytest.approx(0.05)


def test_energy_prices_follow_a_dynamic_index() -> None:
    make_index()
    prices = _prices(make_contract(with_index=True))

    assert prices.offtake.max() - prices.offtake.min() > 0.05


def test_a_flemish_contract_has_a_capacity_price_and_a_minimum_peak() -> None:
    prices = _prices(make_contract())

    assert prices.capacity_price > 0
    assert prices.peak_floor_kw == pytest.approx(2.5)


def test_little_offtake_brings_the_ceiling_down_not_the_price() -> None:
    household, small = _prices(make_contract()), _prices(make_contract(), 800 * 62 / 366)

    assert small.capacity_price == pytest.approx(household.capacity_price)
    assert small.peak_floor_kw == pytest.approx(2.5)
    assert 2.5 < small.peak_ceiling_kw < 4.0


def test_no_capacity_tariff_gives_a_zero_capacity_price() -> None:
    prices = _prices(_without_capacity_tariff())

    assert prices.capacity_price == 0.0
    assert prices.offtake.min() > 0.10


def test_does_not_change_the_contract() -> None:
    contract = make_contract()
    before = contract.model_dump(mode="json")

    _prices(contract)

    assert contract.model_dump(mode="json") == before
