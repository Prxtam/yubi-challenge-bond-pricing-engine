"""Loader tests: strictness, Decimal parsing, and that the shipped sample data is valid."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from bondengine.conventions.calendar import load_holidays_json
from bondengine.engine.reference import prepare_bond_pricing
from bondengine.exceptions import ValidationError
from bondengine.io.loaders import load_bonds_json, load_demand_csv, term_sheet_from_dict

DATA = Path(__file__).resolve().parents[2] / "data"
BASE = {
    "issue_date": "2024-01-15", "maturity_date": "2029-01-15", "face_value": 100,
    "coupon_rate": 0.05, "day_count": "ACT/ACT ICMA", "frequency": 2,
}  # fmt: skip


def _write(tmp_path: Path, payload: object) -> Path:
    p = tmp_path / "bonds.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    return p


def test_sample_data_files_load_and_every_bond_is_priceable() -> None:
    bonds = load_bonds_json(DATA / "sample_bonds.json")
    assert len(bonds) >= 6
    for b in bonds:
        prepare_bond_pricing(b.term_sheet, b.settlement_date)  # raises if invalid
    assert load_holidays_json(DATA / "holidays_in.json").name == "IN-SAMPLE"
    prices, quantities = load_demand_csv(DATA / "sample_demand.csv")
    assert len(prices) == len(quantities) == 80


def test_json_numbers_become_exact_decimals(tmp_path: Path) -> None:
    p = _write(tmp_path, [{**BASE, "settlement_date": "2025-03-01", "yield": 0.0725}])
    (b,) = load_bonds_json(p)
    assert b.term_sheet.coupon_rate == Decimal("0.05") and b.yield_rate == Decimal("0.0725")
    assert b.settlement_date == date(2025, 3, 1)


@pytest.mark.parametrize(
    "mutation",
    [
        {"day_count": "ACT/999"},
        {"issue_date": "15/01/2024"},
        {"unknown_field": 1},
        {"face_value": "abc"},
        {"yield": 0.05, "clean_price": 99.0},  # both given
    ],
)
def test_loader_rejects_bad_bond_records(tmp_path: Path, mutation: dict[str, object]) -> None:
    rec = {**BASE, "settlement_date": "2025-03-01", "yield": 0.05, **mutation}
    with pytest.raises(ValidationError):
        load_bonds_json(_write(tmp_path, [rec]))


def test_loader_rejects_missing_inputs_and_bad_shapes(tmp_path: Path) -> None:
    for payload in (
        [],
        {"a": 1},
        [{**BASE, "settlement_date": "2025-03-01"}],
        [{**BASE, "yield": 0.05}],
    ):
        with pytest.raises(ValidationError):
            load_bonds_json(_write(tmp_path, payload))
    with pytest.raises(ValidationError):
        load_bonds_json(tmp_path / "missing.json")
    with pytest.raises(ValidationError):
        term_sheet_from_dict({"issue_date": "2024-01-15"})


def test_demand_csv_validation(tmp_path: Path) -> None:
    bad = tmp_path / "d.csv"
    bad.write_text("p,q\n1,2\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_demand_csv(bad)
    bad.write_text("price,quantity\n1.5,abc\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_demand_csv(bad)
