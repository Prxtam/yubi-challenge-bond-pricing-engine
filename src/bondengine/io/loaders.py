"""Strict JSON/CSV loaders. JSON numbers are parsed as Decimal, never as binary floats."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from bondengine.conventions.calendar import BusinessDayConvention
from bondengine.conventions.daycount import DayCountConvention
from bondengine.exceptions import ValidationError
from bondengine.models.termsheet import BondTermSheet, CouponType

_TERM_SHEET_KEYS = {
    "issue_date", "maturity_date", "face_value", "coupon_rate", "day_count", "coupon_type",
    "frequency", "compounding_frequency", "business_day_convention", "eom", "adjusted_accrual",
    "first_coupon_date", "penultimate_coupon_date", "bond_id",
}  # fmt: skip
_INPUT_KEYS = {"settlement_date", "yield", "clean_price"}


@dataclass(frozen=True, slots=True)
class BondInput:
    """A bond plus what to do with it: price it from `yield_rate` or solve from `clean_price`."""

    term_sheet: BondTermSheet
    settlement_date: date
    yield_rate: Decimal | None
    clean_price: Decimal | None


def _date(value: Any, field: str) -> date:
    if not isinstance(value, str):
        raise ValidationError(f"{field} must be an ISO date string, got {value!r}")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValidationError(f"{field}: invalid ISO date {value!r}") from exc


def _decimal(value: Any, field: str) -> Decimal:
    if isinstance(value, bool | float):
        raise ValidationError(f"{field} must be a Decimal-parsable number or string")
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValidationError(f"{field}: not a number: {value!r}") from exc


def _enum(cls: Any, value: Any, field: str) -> Any:
    try:
        return cls(value)
    except ValueError as exc:
        allowed = ", ".join(m.value for m in cls)
        raise ValidationError(f"{field}: {value!r} is not one of: {allowed}") from exc


def term_sheet_from_dict(raw: Mapping[str, Any]) -> BondTermSheet:
    """Build a validated `BondTermSheet` from a JSON-style mapping (unknown keys rejected)."""
    unknown = set(raw) - _TERM_SHEET_KEYS - _INPUT_KEYS
    if unknown:
        raise ValidationError(f"unknown bond fields: {sorted(unknown)}")
    missing = {"issue_date", "maturity_date", "face_value", "coupon_rate", "day_count"} - set(raw)
    if missing:
        raise ValidationError(f"missing bond fields: {sorted(missing)}")
    kwargs: dict[str, Any] = {
        "issue_date": _date(raw["issue_date"], "issue_date"),
        "maturity_date": _date(raw["maturity_date"], "maturity_date"),
        "face_value": _decimal(raw["face_value"], "face_value"),
        "coupon_rate": _decimal(raw["coupon_rate"], "coupon_rate"),
        "day_count": _enum(DayCountConvention, raw["day_count"], "day_count"),
    }
    if "coupon_type" in raw:
        kwargs["coupon_type"] = _enum(CouponType, raw["coupon_type"], "coupon_type")
    if "business_day_convention" in raw:
        kwargs["business_day_convention"] = _enum(
            BusinessDayConvention, raw["business_day_convention"], "business_day_convention"
        )
    for key in ("frequency", "compounding_frequency"):
        if key in raw:
            kwargs[key] = raw[key]
    for key in ("eom", "adjusted_accrual"):
        if key in raw:
            kwargs[key] = raw[key]
    for key in ("first_coupon_date", "penultimate_coupon_date"):
        if raw.get(key) is not None:
            kwargs[key] = _date(raw[key], key)
    if "bond_id" in raw:
        kwargs["bond_id"] = str(raw["bond_id"])
    return BondTermSheet(**kwargs)


def load_bonds_json(path: Path) -> tuple[BondInput, ...]:
    """Load a JSON list of bonds, each with `settlement_date` and a `yield` or `clean_price`."""
    if not path.is_file():
        raise ValidationError(f"bond file not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationError(f"cannot read {path}: {exc}") from exc
    if not isinstance(payload, list) or not payload:
        raise ValidationError(f"{path} must contain a non-empty JSON list of bonds")
    out: list[BondInput] = []
    for i, raw in enumerate(payload):
        if not isinstance(raw, dict):
            raise ValidationError(f"bond #{i} must be a JSON object")
        has_y, has_p = "yield" in raw, "clean_price" in raw
        if has_y == has_p:
            raise ValidationError(f"bond #{i}: give exactly one of 'yield' or 'clean_price'")
        if "settlement_date" not in raw:
            raise ValidationError(f"bond #{i}: missing settlement_date")
        out.append(
            BondInput(
                term_sheet=term_sheet_from_dict(raw),
                settlement_date=_date(raw["settlement_date"], "settlement_date"),
                yield_rate=_decimal(raw["yield"], "yield") if has_y else None,
                clean_price=_decimal(raw["clean_price"], "clean_price") if has_p else None,
            )
        )
    return tuple(out)


def load_demand_csv(path: Path) -> tuple[list[Decimal], list[Decimal]]:
    """Load `price,quantity` rows (header required) as Decimals."""
    if not path.is_file():
        raise ValidationError(f"demand file not found: {path}")
    prices: list[Decimal] = []
    quantities: list[Decimal] = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or {"price", "quantity"} - set(reader.fieldnames):
            raise ValidationError(f"{path} needs a header with 'price' and 'quantity' columns")
        for line_no, row in enumerate(reader, start=2):
            prices.append(_decimal(row["price"], f"line {line_no} price"))
            quantities.append(_decimal(row["quantity"], f"line {line_no} quantity"))
    return prices, quantities
