"""Immutable validated bond term-sheet model (D-003, D-005, D-010)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum

from bondengine.conventions.calendar import BusinessDayConvention
from bondengine.conventions.daycount import DayCountConvention
from bondengine.exceptions import ValidationError

VALID_FREQUENCIES = (1, 2, 4, 12)


class CouponType(StrEnum):
    """Supported bond coupon structures (SPEC Section 2)."""

    FIXED = "FIXED"
    ZERO = "ZERO"

    @classmethod
    def parse(cls, value: str | CouponType) -> CouponType:
        """Parse coupon type string case-insensitively."""
        if isinstance(value, cls):
            return value
        try:
            return cls(value.strip().upper())
        except ValueError as exc:
            raise ValidationError(f"Unsupported coupon type: {value!r}") from exc


class StubType(StrEnum):
    """Derived stub classification for a generated bond schedule (D-003)."""

    NONE = "NONE"
    SHORT_FIRST = "SHORT_FIRST"
    LONG_FIRST = "LONG_FIRST"
    SHORT_LAST = "SHORT_LAST"
    LONG_LAST = "LONG_LAST"
    SHORT_FIRST_SHORT_LAST = "SHORT_FIRST_SHORT_LAST"
    SHORT_FIRST_LONG_LAST = "SHORT_FIRST_LONG_LAST"
    LONG_FIRST_SHORT_LAST = "LONG_FIRST_SHORT_LAST"
    LONG_FIRST_LONG_LAST = "LONG_FIRST_LONG_LAST"

    @classmethod
    def from_kinds(cls, first_kind: str, last_kind: str) -> StubType:
        """Derive StubType from ('none'|'short'|'long') first and last stub kinds."""
        mapping = {
            ("none", "none"): cls.NONE,
            ("short", "none"): cls.SHORT_FIRST,
            ("long", "none"): cls.LONG_FIRST,
            ("none", "short"): cls.SHORT_LAST,
            ("none", "long"): cls.LONG_LAST,
            ("short", "short"): cls.SHORT_FIRST_SHORT_LAST,
            ("short", "long"): cls.SHORT_FIRST_LONG_LAST,
            ("long", "short"): cls.LONG_FIRST_SHORT_LAST,
            ("long", "long"): cls.LONG_FIRST_LONG_LAST,
        }
        try:
            return mapping[(first_kind, last_kind)]
        except KeyError as exc:
            raise ValidationError(
                f"Invalid derived stub kinds: first={first_kind!r}, last={last_kind!r}"
            ) from exc


def _require_date(value: object, name: str) -> date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValidationError(f"{name} must be a datetime.date, got {value!r}")
    return value


def _require_decimal(value: object, name: str) -> Decimal:
    """Enforce Decimal-only numeric inputs on the reference term sheet (D-009)."""
    if isinstance(value, bool) or not isinstance(value, Decimal):
        raise ValidationError(
            f"{name} must be a Decimal (floats are forbidden in reference models), got {value!r}"
        )
    if not value.is_finite():
        raise ValidationError(f"{name} must be finite, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class BondTermSheet:
    """Immutable, hashable bond term sheet validated at construction."""

    issue_date: date
    maturity_date: date
    face_value: Decimal
    coupon_rate: Decimal
    day_count: DayCountConvention
    coupon_type: CouponType = CouponType.FIXED
    frequency: int | None = 2
    compounding_frequency: int | None = None
    business_day_convention: BusinessDayConvention = BusinessDayConvention.UNADJUSTED
    eom: bool = False
    adjusted_accrual: bool = False
    first_coupon_date: date | None = None
    penultimate_coupon_date: date | None = None
    bond_id: str = ""

    def __post_init__(self) -> None:
        issue = _require_date(self.issue_date, "issue_date")
        maturity = _require_date(self.maturity_date, "maturity_date")
        if maturity <= issue:
            raise ValidationError(
                f"maturity_date ({maturity.isoformat()}) must be after "
                f"issue_date ({issue.isoformat()})"
            )

        face = _require_decimal(self.face_value, "face_value")
        if face <= Decimal(0):
            raise ValidationError(f"face_value must be positive, got {face}")

        coupon = _require_decimal(self.coupon_rate, "coupon_rate")
        if coupon < Decimal(0):
            raise ValidationError(f"coupon_rate cannot be negative, got {coupon}")

        if not isinstance(self.day_count, DayCountConvention):
            raise ValidationError(f"day_count must be DayCountConvention, got {self.day_count!r}")
        if not isinstance(self.coupon_type, CouponType):
            raise ValidationError(f"coupon_type must be CouponType, got {self.coupon_type!r}")
        if not isinstance(self.business_day_convention, BusinessDayConvention):
            raise ValidationError(
                "business_day_convention must be BusinessDayConvention, "
                f"got {self.business_day_convention!r}"
            )
        if not isinstance(self.eom, bool):
            raise ValidationError(f"eom must be bool, got {self.eom!r}")
        if not isinstance(self.adjusted_accrual, bool):
            raise ValidationError(
                f"adjusted_accrual must be bool, got {self.adjusted_accrual!r}"
            )

        if self.coupon_type == CouponType.ZERO:
            if coupon != Decimal(0):
                raise ValidationError(f"Zero-coupon bond must have coupon_rate == 0, got {coupon}")
            if self.frequency not in (None, 0):
                raise ValidationError(
                    f"Zero-coupon bond frequency must be None or 0, got {self.frequency!r}"
                )
            if self.compounding_frequency is None:
                raise ValidationError(
                    "compounding_frequency is required for zero-coupon bonds (D-005)"
                )
            if self.compounding_frequency not in VALID_FREQUENCIES:
                raise ValidationError(
                    f"compounding_frequency must be in {VALID_FREQUENCIES}, "
                    f"got {self.compounding_frequency!r}"
                )
            if self.first_coupon_date is not None or self.penultimate_coupon_date is not None:
                raise ValidationError(
                    "Zero-coupon bonds cannot specify first_coupon_date or penultimate_coupon_date"
                )
        else:
            if self.frequency not in VALID_FREQUENCIES:
                raise ValidationError(
                    f"Fixed-rate bond frequency must be in {VALID_FREQUENCIES}, "
                    f"got {self.frequency!r}"
                )
            if (
                self.compounding_frequency is not None
                and self.compounding_frequency != self.frequency
            ):
                raise ValidationError(
                    f"compounding_frequency ({self.compounding_frequency}) must match "
                    f"coupon frequency ({self.frequency}) for fixed-rate bonds"
                )

        if self.first_coupon_date is not None:
            fc = _require_date(self.first_coupon_date, "first_coupon_date")
            if fc <= issue or fc > maturity:
                raise ValidationError(
                    f"first_coupon_date ({fc.isoformat()}) must satisfy "
                    f"issue_date < first_coupon_date <= maturity_date"
                )

        if self.penultimate_coupon_date is not None:
            pc = _require_date(self.penultimate_coupon_date, "penultimate_coupon_date")
            if pc <= issue or pc >= maturity:
                raise ValidationError(
                    f"penultimate_coupon_date ({pc.isoformat()}) must satisfy "
                    f"issue_date < penultimate_coupon_date < maturity_date"
                )

        if (
            self.first_coupon_date is not None
            and self.penultimate_coupon_date is not None
            and self.first_coupon_date > self.penultimate_coupon_date
        ):
            raise ValidationError(
                "first_coupon_date cannot be after penultimate_coupon_date"
            )

    @property
    def effective_compounding_frequency(self) -> int:
        """Return the compounding frequency used for yield pricing."""
        if self.coupon_type == CouponType.ZERO:
            assert self.compounding_frequency is not None
            return self.compounding_frequency
        assert self.frequency is not None
        return self.frequency
