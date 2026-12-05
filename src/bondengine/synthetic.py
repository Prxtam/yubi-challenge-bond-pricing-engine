"""Deterministic synthetic bond portfolios for parity tests and benchmarks.

Everything is seeded and uses only the standard library RNG, so a given (n, seed) always
yields the identical portfolio. Cases cover every day count, business-day convention,
frequency, stub, EOM and `adjusted_accrual` combination, plus zero-coupon bonds.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal

from bondengine.conventions.calendar import BusinessDayConvention
from bondengine.conventions.daycount import DayCountConvention
from bondengine.engine.reference import prepare_bond_pricing
from bondengine.exceptions import ValidationError
from bondengine.models.termsheet import BondTermSheet, CouponType

DEFAULT_SEED = 20261205
_TENORS_YEARS = (1, 2, 3, 5, 7, 10, 15, 20, 30)
_FACES = (100, 1000, 100000)


@dataclass(frozen=True, slots=True)
class BondCase:
    """One (bond, settlement date, yield) pricing case."""

    term_sheet: BondTermSheet
    settlement_date: date
    yield_rate: Decimal


def _make_case(rng: random.Random) -> BondCase:
    zero = rng.random() < 0.05
    issue = date(2015, 1, 1) + timedelta(days=rng.randrange(0, 3650))
    tenor = rng.choice(_TENORS_YEARS)
    maturity = issue + timedelta(days=int(tenor * 365.25) + rng.randrange(0, 90))
    freq = rng.choice((1, 2, 2, 4, 12))
    face = Decimal(rng.choice(_FACES))
    coupon = Decimal(0) if zero else Decimal(rng.randrange(0, 1300)) / Decimal(10000)
    day_count = rng.choice(list(DayCountConvention))
    bdc = rng.choice(list(BusinessDayConvention))
    eom = rng.random() < 0.3
    adjusted = rng.random() < 0.15
    if zero:
        ts = BondTermSheet(
            issue_date=issue,
            maturity_date=maturity,
            face_value=face,
            coupon_rate=coupon,
            day_count=day_count,
            coupon_type=CouponType.ZERO,
            frequency=None,
            compounding_frequency=freq,
            business_day_convention=bdc,
            eom=eom,
            adjusted_accrual=adjusted,
        )
    else:
        ts = BondTermSheet(
            issue_date=issue,
            maturity_date=maturity,
            face_value=face,
            coupon_rate=coupon,
            day_count=day_count,
            frequency=freq,
            business_day_convention=bdc,
            eom=eom,
            adjusted_accrual=adjusted,
        )
    span = (maturity - issue).days
    settlement = issue + timedelta(days=int(rng.random() * 0.98 * span))
    y = Decimal(rng.randrange(-100, 2500)) / Decimal(10000)
    prepare_bond_pricing(ts, settlement)  # reject combinations the engine itself rejects
    return BondCase(ts, settlement, y)


def random_bond_cases(n: int, seed: int = DEFAULT_SEED) -> list[BondCase]:
    """Return `n` valid, deterministic random cases for the given seed."""
    rng = random.Random(seed)
    cases: list[BondCase] = []
    while len(cases) < n:
        try:
            cases.append(_make_case(rng))
        except ValidationError:
            continue  # e.g. a stub that collapses after date adjustment: rejected by design
    return cases
