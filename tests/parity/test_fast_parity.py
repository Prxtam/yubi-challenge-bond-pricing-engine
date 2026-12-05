"""I10: the vectorized float64 engine matches the exact Decimal reference engine (M4).

The reference side is the Decimal engine (50 digits); the fast side is NumPy float64.
Tolerance (SPEC section 4): absolute price difference <= 1e-8 per 100 face.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from bondengine.conventions.daycount import DayCountConvention
from bondengine.engine.fast import (
    PreparedBatch,
    prepare_batch,
    price_batch,
    risk_batch,
    yield_batch,
)
from bondengine.engine.reference import (
    PreparedBondPricing,
    prepare_bond_pricing,
    price_from_yield,
    price_prepared_and_derivative,
)
from bondengine.engine.risk import risk_from_prepared
from bondengine.engine.solver import yield_from_price
from bondengine.exceptions import NumericalError, ValidationError
from bondengine.models.termsheet import BondTermSheet, CouponType
from bondengine.synthetic import BondCase, random_bond_cases

D = Decimal
N_PARITY = 2500


@pytest.fixture(scope="module")
def cases() -> list[BondCase]:
    return random_bond_cases(N_PARITY)


@pytest.fixture(scope="module")
def prepared(cases: list[BondCase]) -> list[PreparedBondPricing]:
    return [prepare_bond_pricing(c.term_sheet, c.settlement_date) for c in cases]


@pytest.fixture(scope="module")
def batch(cases: list[BondCase]) -> PreparedBatch:
    return prepare_batch([c.term_sheet for c in cases], [c.settlement_date for c in cases])


@pytest.fixture(scope="module")
def yields(cases: list[BondCase]) -> np.ndarray:
    return np.array([float(c.yield_rate) for c in cases])


@pytest.fixture(scope="module")
def ref_dirty(prepared: list[PreparedBondPricing], cases: list[BondCase]) -> list[Decimal]:
    return [
        price_prepared_and_derivative(p, c.yield_rate)[0]
        for p, c in zip(prepared, cases, strict=True)
    ]


def test_portfolio_is_diverse(cases: list[BondCase]) -> None:
    """The parity sample must exercise every convention, not a lucky corner."""
    assert {c.term_sheet.day_count for c in cases} == set(DayCountConvention)
    assert {c.term_sheet.frequency for c in cases if c.term_sheet.frequency} == {1, 2, 4, 12}
    assert any(c.term_sheet.coupon_type == CouponType.ZERO for c in cases)
    assert any(c.term_sheet.adjusted_accrual for c in cases)


def test_i10_price_parity_dirty_and_clean(
    batch: PreparedBatch,
    yields: np.ndarray,
    ref_dirty: list[Decimal],
    prepared: list[PreparedBondPricing],
) -> None:
    res = price_batch(batch, yields)
    ref_d = np.array([float(x) for x in ref_dirty])
    ref_c = np.array(
        [float(d - p.accrued_interest) for d, p in zip(ref_dirty, prepared, strict=True)]
    )
    per100 = 100.0 / batch.face
    worst_dirty = float(np.max(np.abs(res.dirty - ref_d) * per100))
    worst_clean = float(np.max(np.abs(res.clean - ref_c) * per100))
    assert worst_dirty <= 1e-8, worst_dirty
    assert worst_clean <= 1e-8, worst_clean


def test_i10_risk_parity(
    batch: PreparedBatch,
    yields: np.ndarray,
    prepared: list[PreparedBondPricing],
    cases: list[BondCase],
) -> None:
    res = risk_batch(batch, yields)
    refs = [risk_from_prepared(p, c.yield_rate) for p, c in zip(prepared, cases, strict=True)]
    for name in ("macaulay_duration", "modified_duration", "convexity", "dv01"):
        ref = np.array([float(getattr(r, name)) for r in refs])
        got = getattr(res, name)
        assert np.allclose(got, ref, rtol=1e-9, atol=1e-12), name


def test_i10_yield_solver_roundtrip_and_parity_with_reference_solver(
    batch: PreparedBatch, yields: np.ndarray, cases: list[BondCase]
) -> None:
    priced = price_batch(batch, yields)
    solved = yield_batch(batch, priced.clean, price_type="clean")
    assert bool(solved.converged.all())
    assert np.max(np.abs(solved.yield_rate - yields)) < 1e-9
    back = price_batch(batch, solved.yield_rate)
    assert float(np.max(np.abs(back.clean - priced.clean) * 100.0 / batch.face)) <= 1e-8
    # independent check against the exact Decimal solver on a slice
    for i in range(0, 200):
        c = cases[i]
        ref = yield_from_price(
            c.term_sheet, c.settlement_date, D(repr(float(priced.clean[i]))), price_type="clean"
        )
        assert abs(float(ref.yield_to_maturity) - solved.yield_rate[i]) < 1e-9


def test_end_to_end_matches_public_reference_api(cases: list[BondCase]) -> None:
    sub = cases[:300]
    b = prepare_batch([c.term_sheet for c in sub], [c.settlement_date for c in sub])
    got = price_batch(b, np.array([float(c.yield_rate) for c in sub]))
    for i, c in enumerate(sub):
        ref = price_from_yield(c.term_sheet, c.settlement_date, c.yield_rate)
        assert (
            abs(got.dirty[i] - float(ref.dirty_price)) * 100.0 / float(c.term_sheet.face_value)
            <= 1e-8
        )
        assert abs(got.accrued[i] - float(ref.accrued_interest)) <= 1e-8 * float(
            c.term_sheet.face_value
        )


def test_price_strictly_decreasing_in_yield(batch: PreparedBatch) -> None:
    grid = [-0.02, 0.0, 0.03, 0.06, 0.12, 0.5, 1.25]
    prev = None
    for y in grid:
        cur = price_batch(batch, np.full(batch.size, y)).dirty
        if prev is not None:
            assert bool(np.all(cur < prev))
        prev = cur


def test_chunking_does_not_change_results_and_is_deterministic(
    batch: PreparedBatch, yields: np.ndarray
) -> None:
    whole = price_batch(batch, yields)
    for chunk in (1, 7, 64, 10_000):
        part = price_batch(batch, yields, chunk_size=chunk)
        assert np.array_equal(whole.dirty, part.dirty)
        assert np.array_equal(whole.clean, part.clean)
    again = price_batch(batch, yields)
    assert np.array_equal(whole.dirty, again.dirty)
    r1 = risk_batch(batch, yields, chunk_size=13)
    r2 = risk_batch(batch, yields)
    assert np.array_equal(r1.macaulay_duration, r2.macaulay_duration)


def test_mixed_flow_counts_and_single_flow_bonds_in_one_batch() -> None:
    long_bond = BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2054, 1, 15),
        face_value=D("100"),
        coupon_rate=D("0.05"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=12,
    )
    last_period = BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2025, 1, 15),
        face_value=D("100"),
        coupon_rate=D("0.05"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
    )
    zero = BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2030, 1, 15),
        face_value=D("100"),
        coupon_rate=D("0"),
        day_count=DayCountConvention.ACT_365F,
        coupon_type=CouponType.ZERO,
        frequency=None,
        compounding_frequency=1,
    )
    s = [date(2024, 3, 3), date(2024, 12, 20), date(2024, 2, 1)]
    b = prepare_batch([long_bond, last_period, zero], s)
    assert b.cash_flows.shape[1] >= 300 and b.n_flows.tolist()[1] <= 2 and b.n_flows[2] == 1
    ys = [D("-0.01"), D("0.3"), D("1.25")]
    got = price_batch(b, np.array([float(y) for y in ys]))
    for i, (ts, y) in enumerate(zip([long_bond, last_period, zero], ys, strict=True)):
        ref = price_from_yield(ts, s[i], y)
        assert abs(got.dirty[i] - float(ref.dirty_price)) <= 1e-8


def test_invalid_inputs_raise_typed_errors(batch: PreparedBatch) -> None:
    n = batch.size
    with pytest.raises(ValidationError):
        price_batch(batch, np.zeros(n - 1))  # wrong length
    with pytest.raises(ValidationError):
        price_batch(batch, np.full(n, np.nan))
    with pytest.raises(ValidationError):
        price_batch(batch, np.full(n, -12.0))  # 1 + y/f <= 0 for every bond
    with pytest.raises(ValidationError):
        yield_batch(batch, np.zeros(n))  # non-positive price
    with pytest.raises(ValidationError):
        price_batch(batch, np.zeros(n), chunk_size=0)
    with pytest.raises(ValidationError):
        prepare_batch([], [date(2024, 1, 1)])  # length mismatch


def test_empty_batch_returns_empty_arrays() -> None:
    b = prepare_batch([], [])
    assert b.size == 0
    assert price_batch(b, np.zeros(0)).dirty.shape == (0,)


def test_solver_flags_unreachable_prices_instead_of_guessing(batch: PreparedBatch) -> None:
    targets = np.full(batch.size, 1e300)
    res = yield_batch(batch, targets, price_type="dirty")
    assert not bool(res.converged.any())
    assert bool(np.isnan(res.yield_rate).all())
    with pytest.raises(NumericalError):
        yield_batch(batch, targets, price_type="dirty", strict=True)


def test_prepared_batch_is_immutable(batch: PreparedBatch) -> None:
    with pytest.raises(ValueError):
        batch.cash_flows[0, 0] = 1.0
    with pytest.raises(AttributeError):
        batch.w = batch.w  # type: ignore[misc]
