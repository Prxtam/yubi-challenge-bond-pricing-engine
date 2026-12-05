"""I9 risk-measure invariants: Macaulay/modified duration, convexity, DV01 (M3a).

Independent oracles: zero-coupon Macaulay == T, par-bond closed form, central-difference
bump DV01 and second-difference convexity computed from the reference pricer.
"""

from __future__ import annotations

from datetime import date
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondengine.conventions.daycount import DayCountConvention, year_fraction
from bondengine.conventions.schedule import generate_schedule
from bondengine.engine.reference import price_from_yield
from bondengine.engine.risk import risk_from_yield
from bondengine.models.termsheet import BondTermSheet, CouponType

D = Decimal
ICMA = DayCountConvention.ACT_ACT_ICMA


def _bond(
    coupon: str = "0.06",
    freq: int = 2,
    day_count: DayCountConvention = ICMA,
    maturity: date = date(2029, 1, 15),
) -> BondTermSheet:
    return BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=maturity,
        face_value=D("100"),
        coupon_rate=D(coupon),
        day_count=day_count,
        frequency=freq,
    )


def _zero(day_count: DayCountConvention, freq: int) -> BondTermSheet:
    return BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
        face_value=D("1000"),
        coupon_rate=D("0"),
        day_count=day_count,
        coupon_type=CouponType.ZERO,
        frequency=None,
        compounding_frequency=freq,
    )


YIELDS = [D("-0.02"), D("0"), D("0.045"), D("0.08"), D("1.25")]
SETTLES = [date(2024, 1, 15), date(2024, 3, 10), date(2026, 7, 15), date(2028, 11, 30)]


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
@pytest.mark.parametrize("y", YIELDS)
@pytest.mark.parametrize("settle", SETTLES)
def test_i9_modified_equals_macaulay_over_one_plus_y_f(freq: int, y: Decimal, settle: date) -> None:
    r = risk_from_yield(_bond(freq=freq), settle, y)
    assert abs(r.modified_duration - r.macaulay_duration / (D(1) + y / D(freq))) <= D("1e-40")


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
@pytest.mark.parametrize("y", YIELDS)
@pytest.mark.parametrize("settle", SETTLES)
def test_i9_analytic_dv01_matches_central_difference_bump(
    freq: int, y: Decimal, settle: date
) -> None:
    """Independent check: bump the REFERENCE PRICER, not the analytic formulas."""
    ts = _bond(freq=freq)
    h = D("1e-6")
    up = price_from_yield(ts, settle, y + h).dirty_price
    dn = price_from_yield(ts, settle, y - h).dirty_price
    bump_dv01 = -(up - dn) / (D(2) * h) * D("0.0001")
    r = risk_from_yield(ts, settle, y)
    assert abs(r.dv01 - bump_dv01) <= D("1e-6") * abs(bump_dv01)
    assert r.dv01 > 0


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
@pytest.mark.parametrize("y", [D("0"), D("0.045"), D("0.08"), D("1.25")])
@pytest.mark.parametrize("settle", SETTLES)
def test_i9_convexity_matches_second_difference_and_is_positive(
    freq: int, y: Decimal, settle: date
) -> None:
    ts = _bond(freq=freq)
    h = D("1e-4")
    p0 = price_from_yield(ts, settle, y).dirty_price
    up = price_from_yield(ts, settle, y + h).dirty_price
    dn = price_from_yield(ts, settle, y - h).dirty_price
    second = (up - D(2) * p0 + dn) / (h * h) / p0
    r = risk_from_yield(ts, settle, y)
    assert r.convexity > 0
    assert abs(r.convexity - second) <= D("1e-5") * second


@pytest.mark.parametrize(
    "day_count",
    [ICMA, DayCountConvention.ACT_365F, DayCountConvention.THIRTY_360_US],
)
@pytest.mark.parametrize("freq", [1, 2, 4, 12])
@pytest.mark.parametrize("y", [D("-0.01"), D("0"), D("0.05"), D("0.9")])
def test_oracle_zero_coupon_macaulay_equals_time_to_maturity(
    day_count: DayCountConvention, freq: int, y: Decimal
) -> None:
    ts = _zero(day_count, freq)
    settle = date(2024, 2, 29)
    if day_count == ICMA:
        # ICMA year fraction for a zero is checked via the pricer's own exponent: T = w / f
        r0 = risk_from_yield(ts, settle, y)
        p = price_from_yield(ts, settle, y)
        t_years = p.fractional_period / D(freq)
        assert abs(r0.macaulay_duration - t_years) <= D("1e-40")
        return
    t_mat = year_fraction(settle, ts.maturity_date, day_count)
    r = risk_from_yield(ts, settle, y)
    assert abs(r.macaulay_duration - t_mat) <= D("1e-40")
    assert abs(r.modified_duration - t_mat / (D(1) + y / D(freq))) <= D("1e-40")


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
@pytest.mark.parametrize("y", [D("0.03"), D("0.06"), D("0.11")])
def test_oracle_par_bond_macaulay_closed_form(freq: int, y: Decimal) -> None:
    """Par bond on a coupon date: D = (1+r)/(f*r) * (1 - (1+r)^-n), r = y/f, years."""
    ts = _bond(coupon=str(y), freq=freq)
    sched = generate_schedule(ts)
    settle = sched.periods[0].accrual_end  # first coupon date
    n = len(sched.periods) - 1
    r_p = y / D(freq)
    expected = (D(1) + r_p) / (D(freq) * r_p) * (D(1) - (D(1) + r_p) ** (-n))
    res = risk_from_yield(ts, settle, y)
    assert abs(res.macaulay_duration - expected) <= D("1e-35")


@given(
    c1=st.integers(min_value=5, max_value=60),
    gap=st.integers(min_value=5, max_value=60),
    y_bp=st.integers(min_value=50, max_value=1500),
    freq=st.sampled_from([1, 2, 4, 12]),
)
def test_property_higher_coupon_lowers_duration_on_coupon_date(
    c1: int, gap: int, y_bp: int, freq: int
) -> None:
    low = _bond(coupon=str(D(c1) / D(1000)), freq=freq)
    high = _bond(coupon=str(D(c1 + gap) / D(1000)), freq=freq)
    settle = generate_schedule(low).periods[1].accrual_end
    y = D(y_bp) / D(10000)
    assert (
        risk_from_yield(high, settle, y).macaulay_duration
        < risk_from_yield(low, settle, y).macaulay_duration
    )


def test_duration_within_zero_and_remaining_life_and_known_value() -> None:
    """Sanity bounds: 0 < D_mac <= remaining life; 5y 6% semi at 6% (par) = 4.3931 years."""
    ts = _bond()
    settle = date(2024, 1, 15)
    r = risk_from_yield(ts, settle, D("0.06"))
    assert D(0) < r.macaulay_duration <= D(5)
    # hand calculation: (1.03 / 0.06) * (1 - 1.03**-10) = 4.39305...
    assert D("4.3930") < r.macaulay_duration < D("4.3931")
    assert r.dirty_price == D("100") or abs(r.dirty_price - D("100")) < D("1e-35")


def test_risk_is_independent_of_caller_decimal_context() -> None:
    ts = _bond()
    settle = date(2025, 5, 3)
    y = D("0.0475")
    ref = risk_from_yield(ts, settle, y)
    with localcontext(Context(prec=5, rounding=ROUND_HALF_EVEN)):
        small = risk_from_yield(ts, settle, y)
    assert ref == small


def test_rounding_only_at_output_boundary() -> None:
    r = risk_from_yield(_bond(), date(2025, 5, 3), D("0.0475"))
    assert len(r.macaulay_duration.as_tuple().digits) > 12  # full precision retained
    rr = r.rounded(6)
    assert rr.macaulay_duration == r.macaulay_duration.quantize(D("0.000001"))


def test_rejects_float_yield() -> None:
    from bondengine.exceptions import ValidationError

    with pytest.raises(ValidationError):
        risk_from_yield(_bond(), date(2025, 5, 3), 0.05)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        risk_from_yield(_bond(), date(2025, 5, 3), D("-2"))  # 1 + y/f <= 0 for f = 2
