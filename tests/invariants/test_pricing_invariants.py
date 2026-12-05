"""Invariant I2-I6, I11, I12, differential oracle, and Section 8 tests for M2 reference pricer."""

from __future__ import annotations

from datetime import date
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext

import pytest

from bondengine.conventions.calendar import HolidayCalendar
from bondengine.conventions.daycount import DayCountConvention, year_fraction
from bondengine.conventions.schedule import generate_schedule
from bondengine.engine.reference import accrued_interest, price_from_yield
from bondengine.engine.solver import yield_from_price
from bondengine.exceptions import NumericalError, ValidationError
from bondengine.models.termsheet import BondTermSheet, CouponType


def _closed_form_coupon_date_price(
    face: Decimal, coupon_rate: Decimal, freq: int, n_periods: int, y: Decimal
) -> Decimal:
    """Independent closed-form oracle on a coupon date: P = C*(1 - v^n)/(y/f) + F*v^n."""
    c_amt = face * coupon_rate / Decimal(freq)
    if y == Decimal(0):
        return c_amt * Decimal(n_periods) + face
    r = y / Decimal(freq)
    v = Decimal(1) / (Decimal(1) + r)
    vn = v**n_periods
    return c_amt * (Decimal(1) - vn) / r + face * vn


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
@pytest.mark.parametrize(
    "y", [Decimal("-0.02"), Decimal("0"), Decimal("0.045"), Decimal("0.08"), Decimal("1.25")]
)
def test_oracle_closed_form_on_coupon_date(freq: int, y: Decimal) -> None:
    """Differential oracle: cash-flow summation matches geometric series on coupon dates."""
    ts = BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2028, 1, 15),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=freq,
    )
    sched = generate_schedule(ts)
    # Settle on the 2nd coupon date
    settle = sched.periods[1].accrual_end
    n_rem = len(sched.periods) - 2
    oracle = _closed_form_coupon_date_price(ts.face_value, ts.coupon_rate, freq, n_rem, y)
    res = price_from_yield(ts, settle, y)
    assert res.accrued_interest == Decimal(0)
    assert abs(res.dirty_price - oracle) <= Decimal("1e-40")


@pytest.mark.parametrize(
    "settle",
    [date(2024, 3, 10), date(2024, 7, 14), date(2026, 2, 28), date(2027, 10, 1)],
)
@pytest.mark.parametrize("y", [Decimal("-0.015"), Decimal("0"), Decimal("0.055"), Decimal("1.10")])
def test_oracle_between_coupons_compounded_relation(settle: date, y: Decimal) -> None:
    """Differential oracle: between coupons, P_dirty = P_prev_coupon_ex * (1 + y/f)^(1 - w)."""
    ts = BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2028, 1, 15),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
    )
    sched = generate_schedule(ts)
    rem = [p for p in sched.periods if p.accrual_end > settle]
    prev_coupon = rem[0].accrual_start
    p_at_prev = price_from_yield(ts, prev_coupon, y).dirty_price
    res = price_from_yield(ts, settle, y)
    factor = (Decimal(1) + y / Decimal(2)) ** (Decimal(1) - res.fractional_period)
    oracle = p_at_prev * factor
    assert abs(res.dirty_price - oracle) <= Decimal("1e-40")


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
@pytest.mark.parametrize("day_count", list(DayCountConvention))
def test_i2_round_trip_regular_bonds(freq: int, day_count: DayCountConvention) -> None:
    """I2: price(yield(p)) == p within 1e-10 across frequencies and day counts."""
    ts = BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.0525"),
        day_count=day_count,
        frequency=freq,
    )
    settle = date(2025, 4, 10)
    for target_clean in (Decimal("50"), Decimal("99.123456"), Decimal("100"), Decimal("135.75")):
        yr = yield_from_price(ts, settle, target_clean, price_type="clean")
        pr = price_from_yield(ts, settle, yr.yield_to_maturity)
        assert abs(pr.clean_price - target_clean) <= Decimal("1e-10")


@pytest.mark.parametrize("target_dirty", [Decimal("0.01"), Decimal("500")])
def test_i2_extreme_prices(target_dirty: Decimal) -> None:
    """I2 & Section 8: solver handles extreme dirty prices (0.01 and 500)."""
    ts = BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
    )
    settle = date(2024, 9, 1)
    yr = yield_from_price(ts, settle, target_dirty, price_type="dirty")
    pr = price_from_yield(ts, settle, yr.yield_to_maturity)
    assert abs(pr.dirty_price - target_dirty) <= Decimal("1e-10")


def test_i3_monotonicity_and_uniqueness() -> None:
    """I3: dirty price is strictly decreasing in yield; solver finds unique root."""
    ts = BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2030, 1, 15),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        day_count=DayCountConvention.THIRTY_360_US,
        frequency=2,
    )
    settle = date(2025, 3, 20)
    yields = [Decimal("-1.5"), Decimal("-0.05"), Decimal("0"), Decimal("0.06"), Decimal("1.5")]
    prices = [price_from_yield(ts, settle, y).dirty_price for y in yields]
    for i in range(len(prices) - 1):
        assert prices[i] > prices[i + 1]

    for y, p in zip(yields, prices, strict=True):
        solved = yield_from_price(ts, settle, p, price_type="dirty")
        assert abs(solved.yield_to_maturity - y) <= Decimal("1e-20")


@pytest.mark.parametrize(
    "day_count",
    [
        DayCountConvention.ACT_ACT_ICMA,
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360_EUROBOND,
    ],
)
@pytest.mark.parametrize("coupon", [Decimal("0"), Decimal("0.055"), Decimal("0.12")])
def test_i4_par_on_coupon_date_non_stub(
    day_count: DayCountConvention, coupon: Decimal
) -> None:
    """I4 (D-004): for non-stub bonds, coupon == yield on a coupon date -> clean == 100."""
    ts = BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2028, 1, 15),
        face_value=Decimal("100"),
        coupon_rate=coupon,
        day_count=day_count,
        frequency=2,
    )
    sched = generate_schedule(ts)
    for settle in (date(2024, 1, 15), sched.periods[1].accrual_end, sched.periods[-2].accrual_end):
        res = price_from_yield(ts, settle, coupon)
        assert res.accrued_interest == Decimal(0)
        assert abs(res.clean_price - Decimal("100")) <= Decimal("1e-40")


class TestStubBondPricingConsistency:
    """D-004: Separate consistency tests for stubbed bonds (I4 scoped to non-stub)."""

    def test_short_first_stub_hand_pv_and_round_trip(self) -> None:
        """Short first stub coupon follows day count and dirty price equals hand PV."""
        ts = BondTermSheet(
            issue_date=date(2024, 3, 1),
            maturity_date=date(2025, 7, 15),
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.06"),
            day_count=DayCountConvention.ACT_ACT_ICMA,
            frequency=2,
        )
        settle = date(2024, 4, 15)
        y = Decimal("0.05")
        # Period 1 [2024-03-01, 2024-07-15] inside ref [2024-01-15, 2024-07-15] (182 days)
        # Coupon 1 = 100 * 0.06 * (136 / (2 * 182)); w = 91 / 182 = 0.5
        c1 = Decimal("100") * Decimal("0.06") * Decimal(136) / (Decimal(2) * Decimal(182))
        c2 = Decimal("3")
        c3 = Decimal("103")
        g = Decimal(1) + y / Decimal(2)
        w = Decimal(91) / Decimal(182)
        hand_dirty = c1 / (g**w) + c2 / (g ** (w + Decimal(1))) + c3 / (g ** (w + Decimal(2)))
        res = price_from_yield(ts, settle, y)
        assert abs(res.dirty_price - hand_dirty) <= Decimal("1e-45")

        solved = yield_from_price(ts, settle, res.clean_price, price_type="clean")
        assert abs(solved.yield_to_maturity - y) <= Decimal("1e-25")

    def test_long_first_stub_w_exceeds_one_and_matches_hand_pv(self) -> None:
        """D-004: Under ACT/ACT ICMA, w > 1 in a long first stub and matches hand PV."""
        ts = BondTermSheet(
            issue_date=date(2023, 2, 1),
            first_coupon_date=date(2024, 1, 1),
            maturity_date=date(2025, 1, 1),
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.06"),
            day_count=DayCountConvention.ACT_ACT_ICMA,
            frequency=2,
        )
        settle = date(2023, 4, 1)  # before quasi boundary 2023-07-01
        y = Decimal("0.06")
        res = price_from_yield(ts, settle, y)
        assert res.fractional_period > Decimal(1)

        # Hand-computed w: [2023-04-01, 2023-07-01] (91d) in [2023-01-01, 2023-07-01] (181d) + 1
        expected_w = Decimal(1) + Decimal(91) / Decimal(181)
        assert res.fractional_period == expected_w
        c1 = Decimal("100") * Decimal("0.06") * (
            Decimal(150) / (Decimal(2) * Decimal(181)) + Decimal(1) / Decimal(2)
        )
        g = Decimal(1) + y / Decimal(2)
        hand_dirty = (
            c1 / (g**expected_w)
            + Decimal("3") / (g ** (expected_w + Decimal(1)))
            + Decimal("103") / (g ** (expected_w + Decimal(2)))
        )
        assert abs(res.dirty_price - hand_dirty) <= Decimal("1e-45")


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
@pytest.mark.parametrize("day_count", [DayCountConvention.ACT_365F, DayCountConvention.ACT_360])
def test_i5_zero_coupon_closed_form(freq: int, day_count: DayCountConvention) -> None:
    """I5: zero-coupon matches F / (1 + y/f)^(f*T) and closed-form yield solve."""
    ts = BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0"),
        day_count=day_count,
        coupon_type=CouponType.ZERO,
        frequency=None,
        compounding_frequency=freq,
    )
    settle = date(2024, 2, 29)
    y = Decimal("0.055")
    t_mat = year_fraction(settle, ts.maturity_date, day_count)
    expected = ts.face_value / ((Decimal(1) + y / Decimal(freq)) ** (Decimal(freq) * t_mat))
    res = price_from_yield(ts, settle, y)
    assert res.accrued_interest == Decimal(0)
    assert res.clean_price == res.dirty_price
    assert abs(res.dirty_price - expected) <= Decimal("1e-40")

    solved = yield_from_price(ts, settle, res.clean_price, price_type="clean")
    assert solved.iterations == 0
    assert solved.solver_method == "closed_form"
    assert abs(solved.yield_to_maturity - y) <= Decimal("1e-30")


def test_i6_accrued_bounds_and_coupon_date_transitions() -> None:
    """I6 & Section 8: 0 <= AI < full coupon, AI==0 on coupon date, day-before, last period."""
    ts = BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.08"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
    )
    full_coupon = Decimal("4")

    # On coupon date
    on_cpn = price_from_yield(ts, date(2025, 1, 15), Decimal("0.06"))
    assert on_cpn.accrued_interest == Decimal(0)
    assert on_cpn.dirty_price == on_cpn.clean_price

    # Day before coupon date (2025-01-14)
    day_before = price_from_yield(ts, date(2025, 1, 14), Decimal("0.06"))
    assert Decimal(0) < day_before.accrued_interest < full_coupon
    assert day_before.dirty_price == day_before.clean_price + day_before.accrued_interest

    # In last coupon period
    last_period = price_from_yield(ts, date(2025, 10, 1), Decimal("0.06"))
    assert Decimal(0) <= last_period.accrued_interest < full_coupon
    assert last_period.dirty_price == last_period.clean_price + last_period.accrued_interest


def test_i11_rounding_only_at_output_and_caller_5_digit_context() -> None:
    """I11 & Fix 4: output unrounded; .rounded() uses 6dp/8dp; 5-digit caller context invariant."""
    ts = BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2054, 1, 15),  # 30-year bond
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.0525"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
    )
    settle = date(2024, 4, 10)
    y = Decimal("0.04875")

    ref_price = price_from_yield(ts, settle, y)
    ref_yield = yield_from_price(ts, settle, ref_price.clean_price, price_type="clean")

    # Unrounded precision > 6/8 dp
    assert ref_price.dirty_price != ref_price.rounded().dirty_price
    assert ref_price.rounded().dirty_price.as_tuple().exponent == -6
    assert ref_price.rounded().clean_price.as_tuple().exponent == -6
    assert ref_yield.rounded().yield_to_maturity.as_tuple().exponent == -8
    assert ref_yield.iterations >= 1

    # Fix 4: 5-digit caller Decimal context produces bit-identical output
    with localcontext(Context(prec=5, rounding=ROUND_HALF_EVEN)):
        p5 = price_from_yield(ts, settle, y)
        ai5 = accrued_interest(ts, settle)
        y5 = yield_from_price(ts, settle, p5.clean_price, price_type="clean")

    assert str(p5.dirty_price) == str(ref_price.dirty_price)
    assert str(p5.clean_price) == str(ref_price.clean_price)
    assert str(ai5) == str(ref_price.accrued_interest)
    assert str(y5.yield_to_maturity) == str(ref_yield.yield_to_maturity)


def test_section8_short_bond_less_than_one_period_and_leap_day() -> None:
    """Section 8: <1-period bond and Feb 29 leap-day settlement."""
    ts = BondTermSheet(
        issue_date=date(2024, 2, 29),
        maturity_date=date(2024, 7, 15),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
    )
    for settle in (date(2024, 2, 29), date(2024, 5, 1)):
        pr = price_from_yield(ts, settle, Decimal("0.05"))
        yr = yield_from_price(ts, settle, pr.clean_price, price_type="clean")
        assert abs(yr.yield_to_maturity - Decimal("0.05")) <= Decimal("1e-25")


def test_i12_settlement_domain_yield_domain_and_non_convergence() -> None:
    """I12 & D-013: invalid settlement, y <= -f, dirty <= 0, float, non-convergence."""
    ts = BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
    )

    # Settlement before issue or >= maturity
    with pytest.raises(ValidationError):
        price_from_yield(ts, date(2024, 1, 14), Decimal("0.05"))
    with pytest.raises(ValidationError):
        price_from_yield(ts, date(2026, 1, 15), Decimal("0.05"))
    with pytest.raises(ValidationError):
        yield_from_price(ts, date(2026, 1, 16), Decimal("100"))

    # Domain boundary 1 + y/f <= 0 (y <= -2 for f=2)
    with pytest.raises(ValidationError):
        price_from_yield(ts, date(2024, 6, 1), Decimal("-2"))
    with pytest.raises(ValidationError):
        price_from_yield(ts, date(2024, 6, 1), Decimal("-2.5"))

    # Float rejected
    with pytest.raises(ValidationError):
        price_from_yield(ts, date(2024, 6, 1), 0.05)  # type: ignore[arg-type]

    # Target dirty <= 0 rejected
    with pytest.raises(ValidationError):
        yield_from_price(ts, date(2024, 6, 1), Decimal("0"), price_type="dirty")

    # Non-convergence raises NumericalError cleanly
    with pytest.raises(NumericalError):
        yield_from_price(
            ts,
            date(2024, 6, 1),
            Decimal("85"),
            price_type="dirty",
            max_iter=1,
            calendar=HolidayCalendar(),
        )
