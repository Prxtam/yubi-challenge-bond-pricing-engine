"""Pricing off a zero curve with a z-spread, and spread risk (M3b, D-028..D-030).

    P_dirty = sum_i  CF_i * DF(t_i) * exp(-z * t_i)

Cash-flow *amounts* come from the accrual schedule (so a holiday never changes a coupon);
discounting happens at the *adjusted payment dates* (D-001). Payments on or before the
valuation date are omitted; if none remain a `CurveError` is raised. The curve's valuation
date must equal the settlement date. The z-spread is continuously compounded, as in SPEC
section 3. Everything runs in the central 50-digit context; rounding only in `.rounded()`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Literal

from bondengine.conventions.calendar import HolidayCalendar
from bondengine.conventions.schedule import generate_schedule
from bondengine.engine.reference import prepare_bond_pricing, validate_settlement_date
from bondengine.exceptions import CurveError, NumericalError, ValidationError
from bondengine.models.curve import ZeroCurve
from bondengine.models.termsheet import BondTermSheet
from bondengine.numerics import (
    DEFAULT_PRICE_DP,
    DEFAULT_YIELD_DP,
    decimal_context,
    round_decimal,
)

_ONE_BP = Decimal("0.0001")
_Z_LIMIT = Decimal(8)


@dataclass(frozen=True, slots=True)
class CurveCashFlow:
    payment_date: date
    amount: Decimal


@dataclass(frozen=True, slots=True)
class CurvePriceResult:
    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal
    z_spread: Decimal
    cash_flows_discounted: int

    def rounded(self, dp: int = DEFAULT_PRICE_DP) -> CurvePriceResult:
        return CurvePriceResult(
            dirty_price=round_decimal(self.dirty_price, dp),
            clean_price=round_decimal(self.clean_price, dp),
            accrued_interest=round_decimal(self.accrued_interest, dp),
            z_spread=round_decimal(self.z_spread, DEFAULT_YIELD_DP),
            cash_flows_discounted=self.cash_flows_discounted,
        )


@dataclass(frozen=True, slots=True)
class ZSpreadResult:
    z_spread: Decimal
    iterations: int
    price: CurvePriceResult

    def rounded(self) -> ZSpreadResult:
        return ZSpreadResult(
            round_decimal(self.z_spread, DEFAULT_YIELD_DP), self.iterations, self.price.rounded()
        )


@dataclass(frozen=True, slots=True)
class SpreadRisk:
    """Sensitivity to a parallel shift of the continuous z-spread."""

    dirty_price: Decimal
    spread_duration: Decimal  # years: sum(t_i * PV_i) / P
    spread_dv01: Decimal  # price change for +1bp of z, in face-value units


def curve_cash_flows(
    term_sheet: BondTermSheet,
    settlement_date: date,
    calendar: HolidayCalendar | None = None,
) -> tuple[CurveCashFlow, ...]:
    """Remaining cash flows (amount, adjusted payment date) strictly after settlement."""
    validate_settlement_date(term_sheet, settlement_date)
    schedule = generate_schedule(term_sheet, calendar)
    return tuple(
        CurveCashFlow(p.payment_date, p.total_cash_flow)
        for p in schedule.periods
        if p.accrual_end > settlement_date and p.payment_date > settlement_date
    )


def _prepare(
    term_sheet: BondTermSheet,
    settlement_date: date,
    curve: ZeroCurve,
    calendar: HolidayCalendar | None,
) -> tuple[list[tuple[Decimal, Decimal]], Decimal]:
    """Return ([(t_i, CF_i * DF_i)], accrued) once, so spread solves are cheap."""
    if curve.valuation_date != settlement_date:
        raise CurveError(
            f"curve valuation_date {curve.valuation_date} must equal settlement_date "
            f"{settlement_date}"
        )
    flows = curve_cash_flows(term_sheet, settlement_date, calendar)
    if not flows:
        raise CurveError("no cash flows remain after the valuation date")
    accrued = prepare_bond_pricing(term_sheet, settlement_date, calendar).accrued_interest
    terms = [
        (curve.time(f.payment_date), f.amount * curve.discount_factor(f.payment_date))
        for f in flows
    ]
    return terms, accrued


def _check_decimal(value: object, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal) or not value.is_finite():
        raise ValidationError(f"{name} must be a finite Decimal")
    return value


def _pv(terms: list[tuple[Decimal, Decimal]], z: Decimal) -> Decimal:
    return sum((base * (-z * t).exp() for t, base in terms), Decimal(0))


def price_from_curve(
    term_sheet: BondTermSheet,
    settlement_date: date,
    curve: ZeroCurve,
    z_spread: Decimal = Decimal(0),
    calendar: HolidayCalendar | None = None,
) -> CurvePriceResult:
    """Dirty/clean price of a bond discounted on `curve` plus a continuous z-spread."""
    z = _check_decimal(z_spread, "z_spread")
    with decimal_context():
        terms, accrued = _prepare(term_sheet, settlement_date, curve, calendar)
        dirty = _pv(terms, z)
        return CurvePriceResult(dirty, dirty - accrued, accrued, z, len(terms))


def z_spread_from_price(
    term_sheet: BondTermSheet,
    settlement_date: date,
    curve: ZeroCurve,
    target_price: Decimal,
    price_type: Literal["clean", "dirty"] = "clean",
    calendar: HolidayCalendar | None = None,
    tol: Decimal = Decimal("1e-35"),
    max_iter: int = 200,
) -> ZSpreadResult:
    """Solve the z-spread that reprices the bond to `target_price` on `curve`.

    Price is strictly decreasing in z, so the root is bracketed (expanding to |z| <= 8) and
    found by safeguarded Newton on ln P(z) - ln(target) with bisection fallback. An unreachable
    target raises `NumericalError`; nothing is guessed.
    """
    target = _check_decimal(target_price, "target_price")
    if price_type not in ("clean", "dirty"):
        raise ValidationError(f"price_type must be 'clean' or 'dirty', got {price_type!r}")
    with decimal_context():
        terms, accrued = _prepare(term_sheet, settlement_date, curve, calendar)
        dirty_target = target + accrued if price_type == "clean" else target
        if dirty_target <= 0:
            raise ValidationError("the dirty target price must be positive")
        ln_t = dirty_target.ln()

        lo, hi = Decimal("-0.5"), Decimal("0.5")
        while _pv(terms, lo) < dirty_target:
            if lo <= -_Z_LIMIT:
                raise NumericalError("target price is above any price reachable with z >= -8")
            lo *= 2
        while _pv(terms, hi) > dirty_target:
            if hi >= _Z_LIMIT:
                raise NumericalError("target price is below any price reachable with z <= 8")
            hi *= 2

        z = Decimal(0) if lo < 0 < hi else (lo + hi) / 2
        for iteration in range(1, max_iter + 1):
            p = _pv(terms, z)
            h = p.ln() - ln_t
            if abs(h) < tol or hi - lo < Decimal("1e-45"):
                result = CurvePriceResult(p, p - accrued, accrued, z, len(terms))
                return ZSpreadResult(z, iteration, result)
            if h > 0:  # price too high -> need larger z
                lo = z
            else:
                hi = z
            slope = -sum((t * base * (-z * t).exp() for t, base in terms), Decimal(0)) / p
            step = z - h / slope if slope != 0 else lo - 1
            z = step if lo < step < hi else (lo + hi) / 2
        raise NumericalError(f"z-spread solver did not converge in {max_iter} iterations")


def spread_risk(
    term_sheet: BondTermSheet,
    settlement_date: date,
    curve: ZeroCurve,
    z_spread: Decimal = Decimal(0),
    calendar: HolidayCalendar | None = None,
) -> SpreadRisk:
    """Spread duration and DV01 (analytic): a parallel shift of the continuous zero rate."""
    z = _check_decimal(z_spread, "z_spread")
    with decimal_context():
        terms, _ = _prepare(term_sheet, settlement_date, curve, calendar)
        pvs = [(t, base * (-z * t).exp()) for t, base in terms]
        price = sum((pv for _, pv in pvs), Decimal(0))
        weighted = sum((t * pv for t, pv in pvs), Decimal(0))
        return SpreadRisk(price, weighted / price, weighted * _ONE_BP)
