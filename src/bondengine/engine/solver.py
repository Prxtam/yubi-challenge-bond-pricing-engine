"""Yield-to-maturity solver using safeguarded Newton-Raphson with Brent/bisection fallback.

To avoid the vertical asymptote at y -> -f+, fixed-rate solving operates in the
smooth log-compounding coordinate u = ln(1 + y/f) on ln(P_dirty(u)) - ln(target),
inside a guaranteed bracket [lo_u, hi_u] with Brent/bisection fallback (D-014).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation, Overflow
from typing import Literal

from bondengine.conventions.calendar import HolidayCalendar
from bondengine.engine.reference import (
    PreparedBondPricing,
    prepare_bond_pricing,
    price_prepared_and_derivative,
)
from bondengine.exceptions import NumericalError, ValidationError
from bondengine.models.termsheet import BondTermSheet
from bondengine.numerics import (
    DEFAULT_PRICE_DP,
    DEFAULT_YIELD_DP,
    decimal_context,
    round_decimal,
)

DEFAULT_YIELD_TOL = Decimal("1e-30")


@dataclass(frozen=True, slots=True)
class RoundedYieldResult:
    """Output-boundary rounded view of a yield solve result (D-009, D-013)."""

    yield_to_maturity: Decimal
    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal
    yield_dp: int
    price_dp: int


@dataclass(frozen=True, slots=True)
class YieldResult:
    """Full-precision unrounded Decimal yield-to-maturity result."""

    yield_to_maturity: Decimal
    iterations: int
    solver_method: str
    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal

    def rounded(
        self,
        yield_dp: int = DEFAULT_YIELD_DP,
        price_dp: int = DEFAULT_PRICE_DP,
    ) -> RoundedYieldResult:
        """Return output-boundary rounded yield and prices using ROUND_HALF_EVEN."""
        return RoundedYieldResult(
            yield_to_maturity=round_decimal(self.yield_to_maturity, yield_dp),
            dirty_price=round_decimal(self.dirty_price, price_dp),
            clean_price=round_decimal(self.clean_price, price_dp),
            accrued_interest=round_decimal(self.accrued_interest, price_dp),
            yield_dp=yield_dp,
            price_dp=price_dp,
        )


def _u_to_yield(u: Decimal, freq_dec: Decimal) -> Decimal:
    """Map u = ln(1 + y/f) back to nominal yield y = f * (exp(u) - 1)."""
    return freq_dec * (u.exp() - Decimal(1))


def _eval_log_obj(
    prepared: PreparedBondPricing, u: Decimal, ln_target: Decimal
) -> tuple[Decimal, Decimal, Decimal]:
    """Evaluate (ln(P(u)) - ln(target), d/du ln(P(u)), P(u)) in log-compounding space."""
    freq_dec = Decimal(prepared.frequency)
    try:
        y = _u_to_yield(u, freq_dec)
        if Decimal(1) + y / freq_dec <= Decimal(0):
            raise NumericalError(f"Yield {y} reached domain boundary -f")
        dirty, dp_dy = price_prepared_and_derivative(prepared, y)
        if dirty <= Decimal(0):
            raise NumericalError(f"Non-positive dirty price {dirty} at u={u}")
        # dP/du = (dP/dy) * (dy/du) = (dP/dy) * f * (1 + y/f)
        dh_du = (dp_dy * freq_dec * (Decimal(1) + y / freq_dec)) / dirty
        return dirty.ln() - ln_target, dh_du, dirty
    except (Overflow, InvalidOperation) as exc:
        raise NumericalError(f"Decimal overflow/invalid operation at log-yield u={u}") from exc


def _find_bracket_u(
    prepared: PreparedBondPricing,
    ln_target: Decimal,
    initial_u: Decimal,
) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    """Find a guaranteed bracket [lo_u, hi_u] with h(lo_u) >= 0 >= h(hi_u)."""
    lo = initial_u
    h_lo, _, _ = _eval_log_obj(prepared, lo, ln_target)
    step = Decimal("0.5")
    for _ in range(200):
        if h_lo >= Decimal(0):
            break
        lo = lo - step
        step *= Decimal(2)
        h_lo, _, _ = _eval_log_obj(prepared, lo, ln_target)
    else:
        raise NumericalError("Failed to bracket lower yield bound")

    hi = max(initial_u, lo)
    h_hi, _, _ = _eval_log_obj(prepared, hi, ln_target)
    step = Decimal("0.5")
    for _ in range(200):
        if h_hi <= Decimal(0):
            break
        hi = hi + step
        step *= Decimal(2)
        h_hi, _, _ = _eval_log_obj(prepared, hi, ln_target)
    else:
        raise NumericalError("Failed to bracket upper yield bound")

    return lo, h_lo, hi, h_hi


def _brent_bisection_step(
    lo: Decimal,
    h_lo: Decimal,
    hi: Decimal,
    h_hi: Decimal,
    prev_u: Decimal | None,
    prev_h: Decimal | None,
    cur_u: Decimal,
    cur_h: Decimal,
    bisection_forced: bool,
) -> Decimal:
    """Compute a Brent-style secant step with mandatory bisection fallback."""
    mid = (lo + hi) / Decimal(2)
    if bisection_forced:
        return mid
    margin = (hi - lo) * Decimal("0.05")
    if prev_u is not None and prev_h is not None and prev_h != cur_h:
        cand = cur_u - cur_h * (cur_u - prev_u) / (cur_h - prev_h)
        if lo + margin < cand < hi - margin:
            return cand
    if h_lo != h_hi:
        sec = lo - h_lo * (hi - lo) / (h_hi - h_lo)
        if lo + margin < sec < hi - margin:
            return sec
    return mid


def yield_from_price(
    term_sheet: BondTermSheet,
    settlement_date: date,
    target_price: Decimal,
    *,
    price_type: Literal["clean", "dirty"] = "clean",
    calendar: HolidayCalendar | None = None,
    tol: Decimal = DEFAULT_YIELD_TOL,
    max_iter: int = 100,
) -> YieldResult:
    """Solve for nominal yield compounded at coupon frequency from clean or dirty price.

    Uses safeguarded Newton-Raphson in log-compounding space u = ln(1 + y/f) inside
    a guaranteed bracket [lo_u, hi_u], falling back to Brent-style secant/bisection
    steps whenever Newton leaves the bracket or stalls. Non-convergence raises
    NumericalError (never returns an unconverged guess).
    """
    if isinstance(target_price, bool) or not isinstance(target_price, Decimal):
        raise ValidationError(
            f"target_price must be a Decimal (floats are forbidden), got {target_price!r}"
        )
    if not target_price.is_finite():
        raise ValidationError(f"target_price must be finite, got {target_price!r}")
    if price_type not in ("clean", "dirty"):
        raise ValidationError(f"price_type must be 'clean' or 'dirty', got {price_type!r}")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValidationError(f"max_iter must be a positive int, got {max_iter!r}")
    if isinstance(tol, bool) or not isinstance(tol, Decimal) or not tol.is_finite() or tol <= 0:
        raise ValidationError(f"tol must be a positive finite Decimal, got {tol!r}")

    with decimal_context():
        prepared = prepare_bond_pricing(term_sheet, settlement_date, calendar)
        ai = prepared.accrued_interest
        target_dirty = target_price + ai if price_type == "clean" else target_price
        if target_dirty <= Decimal(0):
            raise ValidationError(
                f"Target dirty price ({target_dirty}) must be strictly positive"
            )

        freq_dec = Decimal(prepared.frequency)
        if prepared.is_zero_coupon:
            t_years = prepared.zero_coupon_years
            ratio = prepared.zero_coupon_face / target_dirty
            y_zero = freq_dec * (ratio ** (Decimal(1) / (freq_dec * t_years)) - Decimal(1))
            dirty_actual, _ = price_prepared_and_derivative(prepared, y_zero)
            return YieldResult(
                yield_to_maturity=y_zero,
                iterations=0,
                solver_method="closed_form",
                dirty_price=dirty_actual,
                clean_price=dirty_actual,
                accrued_interest=Decimal(0),
            )

        ln_target = target_dirty.ln()
        initial_u = (Decimal(1) + term_sheet.coupon_rate / freq_dec).ln()
        lo, h_lo, hi, h_hi = _find_bracket_u(prepared, ln_target, initial_u)

        if h_lo == Decimal(0):
            y_sol = _u_to_yield(lo, freq_dec)
            dirty_actual, _ = price_prepared_and_derivative(prepared, y_sol)
            return YieldResult(
                yield_to_maturity=y_sol,
                iterations=0,
                solver_method="newton",
                dirty_price=dirty_actual,
                clean_price=dirty_actual - ai,
                accrued_interest=ai,
            )
        if h_hi == Decimal(0):
            y_sol = _u_to_yield(hi, freq_dec)
            dirty_actual, _ = price_prepared_and_derivative(prepared, y_sol)
            return YieldResult(
                yield_to_maturity=y_sol,
                iterations=0,
                solver_method="newton",
                dirty_price=dirty_actual,
                clean_price=dirty_actual - ai,
                accrued_interest=ai,
            )

        u = initial_u if lo < initial_u < hi else (lo + hi) / Decimal(2)
        prev_u: Decimal | None = None
        prev_h: Decimal | None = None
        used_fallback = False
        prev_width = hi - lo

        for iteration in range(1, max_iter + 1):
            h_val, dh_du, dirty_cur = _eval_log_obj(prepared, u, ln_target)
            if h_val > Decimal(0):
                lo, h_lo = u, h_val
            elif h_val < Decimal(0):
                hi, h_hi = u, h_val
            else:
                lo = hi = u

            price_err = abs(dirty_cur - target_dirty)
            if price_err <= tol and (abs(h_val) <= tol or (hi - lo) <= tol):
                y_sol = _u_to_yield(u, freq_dec)
                return YieldResult(
                    yield_to_maturity=y_sol,
                    iterations=iteration,
                    solver_method="newton+brent" if used_fallback else "newton",
                    dirty_price=dirty_cur,
                    clean_price=dirty_cur - ai,
                    accrued_interest=ai,
                )

            width = hi - lo
            newton_ok = False
            u_next = u
            if dh_du != Decimal(0):
                u_newton = u - h_val / dh_du
                if lo < u_newton < hi and (
                    iteration <= 2 or abs(u_newton - u) <= Decimal("0.9") * width
                ):
                    u_next = u_newton
                    newton_ok = True

            if not newton_ok:
                used_fallback = True
                force_bisect = width > prev_width * Decimal("0.5")
                u_next = _brent_bisection_step(
                    lo, h_lo, hi, h_hi, prev_u, prev_h, u, h_val, force_bisect
                )

            prev_width = width
            prev_u, prev_h = u, h_val
            u = u_next

        raise NumericalError(
            f"Yield solver did not converge within {max_iter} iterations "
            f"(log_residual={prev_h}, bracket_u=[{lo}, {hi}])"
        )
