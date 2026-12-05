"""Analytic yield risk measures on the Decimal reference engine (SPEC Section 3, I9).

Notation: with g = 1 + y/f and cash flow k (k = 0..n-1) discounted by g^(e_k),
e_k = w + k (periods; for zero-coupon bonds e_0 = f * T):

    PV_k   = CF_k / g^e_k                     P = sum PV_k  (dirty price)
    D_mac  = sum (e_k / f) * PV_k / P         (years)
    D_mod  = D_mac / g                        (years)
    dP/dy  = -sum e_k * PV_k / (g * f)
    d2P/dy2 = sum e_k * (e_k + 1) * PV_k / (g^2 * f^2)
    Convexity = (d2P/dy2) / P                 (years^2, per unit yield squared)
    DV01   = -dP/dy * 0.0001                  (price change per +1bp, in the same
                                               units as face_value; i.e. per `face_value`)

Accrued interest does not depend on yield, so clean and dirty DV01 coincide.
All arithmetic runs inside the central 50-digit context; nothing is rounded except in
`RiskResult.rounded()` at the output boundary (D-009).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from bondengine.conventions.calendar import HolidayCalendar
from bondengine.engine.reference import (
    PreparedBondPricing,
    prepare_bond_pricing,
    validate_yield_rate,
)
from bondengine.models.termsheet import BondTermSheet
from bondengine.numerics import DEFAULT_PRICE_DP, decimal_context, round_decimal

ONE_BASIS_POINT = Decimal("0.0001")


@dataclass(frozen=True, slots=True)
class RiskResult:
    """Full-precision (unrounded) yield risk measures at a settlement date."""

    yield_rate: Decimal
    dirty_price: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    dp_dy: Decimal
    d2p_dy2: Decimal

    def rounded(self, dp: int = DEFAULT_PRICE_DP) -> RiskResult:
        """Return a copy rounded to `dp` places (ROUND_HALF_EVEN), for output only."""
        return RiskResult(
            yield_rate=self.yield_rate,
            dirty_price=round_decimal(self.dirty_price, dp),
            macaulay_duration=round_decimal(self.macaulay_duration, dp),
            modified_duration=round_decimal(self.modified_duration, dp),
            convexity=round_decimal(self.convexity, dp),
            dv01=round_decimal(self.dv01, dp),
            dp_dy=round_decimal(self.dp_dy, dp),
            d2p_dy2=round_decimal(self.d2p_dy2, dp),
        )


def risk_from_prepared(prepared: PreparedBondPricing, yield_rate: Decimal) -> RiskResult:
    """Compute risk measures from precomputed cash flows and fractional period `w`."""
    with decimal_context():
        y = validate_yield_rate(yield_rate, prepared.frequency)
        f = Decimal(prepared.frequency)
        g = Decimal(1) + y / f
        w = prepared.fractional_period

        price = Decimal(0)
        weighted_time = Decimal(0)
        first = Decimal(0)
        second = Decimal(0)
        for k, cf in enumerate(prepared.cash_flows):
            e_k = w + Decimal(k)
            pv = cf / (g**e_k)
            price += pv
            weighted_time += (e_k / f) * pv
            first += e_k * pv
            second += e_k * (e_k + Decimal(1)) * pv

        macaulay = weighted_time / price
        dp_dy = -first / (g * f)
        d2p_dy2 = second / (g * g * f * f)
        return RiskResult(
            yield_rate=y,
            dirty_price=price,
            macaulay_duration=macaulay,
            modified_duration=macaulay / g,
            convexity=d2p_dy2 / price,
            dv01=-dp_dy * ONE_BASIS_POINT,
            dp_dy=dp_dy,
            d2p_dy2=d2p_dy2,
        )


def risk_from_yield(
    term_sheet: BondTermSheet,
    settlement_date: date,
    yield_rate: Decimal,
    calendar: HolidayCalendar | None = None,
) -> RiskResult:
    """Yield-based duration, convexity and DV01 for a bond at `settlement_date`."""
    with decimal_context():
        prepared = prepare_bond_pricing(term_sheet, settlement_date, calendar)
        return risk_from_prepared(prepared, yield_rate)
