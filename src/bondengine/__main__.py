"""Default package entrypoint for Bond Pricing Engine."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal

from bondengine import __version__
from bondengine.conventions.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.conventions.daycount import DayCountConvention
from bondengine.conventions.schedule import generate_schedule
from bondengine.engine.reference import price_from_yield
from bondengine.engine.solver import yield_from_price
from bondengine.models.termsheet import BondTermSheet


def main() -> None:
    """Run a deterministic standalone Bond Pricing Engine demonstration."""
    cal = HolidayCalendar()
    sample = BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        bond_id="DEMO-5Y-5PCT",
    )
    settlement = date(2025, 4, 10)
    schedule = generate_schedule(sample, cal)
    priced = price_from_yield(sample, settlement, Decimal("0.045"), calendar=cal)
    solved = yield_from_price(sample, settlement, priced.clean_price, calendar=cal)
    rounded_p = priced.rounded()
    rounded_y = solved.rounded()
    summary = {
        "project": "Bond Pricing Engine",
        "version": __version__,
        "bond_id": sample.bond_id,
        "settlement_date": settlement.isoformat(),
        "periods": len(schedule.periods),
        "stub_type": schedule.stub_type.value,
        "clean_price": str(rounded_p.clean_price),
        "dirty_price": str(rounded_p.dirty_price),
        "accrued_interest": str(rounded_p.accrued_interest),
        "yield_to_maturity": str(rounded_y.yield_to_maturity),
        "solver_iterations": solved.iterations,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
