"""Unit and edge-case tests for business-day calendars and holiday loading."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from bondengine.conventions.calendar import (
    BusinessDayConvention,
    HolidayCalendar,
    add_months,
    load_holidays_json,
)
from bondengine.exceptions import CalendarError


def test_weekend_and_holiday_detection() -> None:
    """Weekends (Sat/Sun) and configured holidays are non-business days."""
    cal = HolidayCalendar.from_dates([date(2024, 1, 26), date(2024, 8, 15)])
    assert not cal.is_business_day(date(2024, 1, 26))  # Friday holiday
    assert not cal.is_business_day(date(2024, 1, 27))  # Saturday
    assert not cal.is_business_day(date(2024, 1, 28))  # Sunday
    assert cal.is_business_day(date(2024, 1, 29))  # Monday


def test_duplicate_and_unsorted_holiday_lists_normalized() -> None:
    """Duplicate and unsorted holidays deduplicate and sort deterministically."""
    dates = [
        date(2024, 12, 25),
        date(2024, 1, 1),
        date(2024, 12, 25),
        date(2024, 5, 1),
        date(2024, 1, 1),
    ]
    cal = HolidayCalendar.from_dates(dates)
    assert cal.holidays == (date(2024, 1, 1), date(2024, 5, 1), date(2024, 12, 25))


def test_business_day_adjustments_all_conventions() -> None:
    """Verify Unadjusted, Following, Modified Following, and Preceding rules."""
    # 2024-03-30 is Saturday, 2024-03-31 is Sunday, 2024-04-01 is Monday (next month)
    cal = HolidayCalendar.from_dates([])
    sat_eom = date(2024, 3, 30)

    assert cal.adjust_date(sat_eom, BusinessDayConvention.UNADJUSTED) == date(2024, 3, 30)
    assert cal.adjust_date(sat_eom, BusinessDayConvention.FOLLOWING) == date(2024, 4, 1)
    assert cal.adjust_date(sat_eom, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2024, 3, 29)
    assert cal.adjust_date(sat_eom, BusinessDayConvention.PRECEDING) == date(2024, 3, 29)


def test_leap_day_adjustment_with_holiday() -> None:
    """Feb 29 leap day falling on a configured holiday adjusts per convention."""
    cal = HolidayCalendar.from_dates([date(2024, 2, 29)])  # Thursday holiday
    leap = date(2024, 2, 29)
    assert cal.adjust_date(leap, BusinessDayConvention.FOLLOWING) == date(2024, 3, 1)
    assert cal.adjust_date(leap, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2024, 2, 28)
    assert cal.adjust_date(leap, BusinessDayConvention.PRECEDING) == date(2024, 2, 28)


def test_load_holidays_json_variants_and_errors(tmp_path: Path) -> None:
    """Load both list and dict JSON formats, and raise CalendarError on invalid data."""
    p1 = tmp_path / "list.json"
    p1.write_text(json.dumps(["2024-12-25", "2024-01-01", "2024-12-25"]), encoding="utf-8")
    cal1 = load_holidays_json(p1)
    assert cal1.holidays == (date(2024, 1, 1), date(2024, 12, 25))

    p2 = tmp_path / "obj.json"
    p2.write_text(
        json.dumps({"name": "TEST", "holidays": ["2024-08-15", "2024-01-26"]}),
        encoding="utf-8",
    )
    cal2 = load_holidays_json(p2)
    assert cal2.holidays == (date(2024, 1, 26), date(2024, 8, 15))
    assert cal2.name == "TEST"

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(["2024-02-30"]), encoding="utf-8")
    with pytest.raises(CalendarError):
        load_holidays_json(bad)

    with pytest.raises(CalendarError):
        load_holidays_json(tmp_path / "missing.json")


def test_add_months_eom_and_leap_day() -> None:
    """EOM rule snaps month-end anchors to month-end; non-EOM clamps safely."""
    assert add_months(date(2023, 2, 28), 6, eom=True) == date(2023, 8, 31)
    assert add_months(date(2023, 2, 28), 6, eom=False) == date(2023, 8, 28)
    assert add_months(date(2024, 2, 29), 12, eom=True) == date(2025, 2, 28)
    assert add_months(date(2024, 2, 28), 6, eom=True) == date(2024, 8, 28)  # 28th != EOM in 2024
    assert add_months(date(2023, 8, 31), 6, eom=False) == date(2024, 2, 29)
