"""Business-day calendars, holiday JSON loading, and date-rolling conventions."""

from __future__ import annotations

import calendar as std_calendar
import json
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from enum import StrEnum
from pathlib import Path

from bondengine.exceptions import CalendarError, ValidationError


class BusinessDayConvention(StrEnum):
    """Business-day adjustment conventions for schedule payment/accrual dates."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"

    @classmethod
    def parse(cls, value: str | BusinessDayConvention) -> BusinessDayConvention:
        """Parse a canonical or human-readable business-day convention string."""
        if isinstance(value, cls):
            return value
        normalized = value.strip().upper().replace(" ", "_").replace("-", "_")
        try:
            return cls(normalized)
        except ValueError as exc:
            raise CalendarError(f"Unsupported business-day convention: {value!r}") from exc


def is_weekend(d: date) -> bool:
    """Return True if date falls on Saturday (5) or Sunday (6)."""
    return d.weekday() >= 5


def end_of_month(year: int, month: int) -> date:
    """Return the last calendar day of the given (year, month)."""
    last_day = std_calendar.monthrange(year, month)[1]
    return date(year, month, last_day)


def is_end_of_month(d: date) -> bool:
    """Return True if d is the last calendar day of its month."""
    return d.day == std_calendar.monthrange(d.year, d.month)[1]


def add_months(anchor: date, months: int, *, eom: bool = False) -> date:
    """Shift an anchor date by an integer number of months.

    Convention: If `eom` is True and `anchor` falls on the last calendar day
    of its month, the returned date also snaps to the last calendar day of the
    target month. Otherwise the day of month is preserved and clamped to the
    target month's length.
    """
    total_months = (anchor.year * 12 + (anchor.month - 1)) + months
    target_year, target_month_zero = divmod(total_months, 12)
    target_month = target_month_zero + 1
    if target_year < 1 or target_year > 9999:
        raise ValidationError(f"Shifted date year out of range: {target_year}")

    month_last_day = std_calendar.monthrange(target_year, target_month)[1]
    if eom and is_end_of_month(anchor):
        target_day = month_last_day
    else:
        target_day = min(anchor.day, month_last_day)
    return date(target_year, target_month, target_day)


@dataclass(frozen=True, slots=True)
class HolidayCalendar:
    """Immutable business-day calendar backed by weekends plus a sorted holiday tuple."""

    holidays: tuple[date, ...] = ()
    name: str = "CUSTOM"

    def __post_init__(self) -> None:
        cleaned: list[date] = []
        for item in self.holidays:
            if isinstance(item, datetime) or not isinstance(item, date):
                raise CalendarError(
                    f"Holiday entries must be datetime.date instances, got {item!r}"
                )
            cleaned.append(item)
        object.__setattr__(self, "holidays", tuple(sorted(set(cleaned))))

    @classmethod
    def from_dates(cls, dates: Iterable[date], *, name: str = "CUSTOM") -> HolidayCalendar:
        """Construct a normalized calendar from any iterable of dates."""
        return cls(holidays=tuple(dates), name=name)

    @property
    def key(self) -> tuple[date, ...]:
        """Return deterministic hashable key for caching schedules against this calendar."""
        return self.holidays

    def is_holiday(self, d: date) -> bool:
        """Return True if d is in the configured holiday list."""
        idx = bisect_left(self.holidays, d)
        return idx < len(self.holidays) and self.holidays[idx] == d

    def is_business_day(self, d: date) -> bool:
        """Return True if d is neither a weekend nor a holiday."""
        return not is_weekend(d) and not self.is_holiday(d)

    def adjust_date(self, d: date, convention: BusinessDayConvention) -> date:
        """Adjust date according to the given BusinessDayConvention.

        Conventions:
        - UNADJUSTED: return d unchanged.
        - FOLLOWING: advance to the next business day.
        - PRECEDING: step back to the previous business day.
        - MODIFIED_FOLLOWING: FOLLOWING unless month changes, in which case PRECEDING.
        """
        if convention == BusinessDayConvention.UNADJUSTED:
            return d

        if self.is_business_day(d):
            return d

        if convention == BusinessDayConvention.FOLLOWING:
            return self._step_to_business_day(d, step=1)

        if convention == BusinessDayConvention.PRECEDING:
            return self._step_to_business_day(d, step=-1)

        if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
            candidate = self._step_to_business_day(d, step=1)
            if candidate.month != d.month:
                return self._step_to_business_day(d, step=-1)
            return candidate

        raise CalendarError(f"Unsupported business-day convention: {convention!r}")

    def _step_to_business_day(self, d: date, *, step: int) -> date:
        """Step forward (step=1) or backward (step=-1) until a business day is reached."""
        delta = timedelta(days=step)
        cur = d
        # Guard against pathological infinite calendars (e.g., 400 consecutive holidays)
        for _ in range(400):
            if self.is_business_day(cur):
                return cur
            cur += delta
        raise CalendarError(f"Could not find a business day within 400 days of {d.isoformat()}")


def load_holidays_json(path: Path) -> HolidayCalendar:
    """Load a HolidayCalendar from a JSON file using pathlib.

    Supported JSON formats:
    - List of ISO-8601 date strings: ["2024-01-01", "2024-12-25"]
    - Object with "holidays" list and optional "name": {"name": "IN", "holidays": [...]}
    """
    if not isinstance(path, Path):
        raise CalendarError(f"path must be a pathlib.Path, got {type(path).__name__}")
    if not path.is_file():
        raise CalendarError(f"Holiday JSON file not found: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
        payload = json.loads(raw_text, parse_float=Decimal)
    except (OSError, json.JSONDecodeError) as exc:
        raise CalendarError(f"Failed to read/parse holiday JSON {path}: {exc}") from exc

    cal_name = path.stem.upper()
    if isinstance(payload, list):
        raw_dates = payload
    elif isinstance(payload, dict):
        if "holidays" not in payload or not isinstance(payload["holidays"], list):
            raise CalendarError(f"Holiday JSON object in {path} must contain a 'holidays' list")
        raw_dates = payload["holidays"]
        if "name" in payload:
            if not isinstance(payload["name"], str) or not payload["name"].strip():
                raise CalendarError(f"Holiday JSON 'name' in {path} must be a non-empty string")
            cal_name = payload["name"].strip()
    else:
        raise CalendarError(f"Holiday JSON in {path} must be a list or object")

    parsed_dates: list[date] = []
    for entry in raw_dates:
        if not isinstance(entry, str):
            raise CalendarError(f"Holiday entry must be an ISO date string, got {entry!r}")
        try:
            parsed_dates.append(date.fromisoformat(entry))
        except ValueError as exc:
            raise CalendarError(f"Invalid ISO holiday date {entry!r} in {path}") from exc

    return HolidayCalendar.from_dates(parsed_dates, name=cal_name)
