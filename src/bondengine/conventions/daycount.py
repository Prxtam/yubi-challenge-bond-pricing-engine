"""Exact Decimal day-count conventions for fixed-income accrual and discounting.

All arithmetic uses decimal.Decimal under a local context with precision >= 40
(configured at 50 digits) and ROUND_HALF_EVEN with no intermediate rounding
(SPEC Section 4, D-009).
"""

from __future__ import annotations

import calendar as std_calendar
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from enum import StrEnum

from bondengine.conventions.calendar import end_of_month
from bondengine.exceptions import ConventionError, ValidationError

DECIMAL_PRECISION = 50


@contextmanager
def decimal_context() -> Iterator[Context]:
    """Provide an isolated high-precision ROUND_HALF_EVEN Decimal context."""
    with localcontext(Context(prec=DECIMAL_PRECISION, rounding=ROUND_HALF_EVEN)) as ctx:
        yield ctx


class DayCountConvention(StrEnum):
    """Supported day-count conventions (SPEC Section 2, D-002)."""

    THIRTY_360_US = "30/360 US"
    THIRTY_E_360_EUROBOND = "30E/360 Eurobond"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ICMA = "ACT/ACT ICMA"
    ACT_ACT_ISDA = "ACT/ACT ISDA"

    @classmethod
    def parse(cls, value: str | DayCountConvention) -> DayCountConvention:
        """Parse canonical or common alias day-count names into DayCountConvention."""
        if isinstance(value, cls):
            return value
        raw = value.strip()
        aliases = {
            "30/360 US": cls.THIRTY_360_US,
            "30/360 US (BOND BASIS)": cls.THIRTY_360_US,
            "30U/360": cls.THIRTY_360_US,
            "30E/360": cls.THIRTY_E_360_EUROBOND,
            "30E/360 EUROBOND": cls.THIRTY_E_360_EUROBOND,
            "ACT/360": cls.ACT_360,
            "ACT/365F": cls.ACT_365F,
            "ACT/ACT ICMA": cls.ACT_ACT_ICMA,
            "ACT/ACT ISDA": cls.ACT_ACT_ISDA,
        }
        key = raw.upper()
        if key in aliases:
            return aliases[key]
        raise ConventionError(f"Unsupported day-count convention: {value!r}")


def _validate_date_pair(start: date, end: date) -> None:
    """Validate that start and end are proper date objects with start <= end."""
    if isinstance(start, datetime) or not isinstance(start, date):
        raise ValidationError(f"start must be a date, got {start!r}")
    if isinstance(end, datetime) or not isinstance(end, date):
        raise ValidationError(f"end must be a date, got {end!r}")
    if end < start:
        raise ValidationError(
            f"End date {end.isoformat()} cannot precede start date {start.isoformat()}"
        )


def _is_last_day_of_feb(d: date) -> bool:
    """Return True if d is February 28 (non-leap) or February 29 (leap)."""
    return d.month == 2 and d.day == end_of_month(d.year, 2).day


def _thirty_360_us_days(start: date, end: date) -> int:
    """Compute 30/360 US (Bond Basis / SIA) day count between start and end.

    Rules (D-002):
    1. If D1 is the last day of February and D2 is the last day of February, D2 = 30.
    2. If D1 is the last day of February, D1 = 30.
    3. If D2 == 31 and D1 in {30, 31}, D2 = 30.
    4. If D1 == 31, D1 = 30.
    """
    d1 = start.day
    d2 = end.day
    feb_eom_1 = _is_last_day_of_feb(start)
    feb_eom_2 = _is_last_day_of_feb(end)

    if feb_eom_1 and feb_eom_2:
        d2 = 30
    if feb_eom_1:
        d1 = 30
    if d2 == 31 and d1 in (30, 31):
        d2 = 30
    if d1 == 31:
        d1 = 30

    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def _thirty_e_360_eurobond_days(start: date, end: date) -> int:
    """Compute 30E/360 Eurobond (ISDA 2006 4.16(g)) day count between start and end.

    Rules (D-002):
    1. If D1 == 31, D1 = 30.
    2. If D2 == 31, D2 = 30 (no February adjustment).
    """
    d1 = 30 if start.day == 31 else start.day
    d2 = 30 if end.day == 31 else end.day
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def days_between(start: date, end: date, convention: DayCountConvention) -> int:
    """Return numerator day count between start and end under the given convention."""
    _validate_date_pair(start, end)
    if start == end:
        return 0
    if convention == DayCountConvention.THIRTY_360_US:
        return _thirty_360_us_days(start, end)
    if convention == DayCountConvention.THIRTY_E_360_EUROBOND:
        return _thirty_e_360_eurobond_days(start, end)
    return (end - start).days


def _act_act_isda(start: date, end: date) -> Decimal:
    """Compute ACT/ACT ISDA year fraction over [start, end) split by calendar year."""
    with decimal_context():
        total = Decimal(0)
        for year in range(start.year, end.year + 1):
            seg_start = max(start, date(year, 1, 1))
            seg_end = min(end, date(year + 1, 1, 1))
            if seg_end > seg_start:
                days = (seg_end - seg_start).days
                year_days = 366 if std_calendar.isleap(year) else 365
                total += Decimal(days) / Decimal(year_days)
        return total


def icma_year_fraction(
    start: date,
    end: date,
    frequency: int,
    quasi_dates: tuple[date, ...],
) -> Decimal:
    """Compute ACT/ACT ICMA year fraction across one or more quasi-coupon periods.

    Formula (ICMA Rule 251 / D-004):
    Split [start, end] across consecutive quasi-coupon reference intervals
    [q_j, q_{j+1}] from `quasi_dates`. Each sub-period contributes
    `ActualDays(sub) / (frequency * ActualDays(q_j, q_{j+1}))`, and exact full
    quasi-periods return `Decimal(1) / Decimal(frequency)` directly.
    """
    _validate_date_pair(start, end)
    if frequency not in (1, 2, 4, 12):
        raise ConventionError(f"ICMA frequency must be one of 1, 2, 4, 12; got {frequency}")
    if len(quasi_dates) < 2:
        raise ConventionError("quasi_dates must contain at least 2 boundary dates for ICMA")
    for idx in range(len(quasi_dates) - 1):
        if quasi_dates[idx] >= quasi_dates[idx + 1]:
            raise ConventionError("quasi_dates must be strictly increasing")
    if start < quasi_dates[0] or end > quasi_dates[-1]:
        raise ConventionError(
            f"Interval [{start.isoformat()}, {end.isoformat()}] outside quasi_dates bounds "
            f"[{quasi_dates[0].isoformat()}, {quasi_dates[-1].isoformat()}]"
        )
    if start == end:
        return Decimal(0)

    with decimal_context():
        freq_dec = Decimal(frequency)
        total = Decimal(0)
        for idx in range(len(quasi_dates) - 1):
            q_start = quasi_dates[idx]
            q_end = quasi_dates[idx + 1]
            sub_start = max(start, q_start)
            sub_end = min(end, q_end)
            if sub_end <= sub_start:
                continue
            if sub_start == q_start and sub_end == q_end:
                total += Decimal(1) / freq_dec
            else:
                sub_days = Decimal((sub_end - sub_start).days)
                ref_days = Decimal((q_end - q_start).days)
                total += sub_days / (freq_dec * ref_days)
        return total


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    *,
    frequency: int | None = None,
    ref_start: date | None = None,
    ref_end: date | None = None,
) -> Decimal:
    """Compute exact Decimal year fraction between start and end under `convention`.

    Conventions:
    - 30/360 US: Bond Basis / SIA 30/360 with Feb EOM adjustment, divided by 360.
    - 30E/360 Eurobond: Eurobond 30E/360 without Feb adjustment, divided by 360.
    - ACT/360: actual days / 360.
    - ACT/365F: actual days / 365.
    - ACT/ACT ISDA: sum over calendar years of actual days / (366 if leap else 365).
    - ACT/ACT ICMA: requires `frequency`, `ref_start`, and `ref_end`; returns
      `1 / frequency` for exact full periods and `actual / (frequency * ref_days)`
      for sub-periods. For multi-period stubs use `icma_year_fraction`.
    """
    _validate_date_pair(start, end)
    if start == end:
        return Decimal(0)

    with decimal_context():
        if convention == DayCountConvention.THIRTY_360_US:
            return Decimal(_thirty_360_us_days(start, end)) / Decimal(360)

        if convention == DayCountConvention.THIRTY_E_360_EUROBOND:
            return Decimal(_thirty_e_360_eurobond_days(start, end)) / Decimal(360)

        if convention == DayCountConvention.ACT_360:
            return Decimal((end - start).days) / Decimal(360)

        if convention == DayCountConvention.ACT_365F:
            return Decimal((end - start).days) / Decimal(365)

        if convention == DayCountConvention.ACT_ACT_ISDA:
            return _act_act_isda(start, end)

        if convention == DayCountConvention.ACT_ACT_ICMA:
            if frequency is None or ref_start is None or ref_end is None:
                raise ConventionError(
                    "ACT/ACT ICMA requires frequency, ref_start, and ref_end"
                )
            return icma_year_fraction(start, end, frequency, (ref_start, ref_end))

        raise ConventionError(f"Unsupported day-count convention: {convention!r}")
