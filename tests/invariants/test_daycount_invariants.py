"""Invariant I8 and edge-case tests for day-count conventions."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from bondengine.conventions.daycount import (
    DayCountConvention,
    icma_year_fraction,
    year_fraction,
)
from bondengine.exceptions import ConventionError, ValidationError


def test_i8_act_360_and_act_365f_additivity() -> None:
    """I8: ACT/360 and ACT/365F are exactly additive in Decimal."""
    d1, d2, d3 = date(2023, 11, 15), date(2024, 2, 29), date(2024, 7, 1)
    for conv in (DayCountConvention.ACT_360, DayCountConvention.ACT_365F):
        left = year_fraction(d1, d2, conv) + year_fraction(d2, d3, conv)
        right = year_fraction(d1, d3, conv)
        assert isinstance(left, Decimal)
        assert left == right


def test_i8_act_act_isda_leap_boundary_and_additivity() -> None:
    """I8: ACT/ACT ISDA splits across leap/non-leap years using [start, end) semantics."""
    # Dec 31 of leap year 2024 to Jan 1 of 2025 is 1 day in leap year 2024
    assert year_fraction(date(2024, 12, 31), date(2025, 1, 1), DayCountConvention.ACT_ACT_ISDA) == (
        Decimal(1) / Decimal(366)
    )
    # Full leap and non-leap years equal exactly 1
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), DayCountConvention.ACT_ACT_ISDA) == (
        Decimal(1)
    )
    assert year_fraction(date(2023, 1, 1), date(2024, 1, 1), DayCountConvention.ACT_ACT_ISDA) == (
        Decimal(1)
    )
    # Cross-year split
    expected = Decimal(184) / Decimal(365) + Decimal(182) / Decimal(366)
    assert (
        year_fraction(date(2023, 7, 1), date(2024, 7, 1), DayCountConvention.ACT_ACT_ISDA)
        == expected
    )
    # Published ISDA 2006 Sec 4.16(b) examples
    assert year_fraction(
        date(2003, 11, 1), date(2004, 5, 1), DayCountConvention.ACT_ACT_ISDA
    ) == (Decimal(61) / Decimal(365) + Decimal(121) / Decimal(366))
    assert year_fraction(
        date(1999, 2, 1), date(1999, 7, 1), DayCountConvention.ACT_ACT_ISDA
    ) == (Decimal(150) / Decimal(365))
    assert year_fraction(
        date(2004, 1, 1), date(2004, 7, 1), DayCountConvention.ACT_ACT_ISDA
    ) == (Decimal(182) / Decimal(366))


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
def test_i8_act_act_icma_full_period_exact(freq: int) -> None:
    """I8: ACT/ACT ICMA full regular period equals 1/f exactly in Decimal."""
    ref_start = date(2024, 1, 15)
    months = 12 // freq
    end_month = 1 + months
    ref_end = date(2025, 1, 15) if end_month == 13 else date(2024, end_month, 15)
    tau = year_fraction(
        ref_start,
        ref_end,
        DayCountConvention.ACT_ACT_ICMA,
        frequency=freq,
        ref_start=ref_start,
        ref_end=ref_end,
    )
    assert tau == Decimal(1) / Decimal(freq)


def test_i8_act_act_icma_stubs_and_long_stub() -> None:
    """ACT/ACT ICMA short and long stubs sum over quasi-coupon reference periods."""
    # Short stub inside [2024-01-15, 2024-07-15] (182 days)
    tau_short = year_fraction(
        date(2024, 3, 1),
        date(2024, 7, 15),
        DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
        ref_start=date(2024, 1, 15),
        ref_end=date(2024, 7, 15),
    )
    assert tau_short == Decimal(136) / (Decimal(2) * Decimal(182))

    # Long first stub [2023-11-01, 2024-07-15] with quasi boundary 2024-01-15 and prev 2023-07-15
    tau_long = icma_year_fraction(
        start=date(2023, 11, 1),
        end=date(2024, 7, 15),
        frequency=2,
        quasi_dates=(date(2023, 7, 15), date(2024, 1, 15), date(2024, 7, 15)),
    )
    expected = Decimal(75) / (Decimal(2) * Decimal(184)) + Decimal(1) / Decimal(2)
    assert tau_long == expected

    # Published ISDA 2006 Sec 4.16(c) / ICMA Rule 251 examples:
    # 1. Short first stub: [2004-02-01, 2004-07-01] inside ref [2004-01-01, 2004-07-01] (182d)
    assert year_fraction(
        date(2004, 2, 1),
        date(2004, 7, 1),
        DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
        ref_start=date(2004, 1, 1),
        ref_end=date(2004, 7, 1),
    ) == Decimal(151) / (Decimal(2) * Decimal(182))

    # 2. Long first stub: [2003-02-01, 2004-01-01] with quasi dates 2003-01-01, 2003-07-01
    assert icma_year_fraction(
        start=date(2003, 2, 1),
        end=date(2004, 1, 1),
        frequency=2,
        quasi_dates=(date(2003, 1, 1), date(2003, 7, 1), date(2004, 1, 1)),
    ) == (Decimal(150) / (Decimal(2) * Decimal(181)) + Decimal(1) / Decimal(2))

    # 3. Short last stub: [2004-07-01, 2004-11-01] inside ref [2004-07-01, 2005-01-01] (184d)
    assert year_fraction(
        date(2004, 7, 1),
        date(2004, 11, 1),
        DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
        ref_start=date(2004, 7, 1),
        ref_end=date(2005, 1, 1),
    ) == Decimal(123) / (Decimal(2) * Decimal(184))


@pytest.mark.parametrize(
    ("start", "end", "expected_days"),
    [
        # Published SIA / Bond Basis / ISDA vectors (30/360 US)
        (date(2020, 2, 29), date(2020, 3, 31), 30),  # D1 last day Feb -> 30, then D2=31 -> 30
        (date(2019, 2, 28), date(2019, 3, 31), 30),  # D1 last day Feb -> 30, then D2=31 -> 30
        (date(2019, 2, 28), date(2020, 2, 29), 360),  # Both last day Feb -> D1=30, D2=30
        (date(2020, 1, 31), date(2020, 2, 29), 29),  # D1=31->30, D2=29 stays 29
        (date(2020, 1, 30), date(2020, 3, 31), 60),  # D1=30, D2=31->30
        (date(2020, 1, 29), date(2020, 3, 31), 62),  # D1=29, D2=31 stays 31
        (date(2023, 3, 31), date(2023, 4, 30), 30),  # D1=31->30, D2=30
        # Additional published Feb EOM & leap-year contrast vectors (ISDA / OpenGamma)
        (date(2007, 2, 28), date(2007, 3, 31), 30),  # 2007 non-leap Feb 28 EOM -> 30, D2=31 -> 30
        (date(2008, 2, 28), date(2008, 3, 31), 33),  # 2008 leap: Feb 28 is NOT EOM -> 30 + (31-28)
        (date(2008, 2, 29), date(2009, 2, 28), 360),  # Both Feb EOM -> 30, 30
        (date(2007, 2, 28), date(2007, 8, 31), 180),  # D1 Feb EOM -> 30, D2=31 -> 30
        (date(2008, 2, 29), date(2008, 8, 31), 180),  # D1 Feb EOM -> 30, D2=31 -> 30
        (date(2007, 1, 31), date(2007, 2, 28), 28),  # D1=31->30, D2=28 (D1 not Feb EOM)
    ],
)
def test_i8_thirty_360_us_published_vectors(
    start: date, end: date, expected_days: int
) -> None:
    """I8: 30/360 US (Bond Basis) matches published SIA vectors including Feb EOM."""
    tau = year_fraction(start, end, DayCountConvention.THIRTY_360_US)
    assert tau == Decimal(expected_days) / Decimal(360)


@pytest.mark.parametrize(
    ("start", "end", "expected_days"),
    [
        # Published Eurobond Basis vectors (30E/360 Eurobond)
        (date(2020, 2, 29), date(2020, 3, 31), 31),  # No Feb rule: D1=29, D2=31->30
        (date(2019, 2, 28), date(2019, 3, 31), 32),  # No Feb rule: D1=28, D2=31->30
        (date(2019, 2, 28), date(2020, 2, 29), 361),  # No Feb rule: 360 + (29 - 28)
        (date(2020, 1, 31), date(2020, 3, 31), 60),  # D1=31->30, D2=31->30
        (date(2020, 1, 29), date(2020, 3, 31), 61),  # D1=29, D2=31->30
        (date(2007, 2, 28), date(2007, 3, 31), 32),  # Contrast with 30/360 US (30)
        (date(2008, 2, 28), date(2008, 3, 31), 32),  # Contrast with 30/360 US (33)
        (date(2008, 2, 29), date(2009, 2, 28), 359),  # Contrast with 30/360 US (360)
        (date(2007, 2, 28), date(2007, 8, 31), 182),  # Contrast with 30/360 US (180)
    ],
)
def test_i8_thirty_e_360_eurobond_published_vectors(
    start: date, end: date, expected_days: int
) -> None:
    """I8: 30E/360 Eurobond matches published Eurobond vectors (no Feb rule)."""
    tau = year_fraction(start, end, DayCountConvention.THIRTY_E_360_EUROBOND)
    assert tau == Decimal(expected_days) / Decimal(360)


def test_daycount_zero_and_validation_errors() -> None:
    """Same date returns Decimal(0); inverted dates or missing ICMA args raise typed errors."""
    for conv in DayCountConvention:
        assert (
            year_fraction(
                date(2024, 5, 1),
                date(2024, 5, 1),
                conv,
                frequency=2,
                ref_start=date(2024, 1, 1),
                ref_end=date(2024, 7, 1),
            )
            == Decimal(0)
        )

    with pytest.raises(ValidationError):
        year_fraction(date(2024, 5, 2), date(2024, 5, 1), DayCountConvention.ACT_365F)

    with pytest.raises(ConventionError):
        year_fraction(date(2024, 1, 1), date(2024, 7, 1), DayCountConvention.ACT_ACT_ICMA)
