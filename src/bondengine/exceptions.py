"""Typed exception hierarchy for Bond Pricing Engine.

All invalid inputs, unsupported conventions, calendar errors, and numerical
convergence issues raise explicit subclasses of BondEngineError rather than
returning NaN, inf, or silent fallbacks (SPEC Section 7, I12).
"""

from __future__ import annotations


class BondEngineError(Exception):
    """Base exception for all Bond Pricing Engine errors."""


class ValidationError(BondEngineError):
    """Raised when input parameters violate domain or structural constraints."""


class CalendarError(ValidationError):
    """Raised when holiday data or business-day calendar inputs are invalid."""


class ConventionError(ValidationError):
    """Raised when a financial convention or required convention argument is invalid."""


class CurveError(ValidationError):
    """Raised when yield curve inputs, valuation date, or tenor queries are invalid."""


class NumericalError(BondEngineError):
    """Raised when a numerical solver or calculation fails to converge or hits domain bounds."""
