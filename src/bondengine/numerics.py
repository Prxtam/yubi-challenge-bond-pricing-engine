"""Central high-precision Decimal context and output-boundary rounding helpers.

All reference pricing, schedule, day-count, and solver entry points execute
inside `decimal_context()` (precision=50, ROUND_HALF_EVEN) so results are
completely independent of the caller's global decimal context (SPEC Section 4,
D-009, D-012).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext

from bondengine.exceptions import ValidationError

DECIMAL_PRECISION = 50
DEFAULT_PRICE_DP = 6
DEFAULT_YIELD_DP = 8


@contextmanager
def decimal_context() -> Iterator[Context]:
    """Provide an isolated 50-digit ROUND_HALF_EVEN Decimal context."""
    with localcontext(Context(prec=DECIMAL_PRECISION, rounding=ROUND_HALF_EVEN)) as ctx:
        yield ctx


def round_decimal(value: Decimal, dp: int) -> Decimal:
    """Round a Decimal to `dp` decimal places using ROUND_HALF_EVEN (output boundary only)."""
    if isinstance(dp, bool) or not isinstance(dp, int) or dp < 0:
        raise ValidationError(f"Decimal places must be a non-negative int, got {dp!r}")
    if not value.is_finite():
        raise ValidationError(f"Cannot round non-finite Decimal: {value!r}")
    quantum = Decimal(1) if dp == 0 else Decimal(1).scaleb(-dp)
    with decimal_context():
        return value.quantize(quantum, rounding=ROUND_HALF_EVEN)
