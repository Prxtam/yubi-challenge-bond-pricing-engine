"""Shared pytest fixtures and deterministic Hypothesis profile."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from hypothesis import HealthCheck, settings

from bondengine.conventions.daycount import decimal_context

# Register a deterministic CI profile per AGENTS.md and SPEC Section 4.
settings.register_profile(
    "deterministic",
    derandomize=True,
    max_examples=100,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile("deterministic")


@pytest.fixture(autouse=True)
def _high_precision_decimal_context() -> Iterator[None]:
    """Ensure caller-side Decimal expressions in tests also run at >=40 dp (SPEC Section 4)."""
    with decimal_context():
        yield
