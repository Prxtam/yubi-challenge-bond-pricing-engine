"""Shared pytest fixtures and deterministic Hypothesis profile."""

from __future__ import annotations

from hypothesis import HealthCheck, settings

# Register a deterministic CI profile per AGENTS.md and SPEC Section 4.
settings.register_profile(
    "deterministic",
    derandomize=True,
    max_examples=100,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile("deterministic")
