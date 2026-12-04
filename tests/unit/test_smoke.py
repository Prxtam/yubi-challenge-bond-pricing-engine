"""Skeleton smoke tests verifying package import and environment invariants."""

from __future__ import annotations

import sys

import bondengine


def test_package_import_and_python_version() -> None:
    """Verify bondengine imports cleanly under Python 3.12+."""
    assert bondengine.__version__ == "0.1.0"
    assert sys.version_info[:2] == (3, 12)
