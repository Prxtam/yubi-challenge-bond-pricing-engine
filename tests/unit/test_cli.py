"""CLI behaviour: exit codes, self-verifying output, and typed-error handling."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bondengine.cli import main

DATA = Path(__file__).resolve().parents[2] / "data"


def test_price_command_prices_every_sample_bond_and_all_checks_pass(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["price"]) == 0
    out = capsys.readouterr().out
    for bond_id in ("CORP-A-5Y-SEMI", "ZERO-3Y", "QTR-LONG-FIRST-STUB", "PRICE-GIVEN-7Y"):
        assert bond_id in out
    assert "FAIL" not in out and out.count("[PASS]") >= 6 * 3


def test_price_command_with_holiday_calendar(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["price", "--holidays", str(DATA / "holidays_in.json")]) == 0
    assert "IN-SAMPLE" in capsys.readouterr().out


def test_elasticity_command_on_sample_data(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["elasticity", "--unit-cost", "40"]) == 0
    out = capsys.readouterr().out
    assert "status" in out and "ok" in out and "elasticity" in out


def test_bad_input_returns_exit_code_2_with_a_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"issue_date": "2024-01-15"}]), encoding="utf-8")
    assert main(["price", "--bonds", str(bad)]) == 2
    assert "error" in capsys.readouterr().err.lower()
    assert main(["elasticity", "--csv", str(tmp_path / "nope.csv")]) == 2


def test_demo_runs_end_to_end_and_self_verifies(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["demo", "--skip-bench", "--portfolio", "150"]) == 0
    out = capsys.readouterr().out
    assert "FAIL" not in out
    for marker in ("1/4", "2/4", "3/4", "4/4", "ALL CHECKS PASSED"):
        assert marker in out
