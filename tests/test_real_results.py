"""The committed real-model results are internally consistent (skipped until they exist)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "experiments" / "real"
ANALYSES = sorted((REAL / "results").glob("*/r*/analysis.json"))
GATE_PAIRS = {"code__maths", "medicine__science", "summary__translation", "finance__safety", "reading__sql"}


@pytest.mark.skipif(not ANALYSES, reason="no real-model results committed yet")
def test_results_page_is_generated_from_the_json() -> None:
    out = subprocess.run(
        [sys.executable, str(REAL / "results_md.py"), "--check"], capture_output=True, text=True, check=False
    )
    assert out.returncode == 0, out.stdout + out.stderr


def test_paper_numbers_are_generated_from_the_json() -> None:
    out = subprocess.run(
        [sys.executable, str(REAL / "paper" / "build.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stdout + out.stderr


@pytest.mark.skipif(not ANALYSES, reason="no real-model results committed yet")
@pytest.mark.parametrize("path", ANALYSES, ids=lambda p: f"{p.parent.parent.name}-{p.parent.name}")
def test_verdict_follows_the_fixed_rule(path: Path) -> None:
    an = json.loads(path.read_text())
    ct = an["scores"]["crosstalk"]
    diff_lo = an["crosstalk_minus_size"]["ci95"][0]
    expected = "GO" if ct["mean"] >= 0.5 and diff_lo > 0 else "STOP"
    assert an["verdict"] == expected
    assert ct["ci95"][0] <= ct["mean"] <= ct["ci95"][1]
    if path.parent.parent.name == "1b" and path.parent.name == "r16":
        assert set(an["pairs"]) >= GATE_PAIRS, "the go/stop pairs were fixed in the README before results"


@pytest.mark.parametrize("path", sorted((REAL / "results").glob("*/r*/reliability.json")), ids=str)
def test_reliability_verdict_follows_the_fixed_rule(path: Path) -> None:
    r = json.loads(path.read_text())
    if r["mean"]["reliability_256"] < 0.2:
        expected = "INCONCLUSIVE"
    else:
        expected = "NOISE HID IT" if r["mean"]["corrected"] >= 0.5 else "SCORE FAILS"
    assert r["verdict"] == expected
    assert set(r["pairs"]) == GATE_PAIRS
