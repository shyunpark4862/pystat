# SPDX-License-Identifier: MIT
"""pystat.special: the committed polynomial approximations match their specification."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.deep
def test_approximations_match_their_specification():
    # tools/approx.py regenerates every approx.inc from its approx.toml with ball arithmetic
    # (about two and a half minutes) and fails when a committed file differs.
    pytest.importorskip("flint")
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "approx.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
