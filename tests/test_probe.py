# SPDX-License-Identifier: MIT
"""The probe kernel meets its contract on the committed reference set, and the tools run."""

import subprocess
import sys

import accuracy
import pytest

import pystat
import refs

ROOT = refs._cli.ROOT


def test_probe_meets_contract_on_reference_set():
    entry = next(e for e in refs.load_contracts(["probe"]) if e.name == "erf")
    assert refs.is_current(entry, sweep=False), "regenerate with tools/refs.py probe"
    (x,), reference = refs.load("probe", "erf")
    pairs = zip(x, reference, strict=True)
    worst = max(accuracy.ulp_error(pystat._core._probe_erf(v), r) for v, r in pairs)
    assert worst <= entry.table["tolerance_ulp"]


@pytest.mark.deep
@pytest.mark.serial
def test_golden_probe_unchanged():
    result = subprocess.run([sys.executable, "tools/golden.py", "check", "probe"], cwd=ROOT)
    assert result.returncode == 0
