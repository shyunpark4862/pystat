# SPDX-License-Identifier: MIT
"""No reference leaks: a clean process exercises the bindings with leak reports enabled."""

import os
import subprocess
import sys

import pytest

SCRIPT = """
import warnings
import numpy as np
import pystat as pyst

x = pyst.arange(0, 12).reshape((3, 4))
y = x[1:, ::2].T
y.copy(); repr(y); x.item if False else None
z = pyst.asarray(np.arange(6.0))
memoryview(z).tolist()
with warnings.catch_warnings(record=True):
    warnings.simplefilter("always")
    pyst.array([1.5, 2.5]).astype(pyst.int32)
pyst.zeros(3); pyst.full((2,), 1j); pyst.linspace(0, 1, 5); pyst.eye(2)
try:
    pyst.array([[1], [2, 3]])
except ValueError:
    pass
"""


@pytest.mark.serial
@pytest.mark.skipif(
    os.environ.get("PYSTAT_BUILD") == "asan",
    reason="a child interpreter would not inherit the sanitizer preload",
)
def test_no_reference_leaks():
    env = dict(os.environ, PYSTAT_LEAK_WARNINGS="1")
    result = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "leaked" not in result.stderr, result.stderr
