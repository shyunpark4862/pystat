# SPDX-License-Identifier: MIT
"""pystat.special: Airy functions Ai and Bi and their derivatives."""

import math

import pytest

import pystat as pyst
from pystat.warnings import AccuracyWarning

S = pyst.special


def test_values_at_zero():
    ai0 = 1 / (3 ** (2 / 3) * math.gamma(2 / 3))
    slope = 1 / (3 ** (1 / 3) * math.gamma(1 / 3))
    assert S.airy_ai(0.0) == pytest.approx(ai0, rel=1e-15)
    assert S.airy_ai(0.0, derivative=True) == pytest.approx(-slope, rel=1e-15)
    assert S.airy_bi(0.0) == pytest.approx(math.sqrt(3) * ai0, rel=1e-15)
    assert S.airy_bi(0.0, derivative=True) == pytest.approx(math.sqrt(3) * slope, rel=1e-15)


@pytest.mark.parametrize("x", [-300.0, -40.0, -7.3, -2.0, -1.0, 0.5, 2.0, 2.0000001, 6.0, 30.0])
def test_wronskian(x):
    # Ai Bi' - Ai' Bi = 1 / pi on both sides of every algorithm boundary.
    ai, aip = S.airy_ai(x), S.airy_ai(x, derivative=True)
    bi, bip = S.airy_bi(x), S.airy_bi(x, derivative=True)
    assert ai * bip - aip * bi == pytest.approx(1 / math.pi, rel=1e-14)


def test_zeros_and_limits():
    # First zeros of Ai and Bi.
    assert abs(S.airy_ai(-2.338107410459767)) < 1e-16
    assert abs(S.airy_bi(-1.173713222709128)) < 1e-16
    assert S.airy_ai(math.inf) == 0.0 and S.airy_bi(math.inf) == math.inf
    assert S.airy_ai(-math.inf) == 0.0 and math.isnan(S.airy_ai(-math.inf, derivative=True))
    assert math.isnan(S.airy_bi(math.nan))
    # Ai decays like exp(-2/3 x^(3/2)) without losing relative accuracy.
    assert S.airy_ai(90.0) == pytest.approx(
        math.exp(-2 / 3 * 90.0**1.5) / (2 * math.sqrt(math.pi) * 90.0**0.25), rel=1e-3
    )


def test_far_arguments():
    with pyst.warnings.ignore(AccuracyWarning):
        # The exponential factor over- or underflows; it never meets a 0 or inf as inf * 0.
        assert S.airy_ai(1e30) == 0.0 and S.airy_ai(1e30, derivative=True) == 0.0
        assert S.airy_bi(1e30) == math.inf and S.airy_bi(1e30, derivative=True) == math.inf
        # Far left the phase is reduced exactly while the double-double zeta allows it
        # (reference by Arb), and nan once it does not: never a value beyond the envelope.
        assert abs(S.airy_ai(-1e9) - -0.0013987219649165895) < 1e-17
        assert math.isnan(S.airy_ai(-1e30)) and math.isnan(S.airy_bi(-1e30, derivative=True))


def test_arrays_and_float32():
    x = pyst.linspace(-10.0, 10.0, 21)
    ai = S.airy_ai(x)
    assert ai.dtype == pyst.float64 and ai.shape == (21,)
    assert ai[5] == S.airy_ai(-5.0)
    f = S.airy_bi(x.astype(pyst.float32), derivative=True)
    assert f.dtype == pyst.float32 and f[15] == pytest.approx(
        S.airy_bi(5.0, derivative=True), rel=1e-7
    )
