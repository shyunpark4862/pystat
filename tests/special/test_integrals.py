# SPDX-License-Identifier: MIT
"""pystat.special: exponential, sine, cosine and Fresnel integrals and Lambert W."""

import math

import numpy as np
import pytest

import pystat as pyst

S = pyst.special


def test_exponential_integrals():
    assert S.ei(0.0) == -math.inf and S.ei(math.inf) == math.inf and S.ei(-math.inf) == 0.0
    assert S.ei(-2.0) == pytest.approx(-S.en(1, 2.0), rel=1e-16)
    assert S.en(0, 2.0) == pytest.approx(math.exp(-2.0) / 2.0, rel=1e-16)
    assert S.en(3, 0.0) == 0.5 and S.en(1, 0.0) == math.inf and S.en(4, math.inf) == 0.0
    # Recurrence n E_(n+1)(x) = exp(-x) - x E_n(x).
    for x in [0.3, 2.0, 15.0]:
        assert 3 * S.en(4, x) == pytest.approx(math.exp(-x) - x * S.en(3, x), rel=1e-14)
    for bad in [(1.5, 1.0), (-1.0, 1.0), (2.0, -1.0)]:
        assert math.isnan(S.en(*bad))


def test_sine_and_cosine_integrals():
    assert S.si(0.0) == 0.0 and S.si(-2.0) == -S.si(2.0)
    assert S.si(math.inf) == math.pi / 2 and S.ci(math.inf) == 0.0
    assert S.ci(0.0) == -math.inf and math.isnan(S.ci(-1.0))
    # Derivatives: Si'(x) = sin(x)/x, Ci'(x) = cos(x)/x.
    for x in [0.7, 3.0, 40.0]:
        h = 1e-6 * x
        assert (S.si(x + h) - S.si(x - h)) / (2 * h) == pytest.approx(math.sin(x) / x, abs=1e-8)
        assert (S.ci(x + h) - S.ci(x - h)) / (2 * h) == pytest.approx(math.cos(x) / x, abs=1e-8)


def test_fresnel():
    s, c = S.fresnel(0.0)
    assert s == 0.0 and c == 0.0
    assert S.fresnel(math.inf) == (0.5, 0.5) and S.fresnel(-math.inf) == (-0.5, -0.5)
    s, c = S.fresnel(pyst.array([-1.0, 1.0]))
    assert np.asarray(s).tolist()[0] == -np.asarray(s).tolist()[1]
    assert c.dtype == pyst.float64
    # Large arguments with an odd half square exercise the exact reduction of pi x^2 / 2.
    x = math.sqrt(2.0 * (2**52 + 1))
    s, c = S.fresnel(x)
    assert abs(s - 0.5) < 1e-7 and abs(c - 0.5) < 1e-7


def test_lambert_w():
    for x in [1e-12, 0.3, 1.0, 10.0, 1e100]:
        w = S.lambert_w(x)
        assert w * math.exp(w) == pytest.approx(x, rel=1e-14)
    for x in [-0.36, -0.2, -1e-5, -1e-200]:
        w = S.lambert_w(x, branch=-1)
        assert w < -1 and w * math.exp(w) == pytest.approx(x, rel=1e-13)
    assert S.lambert_w(0.0) == 0.0 and S.lambert_w(0.0, branch=-1) == -math.inf
    assert math.isnan(S.lambert_w(-0.5)) and math.isnan(S.lambert_w(0.5, branch=-1))
    with pytest.raises(ValueError, match="branch"):
        S.lambert_w(1.0, branch=1)
