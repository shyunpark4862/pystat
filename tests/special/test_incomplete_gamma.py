# SPDX-License-Identifier: MIT
"""pystat.special: the incomplete gamma functions and their inverses."""

import math

import numpy as np
import pytest

import pystat as pyst
from pystat.warnings import AccuracyWarning

S = pyst.special


def test_known_values():
    # P(1, x) = 1 - exp(-x) and P(1/2, x) = erf(sqrt(x)).
    for x in [1e-8, 0.3, 2.0, 40.0]:
        assert S.gamma_inc(1.0, x) == pytest.approx(-math.expm1(-x), rel=1e-15)
        assert S.gamma_inc(1.0, x, upper=True) == pytest.approx(math.exp(-x), rel=1e-15)
        assert S.gamma_inc(0.5, x) == pytest.approx(math.erf(math.sqrt(x)), rel=1e-15)
    # Deep upper tail: Q(1, 600) = exp(-600).
    assert S.gamma_inc(1.0, 600.0, upper=True) == pytest.approx(math.exp(-600.0), rel=1e-14)


def test_limits_and_invalid_arguments():
    assert S.gamma_inc(2.0, 0.0) == 0.0 and S.gamma_inc(2.0, 0.0, upper=True) == 1.0
    assert S.gamma_inc(2.0, math.inf) == 1.0 and S.gamma_inc(2.0, math.inf, upper=True) == 0.0
    for a, x in [(0.0, 1.0), (-1.0, 1.0), (1.0, -1.0)]:
        assert math.isnan(S.gamma_inc(a, x))
    assert S.gamma_inc_inv(2.0, 0.0) == 0.0 and S.gamma_inc_inv(2.0, 1.0) == math.inf
    assert S.gamma_inc_inv(2.0, 0.0, upper=True) == math.inf
    assert math.isnan(S.gamma_inc_inv(2.0, 1.5)) and math.isnan(S.gamma_inc_inv(-1.0, 0.5))


def test_p_and_q_are_complementary():
    a = pyst.array(np.repeat([0.05, 0.7, 3.0, 50.0, 1e4], 50).tolist())
    x = pyst.array(np.tile(np.geomspace(1e-3, 2e4, 50), 5).tolist())
    with pyst.warnings.ignore(AccuracyWarning):
        p = np.asarray(S.gamma_inc(a, x))
        q = np.asarray(S.gamma_inc(a, x, upper=True))
    assert np.all(np.abs(p + q - 1) <= 4e-16)


def test_inverses_round_trip():
    for a in [0.6, 2.5, 30.0, 4000.0]:
        # For a < 1 tiny p puts x below the smallest float64.
        for p in [1e-250, 1e-20, 0.01, 0.5, 0.97] if a >= 1 else [0.01, 0.5, 0.97]:
            x = S.gamma_inc_inv(a, p)
            assert S.gamma_inc(a, x) == pytest.approx(p, rel=1e-12)
            y = S.gamma_inc_inv(a, p, upper=True)
            assert S.gamma_inc(a, y, upper=True) == pytest.approx(p, rel=1e-12)


def test_inverse_arrays_broadcast():
    x = S.gamma_inc_inv(pyst.array([[1.0], [5.0]]), pyst.array([0.1, 0.5, 0.9]))
    assert x.shape == (2, 3)
