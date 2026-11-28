# SPDX-License-Identifier: MIT
"""pystat.special: the incomplete beta function and its inverse."""

import math

import numpy as np
import pytest

import pystat as pyst
from pystat.warnings import AccuracyWarning

S = pyst.special


def test_known_values():
    # I_x(1, b) = 1 - (1 - x)^b and I_x(a, 1) = x^a.
    for x in [1e-6, 0.3, 0.9]:
        assert S.beta_inc(1.0, 3.5, x) == pytest.approx(
            -math.expm1(3.5 * math.log1p(-x)), rel=1e-15
        )
        assert S.beta_inc(2.5, 1.0, x) == pytest.approx(x**2.5, rel=1e-15)
    # Symmetry: I_x(a, b) = 1 - I_(1-x)(b, a).
    assert S.beta_inc(2.0, 5.0, 0.25) == S.beta_inc(5.0, 2.0, 0.75, upper=True)


def test_limits_and_invalid_arguments():
    assert S.beta_inc(2.0, 3.0, 0.0) == 0.0 and S.beta_inc(2.0, 3.0, 1.0) == 1.0
    assert S.beta_inc(2.0, 3.0, 0.0, upper=True) == 1.0
    for args in [(0.0, 1.0, 0.5), (1.0, -1.0, 0.5), (1.0, 1.0, 1.5)]:
        assert math.isnan(S.beta_inc(*args))
    assert S.beta_inc_inv(2.0, 3.0, 0.0) == 0.0 and S.beta_inc_inv(2.0, 3.0, 1.0) == 1.0
    assert S.beta_inc_inv(2.0, 3.0, 0.0, upper=True) == 1.0


def test_lower_and_upper_are_complementary():
    a = pyst.array(np.repeat([0.05, 0.7, 3.0, 50.0, 1e4], 40).tolist())
    b = pyst.array(np.tile([0.3, 2.0, 40.0, 900.0], 50).tolist())
    x = pyst.array(np.tile(np.linspace(0.001, 0.999, 40), 5).tolist())
    with pyst.warnings.ignore(AccuracyWarning):
        lower = np.asarray(S.beta_inc(a, b, x))
        upper = np.asarray(S.beta_inc(a, b, x, upper=True))
    assert np.all(np.abs(lower + upper - 1) <= 4e-16)


def test_inverses_round_trip():
    for a, b in [(0.6, 0.8), (2.5, 3.5), (30.0, 4.0), (400.0, 900.0)]:
        for p in [1e-12, 0.01, 0.5, 0.97]:
            x = S.beta_inc_inv(a, b, p)
            assert S.beta_inc(a, b, x) == pytest.approx(p, rel=1e-9)
            y = S.beta_inc_inv(a, b, p, upper=True)
            assert S.beta_inc(a, b, y, upper=True) == pytest.approx(p, rel=1e-9)
