# SPDX-License-Identifier: MIT
"""pystat.special: the gamma family at exact values, poles and special arguments."""

import math
from fractions import Fraction

import numpy as np
import pytest

import pystat as pyst
from pystat.warnings import AccuracyWarning

S = pyst.special


def test_gamma_is_exact_at_integers():
    for n in range(1, 24):
        assert S.gamma(float(n)) == float(math.factorial(n - 1))


def test_gamma_poles_and_signed_zero():
    assert S.gamma(0.0) == math.inf and S.gamma(-0.0) == -math.inf
    for n in [-1.0, -2.0, -100.0]:
        assert math.isnan(S.gamma(n))
    assert S.gamma(math.inf) == math.inf and math.isnan(S.gamma(-math.inf))
    assert S.gamma(172.0) == math.inf


def test_log_gamma_and_its_sign():
    assert S.log_gamma(1.0) == 0.0 and S.log_gamma(2.0) == 0.0
    assert S.log_gamma(0.0) == math.inf and S.log_gamma(-3.0) == math.inf
    with pyst.warnings.ignore(AccuracyWarning):
        sign, value = S.log_gamma(-2.5, return_sign=True)
    assert sign == -1.0 and value == pytest.approx(math.lgamma(-2.5), rel=1e-15)
    r = S.log_gamma(pyst.array([0.5, 3.0]), return_sign=True)
    assert isinstance(r, pyst.special.results.LogGamma)
    assert np.asarray(r.sign).tolist() == [1.0, 1.0]
    assert np.array_equal(
        np.asarray(r.log_abs_gamma), np.asarray(S.log_gamma(pyst.array([0.5, 3.0])))
    )
    # The order matches pyst.linalg.logdet: sign first, then the logarithm of the magnitude.
    assert S.log_gamma(-0.0, return_sign=True).sign == -1.0
    assert math.isnan(S.log_gamma(-4.0, return_sign=True).sign)
    sign_out, value_out = pyst.zeros(2), pyst.zeros(2)
    out = (sign_out, value_out)
    # A call with out returns that object.
    assert S.log_gamma(pyst.array([0.5, 3.0]), return_sign=True, out=out) is out
    assert np.asarray(sign_out).tolist() == [1.0, 1.0]
    with pytest.raises(TypeError, match="return_sign=True needs real x"):
        S.log_gamma(1j, return_sign=True)


def test_reciprocal_gamma_is_zero_at_the_poles():
    for n in [-1.0, -2.0, -50.0]:
        assert S.reciprocal_gamma(n) == 0.0
    assert S.reciprocal_gamma(math.inf) == 0.0
    assert S.reciprocal_gamma(4.0) == 1.0 / 6.0


def test_reciprocal_gamma_below_minus_170_is_finite_where_the_value_is():
    with pyst.warnings.ignore(AccuracyWarning):
        for x in [-170.25, -170.7, -170.99, -171.05]:
            # 1 / Gamma(x) = x / Gamma(x + 1).
            assert S.reciprocal_gamma(x) == pytest.approx(x * S.reciprocal_gamma(x + 1), rel=1e-14)
        # Next to a pole the value stays finite far beyond -171; elsewhere it overflows.
        near = S.reciprocal_gamma(-175.99999999999997)
        assert near == pytest.approx(5.6247447000447578e306, rel=1e-15)
        assert S.reciprocal_gamma(-171.5) == math.inf
        assert S.reciprocal_gamma(-175.0) == 0.0


def test_polygamma_special_values():
    euler = 0.5772156649015329
    assert S.polygamma(0, 1.0) == pytest.approx(-euler, rel=1e-16)
    assert S.polygamma(1, 1.0) == pytest.approx(math.pi**2 / 6, rel=1e-16)
    assert S.polygamma(0, 0.0) == -math.inf and S.polygamma(0, -0.0) == math.inf
    assert math.isnan(S.polygamma(0, -2.0)) and S.polygamma(1, -2.0) == math.inf
    assert math.isnan(S.polygamma(1.5, 2.0)) and math.isnan(S.polygamma(-1, 2.0))


def test_zeta_special_values():
    assert S.zeta(2.0) == pytest.approx(math.pi**2 / 6, rel=1e-16)
    assert S.zeta(0.0) == -0.5 and S.zeta(-1.0) == pytest.approx(-1 / 12, rel=1e-15)
    assert S.zeta(-2.0) == 0.0 and S.zeta(-10.0) == 0.0
    assert math.isnan(S.zeta(1.0)) and S.zeta(math.inf) == 1.0
    assert S.zeta(2.0, q=1.0) == S.zeta(2.0)
    assert S.zeta(2.0, q=2.0) == pytest.approx(math.pi**2 / 6 - 1, rel=1e-15)
    assert math.isnan(S.zeta(0.5, q=2.0)) and math.isnan(S.zeta(2.0, q=-1.0))


def test_pochhammer():
    assert S.pochhammer(3.0, 0.0) == 1.0 and S.pochhammer(3.0, 4.0) == 3 * 4 * 5 * 6
    assert S.pochhammer(-3.0, 2.0) == 6.0 and S.pochhammer(-3.0, 4.0) == 0.0
    assert S.pochhammer(-3.0, 0.5) == 0.0
    # Both at poles: the ratio of residues (outside the guaranteed domain, m < 0).
    with pyst.warnings.ignore(AccuracyWarning):
        assert S.pochhammer(-3.0, -2.0) == pytest.approx(1 / 20, rel=1e-15)


def test_beta_and_log_beta():
    assert S.beta(2.0, 3.0) == pytest.approx(1 / 12, rel=1e-16)
    assert S.log_beta(1.0, 1.0) == 0.0
    # log B(a, b) = log Gamma(b) - b log a - b (b - 1) / (2 a) + O(a^-2) for large a.
    big = S.log_beta(1e10, 2.5)
    assert big == pytest.approx(
        math.lgamma(2.5) - 2.5 * math.log(1e10) - 2.5 * 1.5 / 2e10, rel=1e-15
    )
    assert S.beta(math.inf, 2.0) == 0.0 and S.log_beta(math.inf, 2.0) == -math.inf


def test_binomial_is_exact_for_integers():
    for n in [0, 1, 5, 20, 60, 999]:
        for k in [0, 1, 2, n // 3, n // 2, n]:
            exact = math.comb(n, k)
            if exact < 2**53:
                assert S.binomial(float(n), float(k)) == float(exact)
    with pyst.warnings.ignore(AccuracyWarning):
        assert S.binomial(5.0, 7.0) == 0.0 and S.binomial(5.0, -1.0) == 0.0
    assert S.binomial(-3.0, 2.0) == 6.0 and S.binomial(-3.0, 3.0) == -10.0
    assert S.binomial(0.5, 2.0) == float(Fraction(1, 2) * Fraction(-1, 2) / 2)
