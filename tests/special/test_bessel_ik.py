# SPDX-License-Identifier: MIT
"""pystat.special: modified Bessel functions I and K of real order."""

import math

import pytest

import pystat as pyst

S = pyst.special


def test_half_integer_orders_are_elementary():
    for x in [0.1, 1.0, 7.5, 40.0]:
        assert S.bessel_i(0.5, x) == pytest.approx(
            math.sqrt(2 / (math.pi * x)) * math.sinh(x), rel=1e-15
        )
        assert S.bessel_i(-0.5, x) == pytest.approx(
            math.sqrt(2 / (math.pi * x)) * math.cosh(x), rel=1e-15
        )
        assert S.bessel_k(0.5, x) == pytest.approx(
            math.sqrt(math.pi / (2 * x)) * math.exp(-x), rel=1e-15
        )


def test_wronskian_and_recurrences():
    for nu, x in [(0.3, 0.7), (2.6, 4.0), (12.2, 30.0), (40.0, 45.0)]:
        i, i1 = S.bessel_i(nu, x), S.bessel_i(nu + 1, x)
        k, k1 = S.bessel_k(nu, x), S.bessel_k(nu + 1, x)
        # I_nu K_(nu+1) + I_(nu+1) K_nu = 1 / x.
        assert i * k1 + i1 * k == pytest.approx(1 / x, rel=1e-14)
        # K_(nu+1) = K_(nu-1) + (2 nu / x) K_nu.
        assert k1 == pytest.approx(S.bessel_k(nu - 1, x) + 2 * nu / x * k, rel=1e-14)


def test_scaling_and_logarithms():
    assert S.bessel_i(1.5, 300.0, scaled=True) == pytest.approx(
        S.bessel_i(1.5, 300.0) * math.exp(-300.0), rel=1e-14
    )
    assert S.bessel_k(2.0, 600.0, scaled=True) == pytest.approx(
        S.bessel_k(2.0, 600.0) * math.exp(600.0), rel=1e-14
    )
    # Logarithms stay finite where the values overflow.
    assert math.isinf(S.bessel_i(500.0, 1e5)) and math.isfinite(S.bessel_i(500.0, 1e5, log=True))
    assert S.bessel_k(3000.0, 0.5, log=True) == pytest.approx(
        math.lgamma(3000.0) + 3000 * math.log(4.0) - math.log(2.0), rel=1e-6
    )
    assert S.bessel_i(2.0, 5.0, scaled=True, log=True) == pytest.approx(
        math.log(S.bessel_i(2.0, 5.0)) - 5.0, rel=1e-15
    )


def test_special_arguments():
    assert S.bessel_i(0.0, 0.0) == 1.0 and S.bessel_i(2.0, 0.0) == 0.0
    assert S.bessel_i(3.0, -2.0) == -S.bessel_i(3.0, 2.0)
    assert S.bessel_i(2.0, -2.0) == S.bessel_i(2.0, 2.0)
    assert math.isnan(S.bessel_i(0.5, -1.0)) and math.isnan(S.bessel_k(1.0, -1.0))
    assert S.bessel_i(-3.0, 1.7) == pytest.approx(S.bessel_i(3.0, 1.7), rel=1e-15)
    assert S.bessel_k(-2.4, 1.7) == S.bessel_k(2.4, 1.7)
    assert S.bessel_k(1.0, 0.0) == math.inf and S.bessel_k(1.0, math.inf) == 0.0
