# SPDX-License-Identifier: MIT
"""pystat.special: Bessel functions J and Y of real order."""

import math

import pytest

import pystat as pyst

S = pyst.special


def test_half_integer_orders_are_elementary():
    for x in [0.1, 1.0, 7.5, 40.0, 300.0]:
        amplitude = math.sqrt(2 / (math.pi * x))
        assert S.bessel_j(0.5, x) == pytest.approx(amplitude * math.sin(x), abs=1e-15 * amplitude)
        assert S.bessel_j(-0.5, x) == pytest.approx(amplitude * math.cos(x), abs=1e-15 * amplitude)
        assert S.bessel_y(0.5, x) == pytest.approx(-amplitude * math.cos(x), abs=1e-15 * amplitude)


def test_wronskian_and_recurrences():
    for nu, x in [(0.3, 0.7), (2.6, 4.0), (12.2, 30.0), (0.1, 24.3), (40.0, 45.0), (7.5, 2000.0)]:
        j, j1 = S.bessel_j(nu, x), S.bessel_j(nu + 1, x)
        y, y1 = S.bessel_y(nu, x), S.bessel_y(nu + 1, x)
        # J_(nu+1) Y_nu - J_nu Y_(nu+1) = 2 / (pi x).
        assert j1 * y - j * y1 == pytest.approx(2 / (math.pi * x), rel=1e-13)
        # J_(nu-1) + J_(nu+1) = (2 nu / x) J_nu, compared on the scale of the modulus.
        scale = math.hypot(j, y)
        assert S.bessel_j(nu - 1, x) + j1 == pytest.approx(2 * nu / x * j, abs=1e-14 * scale)


def test_negative_orders_and_arguments():
    # Integer orders: J_-n = (-1)^n J_n, and J_n(-x) = (-1)^n J_n(x).
    assert S.bessel_j(-3.0, 2.5) == pytest.approx(-S.bessel_j(3.0, 2.5), rel=1e-15)
    assert S.bessel_y(-2.0, 2.5) == pytest.approx(S.bessel_y(2.0, 2.5), rel=1e-15)
    assert S.bessel_j(3.0, -2.5) == -S.bessel_j(3.0, 2.5)
    assert S.bessel_j(2.0, -2.5) == S.bessel_j(2.0, 2.5)
    assert math.isnan(S.bessel_y(2.0, -2.5)) and math.isnan(S.bessel_j(0.5, -1.0))
    # Fractional orders: J_-nu = cos(nu pi) J_nu - sin(nu pi) Y_nu.
    nu, x = 1.3, 3.7
    expected = math.cos(nu * math.pi) * S.bessel_j(nu, x) - math.sin(nu * math.pi) * S.bessel_y(
        nu, x
    )
    assert S.bessel_j(-nu, x) == pytest.approx(expected, rel=1e-14)


def test_zeros_and_special_arguments():
    # First zeros of J_0 and Y_0, to double precision.
    assert abs(S.bessel_j(0.0, 2.404825557695773)) < 1e-16
    assert abs(S.bessel_y(0.0, 0.8935769662791675)) < 1e-16
    assert S.bessel_j(0.0, 0.0) == 1.0 and S.bessel_j(2.5, 0.0) == 0.0
    assert S.bessel_y(1.0, 0.0) == -math.inf
    assert S.bessel_j(1.0, math.inf) == 0.0 and S.bessel_y(1.0, math.inf) == 0.0
    assert math.isnan(S.bessel_j(math.nan, 1.0)) and math.isnan(S.bessel_y(1.0, math.nan))
