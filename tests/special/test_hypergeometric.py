# SPDX-License-Identifier: MIT
"""pystat.special: hypergeometric functions."""

import math

import pytest

import pystat as pyst
from pystat.warnings import AccuracyWarning

S = pyst.special


def test_hyp1f1_elementary_cases():
    for x in [-40.0, -1.5, 0.3, 7.0, 300.0]:
        with pyst.warnings.ignore(AccuracyWarning):  # a = b lies on the edge of the boxes
            assert S.hyp1f1(2.5, 2.5, x) == pytest.approx(math.exp(x), rel=1e-15)
        assert S.hyp1f1(1.0, 2.0, x) == pytest.approx(math.expm1(x) / x, rel=1e-15)
    for x in [0.1, 1.0, 4.0]:
        # 1F1(1/2; 3/2; -x^2) = sqrt(pi) erf(x) / (2x).
        assert S.hyp1f1(0.5, 1.5, -x * x) == pytest.approx(
            math.sqrt(math.pi) * math.erf(x) / (2 * x), rel=1e-15
        )
    # A Laguerre polynomial: 1F1(-2; 1; x) = 1 - 2x + x^2 / 2, with zeros for x > 0.
    with pyst.warnings.ignore(AccuracyWarning):
        assert S.hyp1f1(-2.0, 1.0, 3.0) == pytest.approx(1 - 6 + 4.5, rel=1e-15)


@pytest.mark.parametrize("a, b, x", [(0.7, 2.3, 5.0), (-0.5, 4.0, -60.0), (12.0, 30.5, -200.0)])
def test_hyp1f1_kummer_and_contiguous_relations(a, b, x):
    m = S.hyp1f1(a, b, x)
    with pyst.warnings.ignore(AccuracyWarning):
        # The transformed arguments need not lie in the guaranteed domain.
        assert m == pytest.approx(math.exp(x) * S.hyp1f1(b - a, b, -x), rel=1e-13)
        # b (b - 1) M(b - 1) + b (1 - b - x) M(b) + x (b - a) M(b + 1) = 0.
        terms = [
            b * (b - 1) * S.hyp1f1(a, b - 1, x),
            b * (1 - b - x) * m,
            x * (b - a) * S.hyp1f1(a, b + 1, x),
        ]
    assert abs(sum(terms)) < 1e-12 * max(abs(t) for t in terms)


def test_hyp1f1_large_negative_argument():
    # 1F1(a; b; x) ~ Gamma(b) / Gamma(b - a) |x|^-a as x -> -inf.
    a, b, x = -0.5, 1.5, -1e6
    expected = math.gamma(b) / math.gamma(b - a) * (-x) ** -a
    assert S.hyp1f1(a, b, x) == pytest.approx(expected * (1 + a * (1 + a - b) / -x), rel=1e-12)


def test_hyp1f1_special_arguments():
    with pyst.warnings.ignore(AccuracyWarning):
        assert S.hyp1f1(-1.0, -2.0, 3.0) == pytest.approx(1 + 1.5, rel=1e-15)
        assert S.hyp1f1(-3.0, 1.0, math.inf) == -math.inf
    assert S.hyp1f1(3.0, 2.0, 0.0) == 1.0 and S.hyp1f1(0.0, 2.0, 5.0) == 1.0
    # Poles of b, unless the series stops first.
    assert math.isnan(S.hyp1f1(1.5, -2.0, 1.0))
    assert S.hyp1f1(1.0, 2.0, math.inf) == math.inf
    assert S.hyp1f1(1.0, 2.0, -math.inf) == 0.0
    assert S.hyp1f1(-3.0, 1.0, -math.inf) == math.inf
    assert math.isnan(S.hyp1f1(math.nan, 1.0, 1.0))


def test_hyp2f1_elementary_cases():
    for x in [-20.0, -0.7, 0.2, 0.9]:
        # 2F1(1, 1; 2; x) = -log(1 - x) / x.
        assert S.hyp2f1(1.0, 1.0, 2.0, x) == pytest.approx(-math.log1p(-x) / x, rel=1e-15)
        # 2F1(a, b; b; x) = (1 - x)^-a.
        assert S.hyp2f1(1.5, 2.0, 2.0, x) == pytest.approx((1 - x) ** -1.5, rel=1e-14)
    for x in [0.1, 0.6, 0.95]:
        # 2F1(1/2, 1/2; 3/2; x^2) = asin(x) / x.
        assert S.hyp2f1(0.5, 0.5, 1.5, x * x) == pytest.approx(math.asin(x) / x, rel=1e-15)


def test_hyp2f1_incomplete_beta():
    # I_x(a, b) = x^a (1 - x)^b / (a B(a, b)) 2F1(a + b, 1; a + 1; x).
    a, b, x = 2.5, 40.0, 0.3
    value = x**a * (1 - x) ** b / (a * S.beta(a, b)) * S.hyp2f1(a + b, 1.0, a + 1.0, x)
    assert value == pytest.approx(S.beta_inc(a, b, x), rel=1e-13)
    # The same through Euler's form with the negative parameter 1 - b.
    value = x**a / (a * S.beta(a, b)) * S.hyp2f1(a, 1.0 - b, a + 1.0, x)
    assert value == pytest.approx(S.beta_inc(a, b, x), rel=1e-13)


def test_hyp2f1_special_arguments():
    assert S.hyp2f1(0.5, 1.5, 2.0, 0.0) == 1.0
    with pyst.warnings.ignore(AccuracyWarning):
        # Polynomials for non-positive integer a or b, at any x.
        assert S.hyp2f1(-2.0, 1.0, 1.0, 3.0) == pytest.approx(1 - 6 + 9, rel=1e-15)
        assert S.hyp2f1(-1.0, 2.0, -2.0, 0.5) == pytest.approx(1 + 0.5, rel=1e-15)
        assert S.hyp2f1(1.0, 1.0, 2.0, 1.0) == math.inf
    assert math.isnan(S.hyp2f1(0.5, 0.5, -1.0, 0.3))
    assert math.isnan(S.hyp2f1(0.5, 0.5, 1.5, 1.5))
    assert S.hyp2f1(0.5, 0.5, 1.5, -math.inf) == 0.0
