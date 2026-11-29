# SPDX-License-Identifier: MIT
"""pystat.special.owens_t."""

import math

import pytest

import pystat as pyst

S = pyst.special


def q(x):
    return 0.5 * math.erfc(x / math.sqrt(2))


def test_special_values():
    assert S.owens_t(0.0, 1.0) == pytest.approx(0.125, rel=1e-16)
    assert S.owens_t(0.0, 3.0) == pytest.approx(math.atan(3.0) / (2 * math.pi), rel=1e-15)
    for h in [0.3, 2.0, 7.0]:
        # T(h, 1) = Q(h) (1 - Q(h)) / 2 and T(h, inf) = Q(h) / 2.
        assert S.owens_t(h, 1.0) == pytest.approx(q(h) * (1 - q(h)) / 2, rel=1e-14)
        assert S.owens_t(h, math.inf) == pytest.approx(q(h) / 2, rel=1e-14)
    assert S.owens_t(1.0, 0.0) == 0.0 and S.owens_t(math.inf, 2.0) == 0.0


def test_extreme_h():
    # Large h: the result underflows to zero instead of becoming nan.
    for a in [1e-300, 0.5, 1.0, 3.0]:
        assert S.owens_t(1e300, a) == 0.0 and S.owens_t(40.0, a) == 0.0
    # Tiny h: T(h, a) tends to atan(a) / (2 pi).
    for a in [1e-300, 0.5, 1.0]:
        assert S.owens_t(1e-320, a) == pytest.approx(math.atan(a) / (2 * math.pi), rel=1e-15)


def test_symmetries():
    assert S.owens_t(-1.3, 0.7) == S.owens_t(1.3, 0.7)
    assert S.owens_t(1.3, -0.7) == -S.owens_t(1.3, 0.7)
    # T(h, a) + T(ah, 1/a) = (Q(h) + Q(ah)) / 2 - Q(h) Q(ah) for a > 0, h >= 0.
    h, a = 0.8, 0.4
    lhs = S.owens_t(h, a) + S.owens_t(a * h, 1 / a)
    assert lhs == pytest.approx((q(h) + q(a * h)) / 2 - q(h) * q(a * h), rel=1e-14)
