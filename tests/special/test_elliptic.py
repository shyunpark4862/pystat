# SPDX-License-Identifier: MIT
"""pystat.special: Carlson's integrals, Legendre's elliptic integrals and Jacobi's functions."""

import math

import numpy as np
import pytest

import pystat as pyst
from pystat.warnings import AccuracyWarning

S = pyst.special


def test_carlson_identities():
    # R_F(x, x, x) = x^-1/2, R_D(x, x, x) = x^-3/2, R_J(x, y, z, z) = R_D(x, y, z).
    assert S.carlson_rf(4.0, 4.0, 4.0) == 0.5
    assert S.carlson_rd(4.0, 4.0, 4.0) == pytest.approx(0.125, rel=1e-15)
    assert S.carlson_rj(1.0, 2.0, 3.0, 3.0) == pytest.approx(S.carlson_rd(1.0, 2.0, 3.0), rel=4e-16)
    with pyst.warnings.ignore(AccuracyWarning):
        assert S.carlson_rg(0.0, 0.0, 4.0) == 1.0
    # Symmetry and homogeneity.
    assert S.carlson_rf(1.0, 2.0, 3.0) == pytest.approx(S.carlson_rf(3.0, 1.0, 2.0), rel=4e-16)
    assert S.carlson_rf(4.0, 8.0, 12.0) == pytest.approx(S.carlson_rf(1.0, 2.0, 3.0) / 2, rel=4e-16)
    assert S.carlson_rf(0.0, 0.0, 1.0) == math.inf and math.isnan(S.carlson_rf(-1.0, 1.0, 1.0))


def test_complete_integrals():
    assert S.elliptic_k(0.0) == pytest.approx(math.pi / 2, rel=1e-16)
    assert S.elliptic_e(0.0) == pytest.approx(math.pi / 2, rel=1e-16)
    assert S.elliptic_k(1.0) == math.inf and S.elliptic_e(1.0) == 1.0
    assert math.isnan(S.elliptic_k(1.5)) and math.isnan(S.elliptic_e(2.0))
    # Legendre's relation: E K' + E' K - K K' = pi / 2.
    m = 0.3
    k, kp, e, ep = S.elliptic_k(m), S.elliptic_k(1 - m), S.elliptic_e(m), S.elliptic_e(1 - m)
    assert e * kp + ep * k - k * kp == pytest.approx(math.pi / 2, rel=1e-15)
    assert S.elliptic_pi(0.0, 0.4) == pytest.approx(S.elliptic_k(0.4), rel=1e-15)


def test_incomplete_integrals():
    m = 0.6
    assert S.elliptic_k(m, phi=math.pi / 2) == pytest.approx(S.elliptic_k(m), rel=1e-15)
    assert S.elliptic_e(m, phi=math.pi / 2) == pytest.approx(S.elliptic_e(m), rel=1e-15)
    assert S.elliptic_k(m, phi=0.0) == 0.0 and S.elliptic_e(m, phi=-1.0) == -S.elliptic_e(
        m, phi=1.0
    )
    # Quasi-periodicity: F(phi + pi | m) = F(phi | m) + 2 K(m).
    assert S.elliptic_k(m, phi=1.0 + math.pi) == pytest.approx(
        S.elliptic_k(m, phi=1.0) + 2 * S.elliptic_k(m), rel=1e-14
    )
    assert S.elliptic_pi(0.0, m, phi=1.2) == pytest.approx(S.elliptic_k(m, phi=1.2), rel=1e-15)


def test_jacobi_identities():
    u = pyst.array(np.linspace(-30, 30, 101).tolist())
    for m in [0.0, 0.2, 0.9, 1.0, -0.5, 2.5]:
        with pyst.warnings.ignore(AccuracyWarning):
            sn, cn, dn = (np.asarray(v) for v in S.jacobi_elliptic(u, m))
        assert np.allclose(sn**2 + cn**2, 1, atol=1e-14)
        assert np.allclose(dn**2 + m * sn**2, 1, atol=1e-13)
    # m = 0 gives sine and cosine, m = 1 hyperbolic functions.
    assert S.jacobi_elliptic(0.7, 0.0) == (math.sin(0.7), math.cos(0.7), 1.0)
    with pyst.warnings.ignore(AccuracyWarning):
        sn, cn, dn = S.jacobi_elliptic(0.7, 1.0)
    assert sn == pytest.approx(math.tanh(0.7)) and cn == pytest.approx(1 / math.cosh(0.7))
    # Inverse relation: sn(F(phi | m) | m) = sin(phi).
    m, phi = 0.4, 0.9
    assert S.jacobi_elliptic(S.elliptic_k(m, phi=phi), m)[0] == pytest.approx(
        math.sin(phi), rel=1e-15
    )
