# SPDX-License-Identifier: MIT
"""pystat.special: gamma, log_gamma, erf and erfc of complex argument."""

import cmath
import math

import pytest

import pystat as pyst
from pystat.warnings import AccuracyWarning

S = pyst.special


def close(a, b, rel=1e-14):
    return abs(a - b) <= rel * abs(b)


@pytest.mark.parametrize("z", [0.3 + 0.4j, 2.5 - 1.5j, -3.7 + 0.2j, 12.0 + 30.0j, -0.5 + 8.0j])
def test_gamma_recurrence_and_reflection(z):
    g = S.gamma(z)
    assert close(S.gamma(z + 1), z * g)
    # Gamma(z) Gamma(1 - z) = pi / sin(pi z).
    assert close(g * S.gamma(1 - z), cmath.pi / cmath.sin(cmath.pi * z), 1e-13)
    assert S.gamma(z.conjugate()) == g.conjugate()
    assert close(cmath.exp(S.log_gamma(z)), g, 1e-13)


def test_log_gamma_principal_branch():
    # The principal branch satisfies log Gamma(z + 1) = log Gamma(z) + log z exactly, with no
    # multiple of 2 pi i, and is continuous across the real axis for Re z > 0.
    for z in [-7.3 + 0.5j, -2.2 - 3.0j, 0.4 + 60.0j, 30.0 - 1e3j]:
        assert close(S.log_gamma(z + 1), S.log_gamma(z) + cmath.log(z), 1e-13)
    assert S.log_gamma(complex(2.5, 0.0)) == complex(S.log_gamma(2.5), 0.0)
    # On the cut x < 0 the value is the limit from above: log |Gamma(x)| + i pi floor(x).
    v = S.log_gamma(complex(-2.5, 0.0))
    with pyst.warnings.ignore(AccuracyWarning):  # the real function guarantees x > 0 only
        assert v.real == S.log_gamma(-2.5)
    assert v.imag == pytest.approx(-3 * math.pi, rel=1e-15)
    assert S.log_gamma(complex(-2.5, -0.0)).imag == pytest.approx(3 * math.pi, rel=1e-15)
    with pytest.raises(TypeError):
        S.log_gamma(1 + 1j, return_sign=True)


def test_error_functions():
    for z in [0.2 + 0.1j, 1.5 - 2.0j, 4.0 + 1.0j, -3.0 + 2.5j, 9.0 + 9.5j]:
        assert close(S.erf(z) + S.erfc(z), 1.0, 1e-15) or abs(S.erf(z) + S.erfc(z) - 1) < 1e-15
        assert S.erf(-z) == -S.erf(z)
        assert close(S.erfc(z, scaled=True), cmath.exp(z * z) * S.erfc(z), 1e-13)
    # erf(i y) = 2i / sqrt(pi) exp(y^2) dawson(y).
    for y in [0.5, 3.0, 10.0]:
        expected = 2 / math.sqrt(math.pi) * math.exp(y * y) * S.dawson(y)
        assert close(S.erf(complex(0.0, y)).imag, expected)
    # The Faddeeva function w(z) = erfc(-iz, scaled=True): w(0) = 1 and |w(x)| on the real axis.
    assert S.erfc(0j, scaled=True) == 1
    assert close(S.erfc(-1j * 2.0, scaled=True).real, math.exp(-4.0))


def test_far_arguments():
    with pyst.warnings.ignore(AccuracyWarning):
        assert S.erf(1e12 + 1j) == 1 and S.erfc(1e12 + 1j) == 0
        # exp(-z^2) overflows with a known phase, and stays a unit phase on the diagonal.
        w = S.erf(1 + 1e12j)
        assert math.isinf(w.real) and math.isinf(w.imag)
        z = complex(1e8, 1e8)
        assert close(S.erfc(z), cmath.exp(-z * z) / (z * math.sqrt(math.pi)), 1e-13)
        assert abs(S.erf(complex(1e12, 1e12)) - 1) < 1e-12
        g = S.gamma(1e50 + 1j)
        assert math.isinf(g.real) and math.isinf(g.imag)


def test_dtypes_and_real_axis():
    x = pyst.array([0.5 + 1j, -2.0 + 0.5j, 3.0 + 0j])
    assert S.gamma(x).dtype == pyst.complex128
    f = S.erf(x.astype(pyst.complex64))
    assert f.dtype == pyst.complex64
    assert abs(complex(f[0]) - S.erf(0.5 + 1j)) < 1e-6
    assert S.gamma(complex(5.0, 0.0)) == complex(24.0, 0.0)
    assert S.erf(complex(0.7, 0.0)) == complex(S.erf(0.7), 0.0)
    assert isinstance(S.erfc(1 + 1j), complex)
    assert cmath.isnan(S.gamma(complex(-2.0, 0.0)))
    with pytest.raises(TypeError):
        S.dawson(1 + 1j)
