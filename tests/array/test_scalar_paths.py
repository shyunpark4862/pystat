# SPDX-License-Identifier: MIT
"""Scalar fast paths and operator slots give exactly what the array kernels give."""

import math
import struct
import warnings

import pytest

import pystat as pyst
import pystat.special as sp

UNARY = ["exp", "expm1", "log", "log1p", "log2", "log10", "sqrt", "cbrt", "sin", "cos", "tan",
         "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "floor",
         "ceil", "trunc", "rint", "sign", "isnan", "isinf", "isfinite", "real", "imag", "conj",
         "angle", "bit_count"]  # fmt: skip
SCALARS = [0.5, -1.5, 0.0, -0.0, math.inf, -math.inf, math.nan, 1e308, 5e-324, 3, -7, 0, True,
           False, 2**62, 1j, 1.5 - 2j, complex(math.inf, math.nan)]  # fmt: skip


def bits(v):
    """The value with every bit visible: floats by their bytes, other values as they are."""
    if isinstance(v, float):
        return ("float", struct.pack("<d", v))
    if isinstance(v, complex):
        return ("complex", struct.pack("<dd", v.real, v.imag))
    return (type(v).__name__, v)


def outcome(f, *args):
    """Result bits, or the error, and the warnings of one call."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            r = ("ok", bits(f(*args)))
        except (TypeError, ValueError, ZeroDivisionError) as e:
            r = ("error", type(e).__name__, str(e))
    return r, [str(x.message) for x in w]


def as_array(v):
    return pyst.array([v])


def first(f):
    """`f` on one-element arrays, read back as the element."""
    return lambda *args: f(*(as_array(a) for a in args)).item()


@pytest.mark.parametrize("name", UNARY)
def test_unary_scalar_matches_array(name):
    f = getattr(pyst, name)
    for x in SCALARS:
        assert outcome(f, x) == outcome(first(f), x), (name, x)


@pytest.mark.parametrize("name", ["atan2", "hypot", "copysign", "nextafter", "maximum", "minimum"])
def test_binary_scalar_matches_array(name):
    f = getattr(pyst, name)
    values = [0.5, -1.5, 0.0, -0.0, math.nan, math.inf, 3, -7, True, 1j]
    for x in values:
        for y in values:
            scalar, array = outcome(f, x, y), outcome(first(f), x, y)
            # A scalar result is a Python value of the array's dtype.
            assert scalar[0][0] == array[0][0], (name, x, y)
            if scalar[0][0] == "ok":
                assert scalar == array, (name, x, y)


def test_special_scalar_matches_array():
    for f, x in [(sp.erf, 0.5), (sp.gamma, 2.5), (sp.gamma, -1.5), (sp.erf, 1 + 1j),
                 (sp.log_gamma, 10.0)]:  # fmt: skip
        assert bits(f(x)) == bits(f(as_array(x)).item())


def test_operator_protocol():
    x = pyst.array([1.0, 2.0])
    assert x.__radd__(1.0).to_numpy().tolist() == [2.0, 3.0]
    assert (x == None) is False and (x != None) is True  # noqa: E711
    assert [v for v in x] == [1.0, 2.0] and len(x) == 2
    y = x
    y += 1
    assert y is x and x.to_numpy().tolist() == [2.0, 3.0]
    with pytest.raises(TypeError):
        x + None
    with pytest.raises(TypeError):
        pow(x, 2, 3)
    with pytest.raises(TypeError, match="cannot be deleted"):
        del x[0]
    with pytest.raises(IndexError, match="out of bounds"):
        x[2]
    with pytest.raises(ValueError, match="read-only"):
        pyst.asarray(memoryview(b"ab"))[0] = 1
