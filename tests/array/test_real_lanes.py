# SPDX-License-Identifier: MIT
"""float64 power, asinh and atanh in NEON lanes, and atan2: special values as IEEE 754 and C99
give them, the same bits for an element whatever its neighbours and layout, and Python floats as
arrays."""

import math

import numpy as np
import pytest

import pystat as pyst

SPECIAL = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.5,
    -0.5,
    2.0,
    -2.0,
    3.0,
    -3.0,
    1e308,
    -1e308,
    5e-324,
    -5e-324,
    2.2250738585072014e-308,
    math.inf,
    -math.inf,
    math.nan,
    1e-300,
    7.5,
    -7.5,
    2.0**60,
]


def same_bits(r, e):
    r, e = np.asarray(r, dtype=np.float64), np.asarray(e, dtype=np.float64)
    good = (np.isnan(r) & np.isnan(e)) | (r.view(np.uint64) == e.view(np.uint64))
    assert np.all(good), list(zip(r[~good], e[~good], strict=True))


def pairs():
    a, b = np.meshgrid(np.array(SPECIAL), np.array(SPECIAL))
    return a.ravel(), b.ravel()


def test_power_special_values():
    a, b = pairs()
    with np.errstate(all="ignore"):
        expect = np.power(a, b)
    r = (pyst.asarray(a) ** pyst.asarray(b)).to_numpy()
    # Special values are exact, so every library gives the same bits; elsewhere within an ulp.
    exact = ~np.isfinite(expect) | (expect == 0) | (np.abs(expect) == 1) | (np.isin(b, [0.0, 1.0]))
    same_bits(r[exact], expect[exact])
    close = ~exact
    assert np.all(np.abs(r[close] - expect[close]) <= np.spacing(np.abs(expect[close])))


def test_atan2_special_values():
    a, b = pairs()
    r = pyst.atan2(pyst.asarray(a), pyst.asarray(b)).to_numpy()
    e = np.arctan2(a, b)
    exact = (a == 0) | (b == 0) | ~np.isfinite(a) | ~np.isfinite(b)
    same_bits(r[exact], e[exact])
    assert np.all(np.abs(r - e)[~exact] <= np.spacing(np.abs(e[~exact])))


@pytest.mark.parametrize("name", ["asinh", "atanh"])
def test_inverse_hyperbolic_special_values(name):
    x = np.array(SPECIAL + [0.9999999999999999, -0.9999999999999999, 1e-7, -3e-6])
    with np.errstate(all="ignore"):
        e = getattr(np, "arc" + name[1:])(x)
    r = getattr(pyst, name)(pyst.asarray(x)).to_numpy()
    exact = ~np.isfinite(e) | (e == 0) | (np.abs(x) < 1e-300)
    same_bits(r[exact], e[exact])
    assert np.all(np.abs(r[~exact] - e[~exact]) <= np.spacing(np.abs(e[~exact])))


@pytest.mark.parametrize(
    "f",
    [
        lambda x, y: x**y,
        lambda x, y: pyst.atan2(x, y),
        lambda x, y: pyst.asinh(x),
        lambda x, y: pyst.atanh(y - 1.0),
    ],
)
def test_element_independent_of_neighbours(f):
    rng = np.random.default_rng(7)
    a = rng.uniform(0.1, 3.0, 1001)
    b = rng.uniform(0.1, 1.9, 1001)
    # Rare lanes (special values) beside ordinary ones, and odd lengths.
    a[::7] = np.array(SPECIAL)[np.arange(len(a[::7])) % len(SPECIAL)]
    x, y = pyst.asarray(a), pyst.asarray(b)
    whole = f(x, y).to_numpy()
    strided = f(pyst.asarray(np.repeat(a, 2))[::2], pyst.asarray(np.repeat(b, 2))[::2]).to_numpy()
    same_bits(strided, whole)
    for i in (0, 1, 500, 1000):
        same_bits(
            f(pyst.asarray(a[i : i + 1]), pyst.asarray(b[i : i + 1])).to_numpy(), whole[i : i + 1]
        )
        same_bits(f(x[i:], y[i:]).to_numpy(), whole[i:])


def test_python_floats_as_arrays():
    rng = np.random.default_rng(8)
    for u, v in zip(rng.uniform(-3, 3, 50), rng.uniform(-3, 3, 50), strict=True):
        assert pyst.atan2(float(u), float(v)) == pyst.atan2(pyst.array([u]), v).to_numpy()[0]
        assert pyst.asinh(float(u)) == pyst.asinh(pyst.array([u])).to_numpy()[0]
        w = abs(float(u))
        assert (pyst.array([w]) ** float(v)).to_numpy()[0] == (
            pyst.array([w]) ** pyst.array([v])
        ).to_numpy()[0]


def test_power_in_place_and_scalar_exponents():
    rng = np.random.default_rng(9)
    a = rng.uniform(0.5, 2.0, 999)
    x = pyst.asarray(a)
    r = (x**2.5).to_numpy()
    x **= 2.5
    same_bits(x.to_numpy(), r)
    neg = pyst.asarray(-a)
    odd = (neg**3.0).to_numpy()
    assert np.all(odd < 0) and np.all(np.abs(odd - (-a) ** 3) <= np.spacing(a**3))
    assert np.all(np.isnan((neg**0.5).to_numpy()))
    # Near overflow and underflow, where the kernel leaves the lane to the platform library.
    big = pyst.asarray(np.array([10.0, 10.0, 2.0, 2.0]))
    e = pyst.asarray(np.array([308.0, 309.0, -1074.0, 1024.0]))
    assert (big**e).to_numpy().tolist() == [1e308, math.inf, 5e-324, math.inf]
