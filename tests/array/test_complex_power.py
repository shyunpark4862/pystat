# SPDX-License-Identifier: MIT
"""The complex power z ** w (cpp/array/complex_power.hpp): layout independence, exact cases,
overflow and underflow, and accuracy against mpmath beyond the contract's sweep.

The kernel evaluates two elements at a time, integer exponents on their own path, and special
values and w = 1/2 in scalar code; every layout must give the same bits for the same pair.
"""

import math

import mpmath
import numpy as np
import pytest

import pystat as pyst

DTYPES = [pyst.complex128, pyst.complex64]


def numpy_dtype(dtype):
    return np.complex128 if dtype == pyst.complex128 else np.complex64


def mixed_pairs(n: int, seed: int, top: float = 300) -> tuple[np.ndarray, np.ndarray]:
    """Bases and exponents mixing general, integer, half, real and special values, with |z| up to
    10^top."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(-3, 3, n) + 1j * rng.uniform(-3, 3, n)
    w = rng.uniform(-3, 3, n) + 1j * rng.uniform(-3, 3, n)
    kind = rng.integers(0, 8, n)
    w[kind == 1] = rng.integers(-64, 65, (kind == 1).sum())
    w[kind == 2] = 0.5
    w[kind == 3] = rng.uniform(-3, 3, (kind == 3).sum())
    z[kind == 4] = rng.uniform(0.1, 3, (kind == 4).sum())
    z[kind == 5] = 10.0 ** rng.uniform(-top, top, (kind == 5).sum()) * (1 + 1j)
    w[kind == 6] = rng.uniform(100, 400, (kind == 6).sum()) * (1 + 0.01j)
    special = [0j, complex(math.inf, 0), complex(math.nan, 1), complex(0, -math.inf)]
    z[kind == 7] = rng.choice(special, (kind == 7).sum())
    return z, w


def bits(values: np.ndarray) -> bytes:
    return np.ascontiguousarray(values).tobytes()


@pytest.mark.parametrize("dtype", DTYPES)
def test_layout_does_not_change_the_bits(dtype):
    nd = numpy_dtype(dtype)
    z, w = mixed_pairs(2001, 3, 300 if dtype == pyst.complex128 else 30)
    z, w = z.astype(nd), w.astype(nd)
    contiguous = (pyst.asarray(z) ** pyst.asarray(w)).to_numpy()
    # Strided operands go through the per-element path, one element in both lanes.
    zs, ws = np.repeat(z, 2), np.repeat(w, 2)
    strided = (pyst.asarray(zs)[::2] ** pyst.asarray(ws)[::2]).to_numpy()
    assert bits(contiguous) == bits(strided)
    # Odd offsets move every element to the other lane of its pair.
    shifted = (pyst.asarray(z[1:]) ** pyst.asarray(w[1:])).to_numpy()
    assert bits(contiguous[1:]) == bits(shifted)
    # A scalar exponent or base takes the loops for scalar operands.
    for k in (0, 1, 7, 8, 9, 10, 11):
        by_exponent = (pyst.asarray(z) ** pyst.asarray(np.full(z.size, w[k]))).to_numpy()
        scalar_exponent = (pyst.asarray(z) ** complex(w[k])).to_numpy()
        assert bits(by_exponent) == bits(scalar_exponent)
        by_base = (pyst.asarray(np.full(w.size, z[k])) ** pyst.asarray(w)).to_numpy()
        scalar_base = (complex(z[k]) ** pyst.asarray(w)).to_numpy()
        assert bits(by_base) == bits(scalar_base)


@pytest.mark.parametrize("dtype", DTYPES)
def test_in_place_matches(dtype):
    nd = numpy_dtype(dtype)
    z, w = mixed_pairs(999, 4, 300 if dtype == pyst.complex128 else 30)
    expected = (pyst.asarray(z.astype(nd)) ** pyst.asarray(w.astype(nd))).to_numpy()
    a = pyst.asarray(z.astype(nd))
    a **= pyst.asarray(w.astype(nd))
    assert bits(a.to_numpy()) == bits(expected)


@pytest.mark.parametrize("dtype", DTYPES)
def test_exact_cases(dtype):
    nd = numpy_dtype(dtype)
    rng = np.random.default_rng(5)
    z = (rng.uniform(-5, 5, 101) + 1j * rng.uniform(-5, 5, 101)).astype(nd)
    one = (pyst.asarray(z) ** 1).to_numpy()
    assert bits(one) == bits(z)
    zero = (pyst.asarray(z) ** 0).to_numpy()
    assert np.all(zero == 1)
    if dtype == pyst.complex128:
        # Squares and reciprocals are rounded once from compensated values.
        for k, limit in ((2, 0.5), (-1, 0.5), (3, 0.5)):
            got = (pyst.asarray(z) ** k).to_numpy()
            worst = max(
                normwise_ulp(complex(g), complex(v), complex(k))
                for g, v in zip(got, z, strict=True)
            )
            assert worst <= limit + 1e-3, k


def test_overflow_and_underflow():
    z = pyst.array([2.0 + 1.0j, 2.0 + 1.0j, 0.5 + 0.0j, 3.0 + 0.0j])
    w = pyst.array([1000.0 + 0.5j, -1000.0 + 0.5j, 2000.0 + 0.0j, 700.0 + 0.0j])
    got = (z**w).to_numpy()
    assert math.isinf(got[0].real) and math.isinf(got[0].imag)
    assert got[1] == 0
    assert got[2] == 0
    assert math.isinf(got[3].real) and got[3].imag == 0


@pytest.mark.parametrize("dtype", DTYPES)
def test_special_values(dtype):
    def power(z, w):
        return (pyst.array([z], dtype=dtype) ** pyst.array([w], dtype=dtype)).to_numpy()[0]

    inf, nan = math.inf, math.nan
    # z ** 0 is 1 for every z, as pow(x, 0) of IEEE 754.
    for z in (0j, complex(inf, 0), complex(nan, 1), complex(1, inf), 2 + 3j):
        assert power(z, 0j) == 1
    assert power(0j, 2 + 0j) == 0
    assert power(0j, 1.5 + 0.5j) == 0
    assert power(complex(inf, 0), 0.5 + 0j) == complex(inf, 0)
    assert math.isinf(power(0j, -1 + 0j).real)
    got = power(complex(nan, 1), 1.5 + 0.5j)
    assert math.isnan(got.real) and math.isnan(got.imag)


mpmath.mp.prec = 200


def normwise_ulp(got: complex, z: complex, w: complex) -> float:
    reference = mpmath.power(mpmath.mpc(z), mpmath.mpc(w))
    modulus = float(abs(reference))
    if modulus == 0 or not math.isfinite(modulus) or modulus < 2.0**-1022:
        return 0.0
    ulp = math.ulp(modulus)
    return max(
        float(abs(mpmath.mpf(got.real) - reference.real)) / ulp,
        float(abs(mpmath.mpf(got.imag) - reference.imag)) / ulp,
    )


def test_integer_exponents_against_mpmath():
    rng = np.random.default_rng(6)
    z = rng.uniform(-2, 2, 600) + 1j * rng.uniform(-2, 2, 600)
    n = rng.integers(-64, 65, 600).astype(float) + 0j
    got = (pyst.asarray(z) ** pyst.asarray(n)).to_numpy()
    worst = max(
        normwise_ulp(complex(g), complex(a), complex(b)) for g, a, b in zip(got, z, n, strict=True)
    )
    assert worst <= 1.0


def test_near_overflow_and_subnormal_results():
    rng = np.random.default_rng(7)
    z = 10.0 ** rng.uniform(-2, 2, 400) * np.exp(1j * rng.uniform(-3, 3, 400))
    # Exponents that put log|z^w| near 709 (overflow) or near -740 (subnormal results).
    target = rng.choice([705.0, -735.0], 400) + rng.uniform(-4, 4, 400)
    u = target / np.log(np.abs(z))
    w = u + 1j * rng.uniform(-0.01, 0.01, 400)
    got = (pyst.asarray(z) ** pyst.asarray(w)).to_numpy()
    worst = max(
        normwise_ulp(complex(g), complex(a), complex(b)) for g, a, b in zip(got, z, w, strict=True)
    )
    assert worst <= 1.0


@pytest.mark.parametrize("dtype", DTYPES)
def test_positive_real_bases(dtype):
    nd = numpy_dtype(dtype)
    rng = np.random.default_rng(8)
    top = 300 if dtype == pyst.complex128 else 30
    z = (10.0 ** rng.uniform(-top, top, 500)).astype(nd)
    w = rng.uniform(-2, 2, 500).astype(nd)
    got = (pyst.asarray(z) ** pyst.asarray(w)).to_numpy()
    for g, a, b in zip(got, z, w, strict=True):
        reference = mpmath.power(mpmath.mpf(float(a.real)), mpmath.mpf(float(b.real)))
        with np.errstate(over="ignore"):
            expected = nd(complex(float(reference), 0)).real
        if math.isinf(expected) or expected == 0:
            assert g.real == expected
        elif dtype == pyst.complex128:
            assert abs(g.real - float(reference)) <= math.ulp(float(reference))
        else:
            assert abs(float(g.real) - float(expected)) <= np.spacing(np.float32(expected))
        assert g.imag == 0
