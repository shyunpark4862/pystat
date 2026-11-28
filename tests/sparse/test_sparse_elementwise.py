# SPDX-License-Identifier: MIT
"""Element-wise operations on sparse matrices: the zero rule, values, patterns and dtypes."""

import numpy as np
import pytest
import scipy.sparse as ss

import pystat as pyst

S = pyst.sparse


def dense(a):
    return S.to_dense(a).to_numpy()


@pytest.fixture
def pair():
    a = S.random((40, 30), 0.2, rng=pyst.random.Generator(1))
    b = S.random((40, 30), 0.2, rng=pyst.random.Generator(2))
    return a, b, dense(a), dense(b)


def same(x, want):
    assert isinstance(x, S.SparseMatrix)
    assert np.allclose(dense(x), want, rtol=1e-15, atol=0, equal_nan=True)


def test_two_sparse_operands(pair):
    a, b, x, y = pair
    same(a + b, x + y)
    same(a - b, x - y)
    same(a * b, x * y)
    same(pyst.maximum(a, b), np.maximum(x, y))
    same(pyst.minimum(a, b), np.minimum(x, y))
    same(a + b.asformat("csc"), x + y)
    assert (a + b).format == "csr"
    assert (a + b).nnz == (ss.csr_matrix(x) + ss.csr_matrix(y)).nnz
    assert (a * b).nnz == ss.csr_matrix(x).multiply(ss.csr_matrix(y)).nnz
    same(a < b, x < y)


def test_patterns_keep_stored_zeros(pair):
    a, _, x, _ = pair
    c = a - a
    assert c.nnz == a.nnz and np.all(dense(c) == 0)
    t = a > 0.5
    assert t.dtype == pyst.bool and t.nnz == a.nnz
    same(t, x > 0.5)


def test_scalars_and_dense_operands(pair):
    a, _, x, y = pair
    same(a * 3, x * 3)
    same(2 * a, 2 * x)
    same(a / 4, x / 4)
    same(a // 0.25, np.where(x != 0, x // 0.25, 0))
    same(a**2, x**2)
    same(a + 0, x)
    same(0 - a, -x)
    same(a * pyst.asarray(y), x * y)
    same(pyst.asarray(y) * a, x * y)
    w = np.arange(1.0, 31.0)
    same(a / pyst.asarray(w), x / w)
    same(a * pyst.asarray(np.arange(40.0)).reshape((40, 1)), x * np.arange(40.0)[:, None])
    same(pyst.maximum(a, 0), np.maximum(x, 0))
    assert (a * pyst.asarray(y)).nnz == a.nnz


def test_unary(pair):
    a, _, x, _ = pair
    same(-a, -x)
    same(+a, x)
    same(abs(-a), x)
    same(round(a, 2), np.round(x, 2))
    for f, g in [
        (pyst.sqrt, np.sqrt),
        (pyst.log1p, np.log1p),
        (pyst.expm1, np.expm1),
        (pyst.sin, np.sin),
        (pyst.tanh, np.tanh),
        (pyst.sign, np.sign),
        (pyst.floor, np.floor),
        (pyst.isnan, np.isnan),
    ]:
        same(f(a), g(x))
    z = (a * 1j + a).astype(pyst.complex64)
    assert pyst.real(z).dtype == pyst.float32
    same(pyst.conj(z), np.conj(dense(z)))


def test_bool_patterns(pair):
    a, b, x, y = pair
    p, q = a > 0.3, b > 0.3
    same(p & q, (x > 0.3) & (y > 0.3))
    same(p | q, (x > 0.3) | (y > 0.3))
    same(p ^ q, (x > 0.3) ^ (y > 0.3))


def test_dtypes(pair):
    a, b, _, _ = pair
    assert (a.astype(pyst.float32) * 2).dtype == pyst.float32
    assert ((a * 10 // 1).astype(pyst.int32) + (b * 10 // 1).astype(pyst.int64)).dtype == pyst.int64
    assert (a * 1j).dtype == pyst.complex128
    assert (a.astype(pyst.float32) * 1j).dtype == pyst.complex64


@pytest.mark.parametrize(
    "expr",
    [
        "a + 1",
        "1 / a",
        "a ** 0",
        "a <= 0.5",
        "~(a > 0)",
        "pyst.exp(a)",
        "pyst.cos(a)",
        "a == b",
        "a + pyst.asarray(y)",
        "pyst.asarray(y) / a",
        "1 - a",
    ],
)
def test_dense_results_are_rejected(pair, expr):
    a, b, x, y = pair
    with pytest.raises(TypeError, match="to_dense"):
        eval(expr)


def test_other_errors(pair):
    a, b, x, _ = pair
    with pytest.raises(TypeError, match="divides by its unstored zeros"):
        a / b
    with pytest.raises(ValueError, match="differ"):
        a + S.random((3, 3), 0.5)
    with pytest.raises(TypeError, match="out is not supported"):
        pyst.sqrt(a, out=pyst.asarray(x))
    with pytest.raises(ValueError, match="broadcast"):
        a * pyst.asarray(np.ones(7))
    with pytest.raises(TypeError):
        a + "x"
