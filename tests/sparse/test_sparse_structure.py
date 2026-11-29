# SPDX-License-Identifier: MIT
"""Indexing, stacking, products of structure, triangles, diagonals, drop_zeros and norms."""

import numpy as np
import pytest
import scipy.linalg as sl

import pystat as pyst

S = pyst.sparse
L = pyst.linalg


def dense(a):
    return S.to_dense(a).to_numpy()


def same(x, want):
    assert isinstance(x, S.SparseMatrix)
    assert x.shape == want.shape
    assert np.array_equal(dense(x), want, equal_nan=True)


@pytest.fixture
def mats():
    a = S.random((40, 30), 0.2, rng=pyst.random.Generator(1))
    b = S.random((40, 30), 0.1, rng=pyst.random.Generator(2))
    return a, b, dense(a), dense(b)


@pytest.mark.parametrize("format", ["csr", "csc"])
def test_indexing(mats, format):
    a, _, x, _ = mats
    m = a.asformat(format)
    rows = np.array([5, 1, 1, 39, -1])
    cols = np.array([2, 0, 29, 2])
    mask = np.arange(30) % 3 == 0
    assert m[3, 4] == x[3, 4] and m[-1, -2] == x[-1, -2]
    same(m[2:10], x[2:10])
    same(m[::-3, 5:1:-1], x[::-3, 5:1:-1])
    same(m[pyst.asarray(rows)], x[rows])
    same(m[:, pyst.asarray(cols)], x[:, cols])
    same(m[pyst.asarray(rows)][:, pyst.asarray(cols)], x[rows][:, cols])
    same(m[:, pyst.asarray(mask)], x[:, mask])
    same(m[3:4, :], x[3:4, :])
    assert m[2:10].format == format


def test_indexing_errors(mats):
    a, _, _, _ = mats
    r = pyst.asarray(np.array([1, 2]))
    with pytest.raises(TypeError, match="drop an axis"):
        a[1, :]
    with pytest.raises(TypeError, match="drop an axis"):
        a[:, 2]
    with pytest.raises(TypeError, match="one-dimensional result"):
        a[r, r]
    with pytest.raises(TypeError, match="indexed by"):
        a[[1, 2]]
    with pytest.raises(IndexError, match="out of range"):
        a[50, 0]
    with pytest.raises(IndexError, match="mask"):
        a[pyst.asarray(np.ones(3, bool))]


def test_concat_kron_block_diag(mats):
    a, b, x, y = mats
    same(pyst.concat([a, b]), np.concatenate([x, y]))
    same(pyst.concat([a, b.asformat("csc")], axis=1), np.concatenate([x, y], axis=1))
    same(pyst.concat([a.asformat("csc"), b], axis=-2), np.concatenate([x, y]))
    assert pyst.concat([a.asformat("csc"), b]).format == "csc"
    k = S.random((3, 4), 0.5, rng=pyst.random.Generator(3))
    same(L.kron(a, k), np.kron(x, dense(k)))
    same(L.kron(a.asformat("csc"), k), np.kron(x, dense(k)))
    same(L.block_diag((a, k, b.asformat("csc"))), sl.block_diag(x, dense(k), y))
    assert (
        L.block_diag((a.astype(pyst.float32), (k * 10 // 1).astype(pyst.int32))).dtype
        == pyst.float64
    )
    with pytest.raises(TypeError, match="do not mix"):
        pyst.concat([a, pyst.asarray(x)])
    with pytest.raises(TypeError, match="do not mix"):
        L.kron(a, pyst.asarray(x))
    with pytest.raises(ValueError, match="columns"):
        pyst.concat([a, S.random((2, 3), 0.5)])


def test_triangles_and_diagonals(mats):
    a, _, x, _ = mats
    for k in (-3, 0, 2):
        same(pyst.tril(a, k=k), np.tril(x, k))
        same(pyst.triu(a.asformat("csc"), k=k), np.triu(x, k))
        assert np.array_equal(pyst.diagonal(a, k=k).to_numpy(), np.diagonal(x, k))
        assert np.array_equal(pyst.diagonal(a, k=k, axis=(1, 0)).to_numpy(), np.diagonal(x.T, k))
        assert np.isclose(L.trace(a, k=k), np.trace(x, k), rtol=1e-15)
    assert isinstance(L.trace((a * 10 // 1).astype(pyst.int32)), float)


def test_drop_zeros():
    z = S.from_dense(pyst.asarray(np.array([[0, 1e-9, 2], [np.nan, 0, -3]])))
    assert S.drop_zeros(z).nnz == 4
    assert S.drop_zeros(z, atol=1e-6).nnz == 3
    a = S.random((20, 20), 0.3)
    assert S.drop_zeros(a - a).nnz == 0
    with pytest.raises(ValueError, match="atol"):
        S.drop_zeros(z, atol=-1.0)
    with pytest.raises(TypeError, match="atol"):
        S.drop_zeros(z, atol=True)


def test_norms(mats):
    a, _, x, _ = mats
    assert np.isclose(L.vector_norm(a), np.linalg.norm(x), rtol=1e-15)
    assert np.allclose(L.vector_norm(a, ord=1, axis=0).to_numpy(), np.abs(x).sum(0), rtol=1e-15)
    assert np.allclose(
        L.vector_norm(a, ord=3, axis=1).to_numpy(), (np.abs(x) ** 3).sum(1) ** (1 / 3), rtol=1e-14
    )
    assert np.allclose(L.vector_norm(a, ord=float("inf"), axis=1).to_numpy(), np.abs(x).max(1))
    assert L.vector_norm(a, axis=0, keepdims=True).shape == (1, 30)
    assert L.vector_norm(a.astype(pyst.float32), axis=0).dtype == pyst.float32
    assert np.isclose(L.matrix_norm(a), np.linalg.norm(x, "fro"), rtol=1e-15)
    assert np.isclose(L.matrix_norm(a, ord=1), np.linalg.norm(x, 1), rtol=1e-15)
    assert np.isclose(L.matrix_norm(a, ord=float("inf")), np.linalg.norm(x, np.inf), rtol=1e-15)
    big = S.from_dense(pyst.asarray(np.array([[1e300, 1e300], [1e-300, 0]])))
    assert np.isclose(L.vector_norm(big), np.sqrt(2) * 1e300)
    with pytest.raises(TypeError, match="partial_svd"):
        L.matrix_norm(a, ord=2)
