# SPDX-License-Identifier: MIT
"""Products of sparse matrices with dense arrays and with each other."""

import numpy as np
import pytest

import pystat as pyst

S = pyst.sparse


def dense(a):
    return S.to_dense(a).to_numpy()


@pytest.fixture
def ops():
    a = S.random((40, 30), 0.2, rng=pyst.random.Generator(1))
    b = S.random((30, 25), 0.2, rng=pyst.random.Generator(2))
    return a, b, dense(a), dense(b)


@pytest.mark.parametrize("format", ["csr", "csc"])
def test_sparse_and_dense(ops, format):
    a, _, x, _ = ops
    m = a.asformat(format)
    rng = np.random.default_rng(3)
    v, w = rng.standard_normal(30), rng.standard_normal((30, 7))
    u, z = rng.standard_normal(40), rng.standard_normal((5, 40))
    assert np.allclose((m @ pyst.asarray(v)).to_numpy(), x @ v, rtol=1e-14)
    assert np.allclose((m @ pyst.asarray(w)).to_numpy(), x @ w, rtol=1e-14)
    assert np.allclose((pyst.asarray(u) @ m).to_numpy(), u @ x, rtol=1e-14)
    assert np.allclose((pyst.asarray(z) @ m).to_numpy(), z @ x, rtol=1e-14)
    assert (m @ pyst.asarray(v)).shape == (40,)
    assert (m @ pyst.asarray(w[:, :1])).shape == (40, 1)


@pytest.mark.parametrize("fa", ["csr", "csc"])
@pytest.mark.parametrize("fb", ["csr", "csc"])
def test_sparse_and_sparse(ops, fa, fb):
    a, b, x, y = ops
    r = a.asformat(fa) @ b.asformat(fb)
    assert r.format == fa and r.shape == (40, 25)
    assert np.allclose(dense(r), x @ y, rtol=1e-14)
    assert np.all(np.diff(r.indptr.to_numpy()) >= 0)


def test_dtypes(ops):
    a, _, x, _ = ops
    i = (a * 10 // 1).astype(pyst.int32)
    assert (i @ i.T).dtype == pyst.int64  # integer products accumulate in int64
    assert np.array_equal(dense(i @ i.T), dense(i).astype(np.int64) @ dense(i).T.astype(np.int64))
    assert ((a > 0.5) @ (a > 0.5).T).dtype == pyst.int64
    v = pyst.asarray(np.ones(30, np.float32))
    assert (a.astype(pyst.float32) @ v).dtype == pyst.float32
    assert (a @ pyst.asarray(np.ones(30) + 1j)).dtype == pyst.complex128


def test_float32_accumulates_in_double():
    n = 4096
    a = S.from_dense(pyst.asarray(np.full((1, n), 0.1, np.float32)))
    got = (a @ pyst.asarray(np.ones(n, np.float32))).to_numpy()[0]
    assert got == np.float32(np.float64(np.float32(0.1)) * n)


def test_errors(ops):
    a, _, _, _ = ops
    with pytest.raises(ValueError, match="do not match"):
        a @ a
    with pytest.raises(ValueError, match="dimensions"):
        a @ pyst.full((30, 2, 2), 1.0)
    with pytest.raises(TypeError):
        a @ [1, 2]
