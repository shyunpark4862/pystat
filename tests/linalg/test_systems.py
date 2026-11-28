# SPDX-License-Identifier: MIT
"""pystat.linalg: square systems, inverses, determinants, LU and Cholesky."""

import math

import numpy as np
import pytest

import pystat as pyst
from pystat.warnings import ConditioningWarning

L = pyst.linalg


def arr(x, dtype=None):
    return pyst.asarray(np.asarray(x, dtype=dtype))


@pytest.fixture
def rng():
    return np.random.default_rng(3)


def test_solve_shapes_and_broadcasting(rng):
    a = rng.standard_normal((2, 3, 4, 4))
    b = rng.standard_normal((3, 4, 2))
    x = L.solve(arr(a), arr(b)).to_numpy()
    assert x.shape == (2, 3, 4, 2)
    assert np.allclose(a @ x, b)
    # A one-dimensional b is one vector, and the result is one-dimensional.
    v = rng.standard_normal(4)
    assert L.solve(arr(a[0, 0]), arr(v)).shape == (4,)
    assert L.solve(arr(a), arr(v)).shape == (2, 3, 4)
    with pytest.raises(ValueError, match="rows"):
        L.solve(arr(a[0, 0]), arr(rng.standard_normal(3)))
    with pytest.raises(ValueError, match="square"):
        L.solve(arr(rng.standard_normal((3, 4))), arr(v))


def test_arguments_are_checked(rng):
    with pytest.raises(TypeError, match="convert with pyst.array"):
        L.solve([[1.0]], arr([1.0]))
    with pytest.raises(ValueError, match="two dimensions"):
        L.det(arr([1.0, 2.0]))
    with pytest.raises(ValueError, match="unknown structure"):
        L.solve(arr(np.eye(2)), arr([1.0, 2.0]), structure="banded")
    with pytest.raises(ValueError, match="unit_diagonal"):
        L.solve(arr(np.eye(2)), arr([1.0, 2.0]), unit_diagonal=True)
    with pytest.raises(TypeError):
        L.det(pyst.array([["a"]]))


def test_dtypes(rng):
    a = rng.standard_normal((3, 3))
    for dtype in (pyst.float32, pyst.float64, pyst.complex64, pyst.complex128):
        x = L.inv(arr(a).astype(dtype))
        assert x.dtype == dtype
    assert L.inv(pyst.array([[2, 0], [0, 4]])).dtype == pyst.float64
    b = arr([1.0, 2.0, 3.0]).astype(pyst.float32)
    assert L.solve(arr(a).astype(pyst.float32), b).dtype == pyst.float32
    assert L.solve(arr(a).astype(pyst.float32), arr([1.0, 2.0, 3.0])).dtype == pyst.float64


def test_structures(rng):
    m = rng.standard_normal((5, 5))
    spd = m @ m.T + 5 * np.eye(5)
    b = rng.standard_normal(5)
    # Only the lower triangle is read for symmetric, Hermitian and positive definite input.
    junk = np.tril(spd) + np.triu(rng.standard_normal((5, 5)), 1)
    for structure in ("symmetric", "hermitian", "positive_definite"):
        x = L.solve(arr(junk), arr(b), structure=structure).to_numpy()
        assert np.allclose(spd @ x, b)
    x = L.solve(arr(m), arr(b), structure="lower", unit_diagonal=True).to_numpy()
    t = np.tril(m, -1) + np.eye(5)
    assert np.allclose(t @ x, b)
    inv = L.inv(arr(junk), structure="positive_definite").to_numpy()
    assert np.array_equal(inv, inv.T) and np.allclose(inv @ spd, np.eye(5))
    inv = L.inv(arr(m), structure="upper").to_numpy()
    assert np.allclose(inv @ np.triu(m), np.eye(5)) and np.all(np.tril(inv, -1) == 0)


def test_transpose_is_the_conjugate_transpose_for_complex(rng):
    a = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    b = rng.standard_normal(4) + 0j
    x = L.solve(arr(a), arr(b), transpose=True).to_numpy()
    assert np.allclose(a.conj().T @ x, b)
    f = L.lu(arr(a), packed=True)
    x = L.lu_solve(f.lu, f.permutation, arr(b), transpose=True).to_numpy()
    assert np.allclose(a.conj().T @ x, b)


def test_singular_and_ill_conditioned(rng):
    a = np.stack([np.eye(3), np.diag([1.0, 0.0, 1.0])])
    with pytest.raises(pyst.LinAlgError, match="matrix 1 of the batch is singular"):
        L.solve(arr(a), arr(np.ones(3)))
    with pytest.raises(pyst.LinAlgError, match="not positive definite"):
        L.cholesky(arr(np.diag([1.0, -1.0])))
    near = np.array([[1.0, 2.0], [2.0, 4.0 + 1e-15]])
    with pytest.warns(ConditioningWarning, match="1 of 1 matrices were nearly singular"):
        L.solve(arr(near), arr([1.0, 2.0]))
    assert L.det(arr(a[1])) == 0.0
    assert tuple(L.logdet(arr(a[1]))) == (0.0, -math.inf)


def test_determinants(rng):
    a = rng.standard_normal((3, 6, 6))
    assert np.allclose(L.det(arr(a)).to_numpy(), np.linalg.det(a))
    sign, value = L.logdet(arr(a))
    ref = np.linalg.slogdet(a)
    assert np.array_equal(sign.to_numpy(), ref.sign) and np.allclose(
        value.to_numpy(), ref.logabsdet
    )
    # The determinant overflows only when its value does.
    big = np.diag([1e200, 1e200, 1e-300])
    assert L.det(arr(big)) == pytest.approx(1e100)
    c = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    s, v = L.logdet(arr(c))
    assert abs(abs(s) - 1) < 1e-15 and np.isclose(s * math.exp(v), np.linalg.det(c))
    assert isinstance(L.det(arr(a[0])), float)


def test_lu(rng):
    a = rng.standard_normal((5, 3))
    l, u, perm = L.lu(arr(a))
    assert l.shape == (5, 3) and u.shape == (3, 3) and perm.dtype == pyst.int64
    assert np.allclose(a[perm.to_numpy()], l.to_numpy() @ u.to_numpy())
    f = L.lu(arr(a.T), packed=True)
    assert f.lu.shape == (3, 5)
    square = rng.standard_normal((4, 4))
    f = L.lu(arr(square), packed=True)
    b = rng.standard_normal((4, 2))
    assert np.allclose(
        L.lu_solve(f.lu, f.permutation, arr(b)).to_numpy(), np.linalg.solve(square, b)
    )
    with pytest.raises(ValueError, match="permutation"):
        L.lu_solve(f.lu, arr([0, 0, 1, 2], dtype=np.int64), arr(b))


def test_cholesky(rng):
    m = rng.standard_normal((2, 4, 4)) + 1j * rng.standard_normal((2, 4, 4))
    a = m @ m.conj().transpose(0, 2, 1) + 4 * np.eye(4)
    c = L.cholesky(arr(a)).to_numpy()
    assert np.allclose(c @ c.conj().transpose(0, 2, 1), a) and np.all(np.triu(c, 1) == 0)
    u = L.cholesky(arr(a), output="upper").to_numpy()
    assert np.allclose(u, c.conj().transpose(0, 2, 1))
    b = rng.standard_normal((4,)) + 0j
    assert np.allclose(
        L.cholesky_solve(arr(u), arr(b), structure="upper").to_numpy(), np.linalg.solve(a, b)
    )
    # Pivoted: a positive semidefinite matrix of rank 2.
    r = rng.standard_normal((5, 2))
    psd = r @ r.T
    c, perm, rank = L.cholesky(arr(psd), pivoting=True)
    p = perm.to_numpy()
    assert rank == 2 and np.allclose(psd[p][:, p], c.to_numpy() @ c.to_numpy().T)


def test_trace(rng):
    a = rng.standard_normal((2, 3, 4))
    assert np.allclose(L.trace(arr(a)).to_numpy(), np.trace(a, axis1=1, axis2=2))
    assert L.trace(arr(a[0]), k=-1) == pytest.approx(np.trace(a[0], -1))
    assert L.trace(arr(a[0]), k=9) == 0.0
