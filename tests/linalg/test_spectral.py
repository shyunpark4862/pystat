# SPDX-License-Identifier: MIT
"""pystat.linalg: Hessenberg, Schur and QZ forms, polar, subspaces, tridiagonal eigenproblems."""

import numpy as np
import pytest

import pystat as pyst

L = pyst.linalg


def arr(x):
    return pyst.asarray(np.asarray(x))


@pytest.fixture
def rng():
    return np.random.default_rng(31)


def test_hessenberg(rng):
    a = rng.standard_normal((2, 5, 5))
    h, q = L.hessenberg(arr(a))
    h, q = h.to_numpy(), q.to_numpy()
    assert np.allclose(q @ h @ q.transpose(0, 2, 1), a) and np.all(np.tril(h, -2) == 0)


def test_schur(rng):
    a = rng.standard_normal((6, 6))
    t, z, count = L.schur(arr(a))
    assert count == 0 and t.dtype == pyst.float64
    assert np.allclose(z.to_numpy() @ t.to_numpy() @ z.to_numpy().T, a)
    t, z, count = L.schur(arr(a), output="complex", sort="left_half_plane")
    w = np.linalg.eigvals(a)
    assert count == (w.real < 0).sum() and t.dtype == pyst.complex128
    lead = np.diag(t.to_numpy())[:count]
    assert np.all(lead.real < 0) and np.all(np.tril(t.to_numpy(), -1) == 0)
    with pytest.raises(ValueError, match="output"):
        L.schur(arr(a), output="quasi")
    with pytest.raises(ValueError, match="sort"):
        L.schur(arr(a), sort="stable")
    with pytest.raises(TypeError, match="complex input"):
        L.schur(arr(a + 1j), output="real")
    t, z, _ = L.schur(arr(a + 1j))
    assert t.dtype == pyst.complex128


def test_qz(rng):
    a, b = rng.standard_normal((5, 5)), rng.standard_normal((5, 5))
    aa, bb, q, z, count = L.qz(arr(a), arr(b), sort="inside_unit_circle")
    q, z = q.to_numpy(), z.to_numpy()
    assert np.allclose(q @ aa.to_numpy() @ z.T, a) and np.allclose(q @ bb.to_numpy() @ z.T, b)
    w = np.linalg.eigvals(np.linalg.solve(b, a))
    assert count == (np.abs(w) < 1).sum()


def test_polar(rng):
    a = rng.standard_normal((5, 3))
    u, p = L.polar(arr(a))
    assert np.allclose(u.to_numpy() @ p.to_numpy(), a) and p.shape == (3, 3)
    assert np.all(np.linalg.eigvalsh(p.to_numpy()) > -1e-12)
    u, p = L.polar(arr(a), side="left")
    assert np.allclose(p.to_numpy() @ u.to_numpy(), a) and p.shape == (5, 5)
    # Orthogonal Procrustes: the rotation that best maps x onto y.
    x = rng.standard_normal((10, 3))
    rot = np.linalg.qr(rng.standard_normal((3, 3)))[0]
    r = L.polar(arr(x.T @ (x @ rot))).u.to_numpy()
    assert np.allclose(r, rot)


def test_subspaces(rng):
    a = rng.standard_normal((6, 2)) @ rng.standard_normal((2, 5))
    n = L.null_space(arr(a)).to_numpy()
    c = L.column_space(arr(a)).to_numpy()
    assert n.shape == (5, 3) and np.allclose(a @ n, 0) and c.shape == (6, 2)
    assert np.allclose(c @ c.T @ a, a)
    with pytest.raises(ValueError, match="single matrix"):
        L.null_space(arr(np.stack([a, a])))
    x = rng.standard_normal((8, 3))
    angles = L.subspace_angles(arr(x), arr(x @ rng.standard_normal((3, 2)))).to_numpy()
    assert angles.shape == (2,) and np.allclose(angles, 0, atol=1e-7)
    e = np.eye(4)
    assert np.allclose(L.subspace_angles(arr(e[:, :2]), arr(e[:, 1:3])).to_numpy(), [0, np.pi / 2])


def test_eig_tridiagonal(rng):
    # Golub–Welsch: the nodes of 5-point Gauss–Legendre quadrature.
    k = np.arange(1, 5)
    e = k / np.sqrt(4 * k**2 - 1)
    w, v = L.eig_tridiagonal(arr(np.zeros(5)), arr(e))
    nodes, weights = np.polynomial.legendre.leggauss(5)
    assert np.allclose(w.to_numpy(), nodes) and np.allclose(2 * v.to_numpy()[0] ** 2, weights)
    sub = L.eig_tridiagonal(arr(np.zeros(5)), arr(e), index_range=(1, 3), vectors=False)
    assert np.allclose(sub.to_numpy(), nodes[1:3])
    with pytest.raises(TypeError, match="real"):
        L.eig_tridiagonal(arr(np.zeros(3) + 0j), arr(np.ones(2)))
