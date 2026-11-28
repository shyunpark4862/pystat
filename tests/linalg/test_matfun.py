# SPDX-License-Identifier: MIT
"""pystat.linalg: matrix exponential, square root and logarithm."""

import numpy as np
import pytest
import scipy.linalg

import pystat as pyst

L = pyst.linalg


def arr(x):
    return pyst.asarray(np.asarray(x))


@pytest.fixture
def rng():
    return np.random.default_rng(41)


def test_expm(rng):
    a = rng.standard_normal((3, 6, 6))
    assert np.allclose(L.expm(arr(a)).to_numpy(), scipy.linalg.expm(a))
    # A rotation generator: exp of [[0, -t], [t, 0]].
    t = 0.9
    e = L.expm(arr([[0.0, -t], [t, 0.0]])).to_numpy()
    assert np.allclose(e, [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    # A Markov generator gives a stochastic matrix.
    q = rng.random((4, 4))
    np.fill_diagonal(q, 0)
    np.fill_diagonal(q, -q.sum(axis=1))
    p = L.expm(arr(q)).to_numpy()
    assert np.allclose(p.sum(axis=1), 1) and np.all(p >= 0)
    s = a[0] @ a[0].T
    assert np.allclose(L.expm(arr(s), structure="symmetric").to_numpy(), scipy.linalg.expm(s))
    assert L.expm(arr(a.astype(np.float32))).dtype == pyst.float32


def test_sqrtm_and_logm(rng):
    x = rng.standard_normal((5, 5))
    a = x @ x.T + np.eye(5) + 0.2 * rng.standard_normal((5, 5))
    r = L.sqrtm(arr(a)).to_numpy()
    assert r.dtype == np.float64 and np.allclose(r @ r, a)
    g = L.logm(arr(a)).to_numpy()
    assert np.allclose(scipy.linalg.expm(g), a)
    z = a + 1j * rng.standard_normal((5, 5)) * 0.1
    assert np.allclose(L.sqrtm(arr(z)).to_numpy() @ L.sqrtm(arr(z)).to_numpy(), z)
    # Real input without a real result gives nan, like element-wise sqrt.
    assert np.all(np.isnan(L.sqrtm(arr(np.diag([4.0, -1.0]))).to_numpy()))
    assert np.all(np.isnan(L.logm(arr(np.diag([4.0, -1.0]))).to_numpy()))
    assert np.allclose(L.sqrtm(arr(np.diag([4.0, -1.0]) + 0j)).to_numpy(), np.diag([2, 1j]))
    spd = x @ x.T + np.eye(5)
    assert np.allclose(L.sqrtm(arr(spd), structure="symmetric").to_numpy(), scipy.linalg.sqrtm(spd))
    assert np.allclose(L.logm(arr(spd), structure="symmetric").to_numpy(), scipy.linalg.logm(spd))
