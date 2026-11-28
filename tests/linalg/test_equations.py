# SPDX-License-Identifier: MIT
"""pystat.linalg: Sylvester, Lyapunov and algebraic Riccati equations."""

import numpy as np
import pytest
import scipy.linalg

import pystat as pyst
from pystat.warnings import ConditioningWarning

L = pyst.linalg


def arr(x):
    return pyst.asarray(np.asarray(x))


@pytest.fixture
def rng():
    return np.random.default_rng(51)


def test_sylvester(rng):
    a, b, c = rng.standard_normal((4, 4)), rng.standard_normal((3, 3)), rng.standard_normal((4, 3))
    x = L.solve_sylvester(arr(a), arr(b), arr(c)).to_numpy()
    assert np.allclose(a @ x + x @ b, c)
    batch = L.solve_sylvester(arr(np.stack([a, 2 * a])), arr(b), arr(c)).to_numpy()
    assert batch.shape == (2, 4, 3) and np.allclose(2 * a @ batch[1] + batch[1] @ b, c)
    # a and -b share the eigenvalue 1: singular. Eigenvalues one ulp apart: nearly singular.
    with pytest.raises(pyst.LinAlgError, match="equation is singular"):
        L.solve_sylvester(arr(np.diag([1.0, 2.0])), arr(np.diag([-1.0])), arr(np.ones((2, 1))))
    with pytest.raises(pyst.LinAlgError, match="singular"):
        L.solve_sylvester(arr(np.eye(2)), arr(-np.eye(2)), arr(np.ones((2, 2))))
    with pytest.warns(ConditioningWarning, match="nearly share an eigenvalue"):
        L.solve_sylvester(
            arr(np.diag([1.0, 2.0])), arr(np.diag([-1.0 + 2.0**-52])), arr(np.ones((2, 1)))
        )


def test_lyapunov(rng):
    a = rng.standard_normal((5, 5)) - 4 * np.eye(5)
    q = rng.standard_normal((5, 5))
    q = q @ q.T
    x = L.solve_lyapunov(arr(a), arr(q)).to_numpy()
    assert np.allclose(a @ x + x @ a.T + q, 0)
    # The stationary covariance of x_t = phi x_(t-1) + e_t.
    phi = 0.5 * rng.standard_normal((3, 3)) / 3
    sigma = np.eye(3)
    p = L.solve_lyapunov(arr(phi), arr(sigma), discrete=True).to_numpy()
    assert np.allclose(phi @ p @ phi.T - p + sigma, 0)
    assert np.allclose(p, scipy.linalg.solve_discrete_lyapunov(phi, sigma))
    # Singular equations raise: eigenvalues 1 and -1 (continuous), 1 (discrete).
    with pytest.raises(pyst.LinAlgError, match="equation is singular"):
        L.solve_lyapunov(arr(np.diag([1.0, -1.0])), arr(np.eye(2)))
    with pytest.raises(pyst.LinAlgError, match="equation is singular"):
        L.solve_lyapunov(arr(np.diag([1.0, 0.5])), arr(np.eye(2)), discrete=True)
    with pytest.warns(ConditioningWarning, match="nearly"):
        L.solve_lyapunov(arr(np.diag([1.0, -1.0 + 2.0**-52])), arr(np.eye(2)))


def test_riccati(rng):
    a, b = rng.standard_normal((4, 4)), rng.standard_normal((4, 2))
    q, r = np.eye(4), np.eye(2)
    x = L.solve_riccati(arr(a), arr(b), arr(q), arr(r)).to_numpy()
    assert np.allclose(x, scipy.linalg.solve_continuous_are(a, b, q, r))
    assert np.allclose(x, x.T)
    # The closed loop a - b k is stable.
    k = b.T @ x
    assert np.all(np.linalg.eigvals(a - b @ k).real < 0)
    xd = L.solve_riccati(arr(a / 2), arr(b), arr(q), arr(r), discrete=True).to_numpy()
    assert np.allclose(xd, scipy.linalg.solve_discrete_are(a / 2, b, q, r))
    s = 0.1 * rng.standard_normal((4, 2))
    e = np.eye(4) + 0.1 * rng.standard_normal((4, 4))
    xg = L.solve_riccati(arr(a), arr(b), arr(q), arr(r), s=arr(s), e=arr(e)).to_numpy()
    assert np.allclose(xg, scipy.linalg.solve_continuous_are(a, b, q, r, e=e, s=s))
    # An unstabilizable system: a = 1 with no input.
    with pytest.raises(pyst.LinAlgError):
        L.solve_riccati(arr([[1.0]]), arr([[0.0]]), arr([[1.0]]), arr([[1.0]]))
