# SPDX-License-Identifier: MIT
"""pystat.linalg: builders, powers, LDL, Cholesky updates, banded and Toeplitz systems."""

import numpy as np
import pytest

import pystat as pyst
from pystat.warnings import ConditioningWarning

L = pyst.linalg


def arr(x):
    return pyst.asarray(np.asarray(x))


@pytest.fixture
def rng():
    return np.random.default_rng(9)


def test_builders(rng):
    a = rng.standard_normal((2, 5, 3))
    b = rng.standard_normal((5, 3))
    assert np.allclose(L.cross(arr(a), arr(b)).to_numpy(), np.cross(a, b))
    with pytest.raises(ValueError, match="3 components"):
        L.cross(arr(a[..., :2]), arr(b[..., :2]))
    x, y = rng.standard_normal((2, 2, 3)), rng.standard_normal((4, 2))
    k = L.kron(arr(x), arr(y)).to_numpy()
    assert k.shape == (2, 8, 6) and np.allclose(k[1], np.kron(x[1], y))
    d = L.block_diag([arr(x), arr(y)]).to_numpy()
    assert d.shape == (2, 6, 5) and np.all(d[:, :2, 3:] == 0) and np.array_equal(d[0, 2:, 3:], y)
    c = np.array([1.0, 2.0, 3.0])
    assert np.array_equal(L.toeplitz(arr(c)).to_numpy(), [[1, 2, 3], [2, 1, 2], [3, 2, 1]])
    assert np.array_equal(
        L.toeplitz(arr(c), r=arr([9.0, 5.0])).to_numpy(), [[1, 5], [2, 1], [3, 2]]
    )
    z = np.array([1.0, 2.0j])
    assert np.array_equal(L.toeplitz(arr(z)).to_numpy(), [[1, -2j], [2j, 1]])
    assert np.array_equal(L.circulant(arr(c)).to_numpy(), [[1, 3, 2], [2, 1, 3], [3, 2, 1]])
    assert np.array_equal(L.hankel(arr(c)).to_numpy(), [[1, 2, 3], [2, 3, 0], [3, 0, 0]])
    assert np.array_equal(
        L.hankel(arr(c), r=arr([9.0, 7.0, 8.0])).to_numpy(), [[1, 2, 3], [2, 3, 7], [3, 7, 8]]
    )


def test_matrix_power(rng):
    a = rng.standard_normal((3, 4, 4)) / 2
    for n in (0, 1, 6, -2):
        assert np.allclose(L.matrix_power(arr(a), n).to_numpy(), np.linalg.matrix_power(a, n))
    with pytest.raises(pyst.LinAlgError):
        L.matrix_power(arr(np.zeros((2, 2))), -1)


def test_ldl_inertia(rng):
    x = rng.standard_normal((6, 6))
    kkt = np.block([[x[:4, :4] @ x[:4, :4].T, x[:4, 4:]], [x[:4, 4:].T, np.zeros((2, 2))]])
    l, d, perm = L.ldl(arr(kkt))
    p = perm.to_numpy()
    assert np.allclose(kkt[p][:, p], l.to_numpy() @ d.to_numpy() @ l.to_numpy().T)
    assert np.all(np.triu(l.to_numpy(), 1) == 0)
    # The inertia of d equals that of the matrix: 4 positive and 2 negative eigenvalues.
    w = np.linalg.eigvalsh(d.to_numpy())
    assert (w > 0).sum() == 4 and (w < 0).sum() == 2


def test_cholesky_update(rng):
    x = rng.standard_normal((2, 5, 5))
    a = x @ x.transpose(0, 2, 1) + 5 * np.eye(5)
    v = rng.standard_normal((2, 5))
    c = L.cholesky(arr(a))
    up = L.cholesky_update(c, arr(v)).to_numpy()
    assert np.allclose(up @ up.transpose(0, 2, 1), a + v[:, :, None] * v[:, None, :])
    back = L.cholesky_update(arr(up), arr(v), downdate=True).to_numpy()
    assert np.allclose(back, c.to_numpy())
    with pytest.raises(pyst.LinAlgError, match="downdate"):
        L.cholesky_update(c, arr(10 * v), downdate=True)


def test_solve_banded(rng):
    n = 7
    a = np.diag(4 + rng.random(n)) + np.diag(rng.random(n - 1), -1) + np.diag(rng.random(n - 1), 1)
    a += np.diag(rng.random(n - 2), 2)
    ab = np.zeros((4, n))
    for i in range(n):
        for j in range(n):
            if -2 <= i - j <= 1:
                ab[2 + i - j, j] = a[i, j]
    b = rng.standard_normal((n, 2))
    x = L.solve_banded(arr(ab), arr(b), lower_bandwidth=1, upper_bandwidth=2).to_numpy()
    assert np.allclose(a @ x, b)
    with pytest.raises(ValueError, match="lower_bandwidth \\+ upper_bandwidth \\+ 1"):
        L.solve_banded(arr(ab), arr(b), lower_bandwidth=1, upper_bandwidth=1)
    with pytest.raises(ValueError, match="upper_bandwidth applies"):
        L.solve_banded(
            arr(ab), arr(b), lower_bandwidth=1, upper_bandwidth=2, structure="positive_definite"
        )
    with pytest.raises(ValueError, match="needs upper_bandwidth"):
        L.solve_banded(arr(ab), arr(b), lower_bandwidth=1)
    sym = np.diag(np.full(n, 4.0)) + np.diag(np.ones(n - 1), -1) + np.diag(np.ones(n - 1), 1)
    lower = np.vstack([np.full(n, 4.0), np.append(np.ones(n - 1), 0)])
    x = L.solve_banded(arr(lower), arr(b[:, 0]), lower_bandwidth=1, structure="positive_definite")
    assert np.allclose(sym @ x.to_numpy(), b[:, 0])


def test_tridiagonal_paths(rng):
    # One right-hand side and several take different loops with the same arithmetic.
    n = 300
    general = rng.uniform(-1, 1, (3, n))
    pd = np.vstack([np.full(n, 2.5), rng.uniform(-1, 1, n)])
    b = rng.standard_normal((n, 2))
    for ab, kw in ((general, {"upper_bandwidth": 1}), (pd, {"structure": "positive_definite"})):
        one = L.solve_banded(arr(ab), arr(b[:, 0]), lower_bandwidth=1, **kw).to_numpy()
        two = L.solve_banded(arr(ab), arr(b), lower_bandwidth=1, **kw).to_numpy()
        assert np.array_equal(one, two[:, 0])
    # Entries whose squares overflow, and a pivot that is not positive, go through the pivot
    # recurrence.
    a = np.diag(pd[0]) + np.diag(pd[1, :-1], 1) + np.diag(pd[1, :-1], -1)
    big = L.solve_banded(
        arr(pd * 1e200), arr(b[:, 0]), lower_bandwidth=1, structure="positive_definite"
    )
    assert np.allclose(a @ big.to_numpy() * 1e200, b[:, 0])
    bad = pd.copy()
    bad[0, 40] = -1.0
    with pytest.raises(pyst.LinAlgError, match="leading minor of order 41"):
        L.solve_banded(arr(bad), arr(b[:, 0]), lower_bandwidth=1, structure="positive_definite")


def test_cholesky_update_panels(rng):
    # Orders around the column panels of the lower update and a parallel row split.
    for n in (63, 64, 65, 200, 1100):
        m = rng.standard_normal((n, n))
        a = m @ m.T / n + np.eye(n)
        v = 0.5 * rng.standard_normal(n)
        c = L.cholesky(arr(a))
        up = L.cholesky_update(c, arr(v)).to_numpy()
        assert np.allclose(up @ up.T, a + np.outer(v, v))
        upper = L.cholesky_update(arr(c.to_numpy().T.copy()), arr(v), structure="upper")
        assert np.allclose(upper.to_numpy(), up.T)
        down = L.cholesky_update(arr(up), arr(v), downdate=True).to_numpy()
        assert np.allclose(down, c.to_numpy())


def test_solve_triangular_one_column(rng):
    for n in (1, 3, 4, 5, 9, 70):
        a = rng.standard_normal((n, n)) + n * np.eye(n)
        b = rng.standard_normal(n)
        for structure, part in (("lower", np.tril(a)), ("upper", np.triu(a))):
            for transpose in (False, True):
                for unit in (False, True):
                    m = part.copy()
                    if unit:
                        np.fill_diagonal(m, 1.0)
                    x = L.solve(
                        arr(part),
                        arr(b),
                        structure=structure,
                        transpose=transpose,
                        unit_diagonal=unit,
                    ).to_numpy()
                    assert np.allclose((m.T if transpose else m) @ x, b)
        zero = np.tril(a)
        zero[n // 2, n // 2] = 0.0
        with pytest.raises(pyst.LinAlgError, match=f"a\\[{n // 2}, {n // 2}\\] is zero"):
            L.solve(arr(zero), arr(b), structure="lower")
        if n > 1:
            inf = np.tril(a)
            inf[n - 1, 0] = np.inf
            with pytest.raises(pyst.LinAlgError, match="nan or inf"):
                L.solve(arr(inf), arr(b), structure="lower")


def test_solve_toeplitz(rng):
    n = 12
    c = 0.6 ** np.arange(n)
    t = np.array([[c[abs(i - j)] for j in range(n)] for i in range(n)])
    b = rng.standard_normal(n)
    assert np.allclose(L.solve_toeplitz(arr(c), arr(c), arr(b)).to_numpy(), np.linalg.solve(t, b))
    r = rng.standard_normal(n)
    r[0] = 1.0
    c2 = rng.standard_normal(n)
    c2[0] = 8.0
    t2 = np.array([[c2[i - j] if i >= j else r[j - i] for j in range(n)] for i in range(n)])
    assert np.allclose(L.solve_toeplitz(arr(c2), arr(r), arr(b)).to_numpy(), np.linalg.solve(t2, b))
    with pytest.raises(pyst.LinAlgError, match="leading minor"):
        L.solve_toeplitz(arr(np.zeros(3)), arr(np.zeros(3)), arr(np.ones(3)))
    # 1 - c[1] r[1] = 2**-53, below the machine epsilon.
    near = np.array([1.0, 1.0 - 2.0**-53, 0.0])
    with pytest.warns(ConditioningWarning, match="leading minor"):
        L.solve_toeplitz(arr(near), arr(np.array([1.0, 1.0, 0.0])), arr(np.ones(3)))
