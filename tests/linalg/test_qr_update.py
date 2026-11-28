# SPDX-License-Identifier: MIT
"""pystat.linalg: updates of QR factorizations (complete and thin factors)."""

import numpy as np
import pytest

import pystat as pyst

L = pyst.linalg


def arr(x):
    return pyst.asarray(np.asarray(x))


def check(q, r, target):
    q, r = q.to_numpy(), r.to_numpy()
    assert np.allclose(q @ r, target)
    assert np.allclose(q.conj().T @ q, np.eye(q.shape[1]))
    assert np.all(np.tril(r, -1) == 0)


@pytest.fixture
def rng():
    return np.random.default_rng(21)


@pytest.mark.parametrize("mode", ["complete", "reduced"])
@pytest.mark.parametrize("shape", [(6, 3), (3, 6), (4, 4)])
def test_update_insert_delete(rng, mode, shape):
    m, n = shape
    a = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    q, r = L.qr(arr(a), mode=mode)
    u, v = rng.standard_normal(m), rng.standard_normal(n) + 1j
    q2, r2 = L.qr_update(q, r, arr(u), arr(v))
    check(q2, r2, a + np.outer(u, v.conj()))
    assert q2.shape == q.shape and r2.shape == r.shape
    x = rng.standard_normal(n)
    check(*L.qr_insert(q, r, arr(x), 1, axis=0), np.insert(a, 1, x, axis=0))
    c = rng.standard_normal((m, 2))
    check(*L.qr_insert(q, r, arr(c), n, axis=1), np.hstack([a, c]))
    check(*L.qr_delete(q, r, 0, axis=1), a[:, 1:])
    check(*L.qr_delete(q, r, m - 2, count=2, axis=0), a[: m - 2])


def test_thin_shapes_follow_the_input(rng):
    a = rng.standard_normal((8, 3))
    q, r = L.qr(arr(a))
    q2, r2 = L.qr_insert(q, r, arr(rng.standard_normal(8)), 0, axis=1)
    assert q2.shape == (8, 4) and r2.shape == (4, 4)
    q2, r2 = L.qr_insert(q, r, arr(rng.standard_normal(3)), 8, axis=0)
    assert q2.shape == (9, 3) and r2.shape == (3, 3)
    q2, r2 = L.qr_delete(q, r, 4, axis=0)
    assert q2.shape == (7, 3) and r2.shape == (3, 3)


def test_degenerate_updates(rng):
    a = rng.standard_normal((6, 3))
    q, r = L.qr(arr(a))
    # A new column in the span of the others: the thin Q gains a complementary column.
    col = a @ np.array([1.0, -2.0, 0.5])
    check(*L.qr_insert(q, r, arr(col), 3, axis=1), np.hstack([a, col[:, None]]))
    # An update u in the span of q.
    u = a @ np.array([0.3, 0.0, 1.0])
    check(*L.qr_update(q, r, arr(u), arr(np.ones(3))), a + np.outer(u, np.ones(3)))


def test_arguments(rng):
    a = rng.standard_normal((5, 3))
    q, r = L.qr(arr(a))
    with pytest.raises(ValueError, match="factors of qr"):
        L.qr_update(q, arr(rng.standard_normal((2, 3))), arr(np.ones(5)), arr(np.ones(3)))
    with pytest.raises(ValueError, match="axis"):
        L.qr_delete(q, r, 0, axis=2)
    with pytest.raises(ValueError, match="must exist"):
        L.qr_delete(q, r, 2, count=2, axis=1)
    with pytest.raises(ValueError, match="k must lie"):
        L.qr_insert(q, r, arr(np.ones(3)), 9, axis=0)
