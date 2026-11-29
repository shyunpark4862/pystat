# SPDX-License-Identifier: MIT
"""partial_eig and partial_svd on dense, sparse and matrix-free input."""

import numpy as np
import pytest
import scipy.sparse as ss

import pystat as pyst

L = pyst.linalg
S = pyst.sparse


def to_pyst(m, format="csr"):
    m = m.tocsr() if format == "csr" else m.tocsc()
    m.sum_duplicates()
    m.sort_indices()
    return S.from_components(
        pyst.asarray(m.data),
        pyst.asarray(m.indices),
        pyst.asarray(m.indptr.astype(np.int64)),
        m.shape,
        format=format,
    )


def eigh(a, k, **options):
    return L.partial_eig(a, k, structure="hermitian", **options)


@pytest.fixture
def lap():
    # Tridiagonal with a random diagonal: simple eigenvalues, so eigenvectors are unique.
    d = 2.0 + np.random.default_rng(0).uniform(0.0, 1.0, 400)
    return ss.diags([-np.ones(399), d, -np.ones(399)], [-1, 0, 1]).tocsr()


@pytest.mark.parametrize(
    "which", ["largest", "smallest", "largest_magnitude", "smallest_magnitude"]
)
def test_partial_eig_hermitian(lap, which):
    ev = np.linalg.eigvalsh(lap.toarray())
    r = eigh(to_pyst(lap), 4, which=which, rng=pyst.random.Generator(1))
    assert isinstance(r, L.results.PartialEig) and r.converged
    key = {
        "largest": -ev,
        "smallest": ev,
        "largest_magnitude": -abs(ev),
        "smallest_magnitude": abs(ev),
    }[which]
    want = np.sort(ev[np.argsort(key, kind="stable")[:4]])
    w = r.w.to_numpy()
    assert np.all(np.diff(w) >= 0)
    assert np.allclose(w, want, atol=1e-12)
    v = r.v.to_numpy()
    assert np.allclose(lap @ v, v * w, atol=1e-12)
    assert np.allclose(v.T @ v, np.eye(4), atol=1e-12)
    big = np.argmax(abs(v), axis=0)
    assert np.all(v[big, range(4)] > 0)


def test_shift_invert_dense_complex_batch(lap):
    ev = np.linalg.eigvalsh(lap.toarray())
    gen = pyst.random.Generator(2)
    r = eigh(to_pyst(lap, "csc"), 3, sigma=0.0, rng=gen)
    assert np.allclose(r.w.to_numpy(), ev[:3], atol=1e-12)
    d = np.random.default_rng(3).standard_normal((50, 50))
    d = d + d.T
    r = eigh(pyst.asarray(d), 3, sigma=0.5, rng=gen)
    near = np.sort(np.linalg.eigvalsh(d)[np.argsort(abs(np.linalg.eigvalsh(d) - 0.5))[:3]])
    assert np.allclose(r.w.to_numpy(), near, atol=1e-11)
    b = eigh(pyst.asarray(np.stack([d, 2 * d])), 2, rng=gen)
    assert b.w.shape == (2, 2) and b.v.shape == (2, 50, 2)
    assert b.converged.to_numpy().tolist() == [True, True]
    n = 400
    h = lap + 1j * (ss.diags([0.4], [1], shape=(n, n)) - ss.diags([0.4], [-1], shape=(n, n)))
    r = eigh(to_pyst(h), 2, rng=gen)
    assert r.v.dtype == pyst.complex128 and r.w.dtype == pyst.float64
    assert np.allclose(h @ r.v.to_numpy(), r.v.to_numpy() * r.w.to_numpy(), atol=1e-11)
    f = eigh(to_pyst(lap).astype(pyst.float32), 2, rng=gen)
    assert f.w.dtype == pyst.float32


def test_linear_operator_and_v0(lap):
    a = to_pyst(lap)
    op = S.LinearOperator(lap.shape, lambda x: a @ x, rmatvec=lambda y: a @ y, dtype="float64")
    r = eigh(op, 2, v0=pyst.asarray(np.ones(400)))
    s = eigh(op, 2, v0=pyst.asarray(np.ones(400)))
    assert np.array_equal(r.w.to_numpy(), s.w.to_numpy())  # a fixed start is reproducible
    with pytest.raises(TypeError, match="shift-invert"):
        eigh(op, 2, sigma=0.0)


@pytest.mark.parametrize(
    "which", ["largest_magnitude", "smallest_magnitude", "largest_real", "smallest_real"]
)
def test_partial_eig(which):
    m = (
        ss.diags(np.linspace(1.0, 10.0, 300))
        + ss.random(300, 300, density=0.01, random_state=4) * 0.3
    ).tocsr()
    ev = np.linalg.eigvals(m.toarray())
    r = L.partial_eig(to_pyst(m), 4, which=which, rng=pyst.random.Generator(5))
    key = {
        "largest_magnitude": -abs(ev),
        "smallest_magnitude": abs(ev),
        "largest_real": -ev.real,
        "smallest_real": ev.real,
    }[which]
    want = ev[np.argsort(key, kind="stable")[:4]]
    w = r.w.to_numpy()
    assert r.converged and w.dtype == np.complex128
    assert np.allclose(w, want, atol=1e-11)  # most wanted first
    v = r.v.to_numpy()
    assert np.allclose(m @ v, v * w, atol=1e-11)


def test_partial_eig_sigma_and_complex():
    rng = np.random.default_rng(6)
    m = (
        ss.random(200, 200, density=0.03, random_state=7)
        + 1j * ss.random(200, 200, density=0.03, random_state=8)
    ).tocsr()
    ev = np.linalg.eigvals(m.toarray())
    r = L.partial_eig(to_pyst(m), 3, sigma=0.2 + 0.1j, rng=pyst.random.Generator(9))
    want = ev[np.argsort(abs(ev - (0.2 + 0.1j)))[:3]]
    assert np.allclose(np.sort_complex(r.w.to_numpy()), np.sort_complex(want), atol=1e-10)
    d = rng.standard_normal((40, 40))
    r = L.partial_eig(pyst.asarray(d), 2, rng=pyst.random.Generator(10))
    assert np.allclose(
        pyst.asarray(d).to_numpy() @ r.v.to_numpy(), r.v.to_numpy() * r.w.to_numpy(), atol=1e-11
    )


def test_partial_svd():
    m = ss.random(300, 120, density=0.05, random_state=11).tocsr()
    u, s, vh = np.linalg.svd(m.toarray(), full_matrices=False)
    r = L.partial_svd(to_pyst(m), 5, rng=pyst.random.Generator(12))
    assert isinstance(r, L.results.PartialSVD) and r.converged
    assert np.allclose(r.s.to_numpy(), s[:5], atol=1e-12)
    assert np.all(np.diff(r.s.to_numpy()) <= 0)
    uu, vv = r.u.to_numpy(), r.vh.to_numpy()
    assert np.allclose(m @ vv.T, uu * r.s.to_numpy(), atol=1e-12)
    assert np.allclose(uu.T @ uu, np.eye(5), atol=1e-12)
    g = np.random.default_rng(13)
    q1 = np.linalg.qr(g.standard_normal((200, 60)))[0]
    q2 = np.linalg.qr(g.standard_normal((90, 60)))[0]
    decay = 0.7 ** np.arange(60)
    low = (q1 * decay) @ q2.T  # singular values 0.7^i
    rnd = L.partial_svd(pyst.asarray(low), 5, method="randomized", rng=pyst.random.Generator(13))
    assert np.allclose(rnd.s.to_numpy(), decay[:5], rtol=1e-6)
    uu = rnd.u.to_numpy()
    assert np.allclose(uu.T @ uu, np.eye(5), atol=1e-12)
    c = ss.random(80, 150, density=0.05, random_state=14) + 1j * ss.random(
        80, 150, density=0.05, random_state=15
    )
    rc = L.partial_svd(to_pyst(c), 3, rng=pyst.random.Generator(16))
    assert np.allclose(
        rc.s.to_numpy(), np.linalg.svd(c.toarray(), compute_uv=False)[:3], atol=1e-12
    )
    d = L.partial_svd(pyst.asarray(m.toarray()), 2, rng=pyst.random.Generator(17))
    assert np.allclose(d.s.to_numpy(), s[:2], atol=1e-12)


def test_errors(lap):
    a = to_pyst(lap)
    with pytest.raises(ValueError, match="k must"):
        eigh(a, 0)
    with pytest.raises(ValueError, match="which"):
        eigh(a, 2, which="largest_real")
    with pytest.raises(ValueError, match="which"):
        L.partial_eig(a, 2, which="largest")
    with pytest.raises(ValueError, match="real"):
        eigh(a, 2, sigma=1j)
    with pytest.raises(ValueError, match="method"):
        L.partial_svd(a, 2, method="arpack")
    with pytest.raises(ValueError, match="randomized"):
        L.partial_svd(a, 2, oversamples=5)
    with pytest.raises(TypeError, match="adjoint"):
        L.partial_svd(S.LinearOperator((5, 5), lambda x: x, dtype="float64"), 1)
    with pytest.warns(pyst.warnings.ConvergenceWarning):
        r = eigh(a, 3, max_iter=1, rng=pyst.random.Generator(1))
    assert r.converged is False


def test_invariant_subspaces():
    # Krylov spaces that close before k vectors exist (identity, few distinct values).
    def g():
        return pyst.random.Generator(1)

    eye = to_pyst(ss.eye(100).tocsr())
    r = eigh(eye, 4, rng=g())
    assert r.converged and np.allclose(r.w.to_numpy(), 1.0, atol=1e-12)
    v = r.v.to_numpy()
    assert np.allclose(v.T @ v, np.eye(4), atol=1e-12)
    assert np.allclose(eigh(eye, 3, sigma=0.5, rng=g()).w.to_numpy(), 1.0, atol=1e-12)
    assert np.allclose(eigh(pyst.asarray(2 * np.eye(60)), 3, rng=g()).w.to_numpy(), 2.0)
    two = to_pyst(ss.diags(np.r_[np.ones(50), 2 * np.ones(50)]).tocsr())
    assert np.allclose(L.partial_eig(two, 3, rng=g()).w.to_numpy(), 2.0, atol=1e-12)
    assert np.allclose(L.partial_eig(eye, 3, rng=g()).w.to_numpy(), 1.0, atol=1e-12)
    assert np.allclose(L.partial_svd(eye, 3, rng=g()).s.to_numpy(), 1.0, atol=1e-12)
    low = to_pyst(ss.diags(np.r_[3.0, 2.0, np.zeros(48)]).tocsr())
    assert np.allclose(L.partial_svd(low, 4, rng=g()).s.to_numpy(), [3, 2, 0, 0], atol=1e-12)


def test_zero_singular_values():
    for m in (np.zeros((6, 4)), np.diag([3.0, 2.0, 0.0, 0.0, 0.0])):
        r = L.partial_svd(pyst.asarray(m), 3, rng=pyst.random.Generator(1))
        u, s, vh = r.u.to_numpy(), r.s.to_numpy(), r.vh.to_numpy()
        assert np.allclose(u.T @ u, np.eye(3), atol=1e-14)
        assert np.allclose(vh @ vh.T, np.eye(3), atol=1e-14)
        assert np.allclose(m @ vh.T, u * s, atol=1e-14)
        assert np.allclose(m.T @ u, vh.T * s, atol=1e-14)


def test_options_of_one_mode(lap):
    a = to_pyst(lap)
    with pytest.raises(ValueError, match="which does not apply with sigma"):
        eigh(a, 2, which="largest", sigma=0.0)
    with pytest.raises(ValueError, match="lanczos"):
        L.partial_svd(a, 2, method="randomized", v0=pyst.asarray(np.ones(400)))
    with pytest.raises(ValueError, match="randomized"):
        L.partial_svd(a, 2, oversamples=10)
    with pytest.raises(TypeError, match="which"):
        eigh(a, 2, which=1)


def test_empty_batch():
    r = eigh(pyst.zeros((0, 5, 5)), 1)
    assert r.w.shape == (0, 1) and r.v.shape == (0, 5, 1) and r.converged.shape == (0,)
    assert r.w.dtype == pyst.float64 and r.v.dtype == pyst.float64
    g = L.partial_eig(pyst.zeros((2, 0, 4, 4), dtype=pyst.float32), 2)
    assert g.w.shape == (2, 0, 2) and g.v.shape == (2, 0, 4, 2) and g.w.dtype == pyst.complex64
    s = L.partial_svd(pyst.zeros((0, 6, 4)), 2)
    assert s.u.shape == (0, 6, 2) and s.s.shape == (0, 2) and s.vh.shape == (0, 2, 4)
    with pytest.raises(ValueError, match="k must"):
        eigh(pyst.zeros((0, 5, 5)), 6)


def test_singular_dense_shift():
    a = pyst.asarray(np.diag([1.0, 2.0, 3.0, 4.0]))
    with pytest.raises(pyst.LinAlgError, match="singular"):
        eigh(a, 1, sigma=2.0)
    with pytest.raises(pyst.LinAlgError, match="singular"):
        L.partial_eig(a, 1, sigma=3.0)


def test_option_types_and_limits(lap):
    a = to_pyst(lap)
    with pytest.raises(TypeError, match="rtol"):
        eigh(a, 2, rtol="x")
    with pytest.raises(TypeError, match="rtol"):
        eigh(a, 2, rtol=True)
    with pytest.raises(ValueError, match="rtol"):
        eigh(a, 2, rtol=-1.0)
    with pytest.raises(ValueError, match="max_iter must be at least 1"):
        eigh(a, 2, max_iter=0)
    with pytest.raises(TypeError, match="sigma"):
        eigh(a, 2, sigma="x")
    with pytest.raises(TypeError, match="structure"):
        L.partial_eig(a, 2, structure=1)
    with pytest.raises(TypeError, match="method"):
        L.partial_svd(a, 2, method=None)
    with pytest.raises(ValueError, match="oversamples must be at least 0"):
        L.partial_svd(a, 2, method="randomized", oversamples=-1)
    with pytest.warns(pyst.warnings.ConvergenceWarning, match=r"^partial_eig: 1 of 1 matrices"):
        eigh(a, 3, rtol=0, max_iter=1, rng=pyst.random.Generator(1))
