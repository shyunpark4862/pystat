# SPDX-License-Identifier: MIT
"""factorize, refactorize, factor_solve, factor_logdet and the Factor object."""

import copy
import pickle

import numpy as np
import pytest
import scipy.sparse as ss

import pystat as pyst

S = pyst.sparse


def to_pyst(m, format="csc"):
    m = m.tocsc() if format == "csc" else m.tocsr()
    m.sum_duplicates()
    m.sort_indices()
    return S.from_components(
        pyst.asarray(m.data),
        pyst.asarray(m.indices),
        pyst.asarray(m.indptr.astype(np.int64)),
        m.shape,
        format=format,
    )


@pytest.fixture
def spd():
    r = ss.random(60, 60, density=0.08, random_state=3)
    return (r @ r.T + ss.eye(60)).tocsc()


def test_solve_and_logdet(spd):
    rng = np.random.default_rng(1)
    exact = float(np.sum(np.log(np.linalg.eigvalsh(spd.toarray()))))
    for format in ("csc", "csr"):
        for ordering in ("default", "amd", "natural"):
            f = S.factorize(to_pyst(spd, format), kind="cholesky", ordering=ordering)
            b = rng.standard_normal(60)
            x = S.factor_solve(f, pyst.asarray(b)).to_numpy()
            assert np.allclose(spd @ x, b, rtol=1e-12, atol=1e-12)
            bb = rng.standard_normal((60, 3))
            assert np.allclose(spd @ S.factor_solve(f, pyst.asarray(bb)).to_numpy(), bb)
            assert np.allclose(
                spd.T @ S.factor_solve(f, pyst.asarray(b), transpose=True).to_numpy(), b
            )
            ld = S.factor_logdet(f)
            assert ld.sign == 1.0
            assert np.isclose(ld.log_abs_det, exact, rtol=1e-12)
            assert f.ordering == ("amd" if ordering == "default" else ordering)


def test_only_the_lower_triangle_is_read(spd):
    upper_noise = ss.triu(ss.random(60, 60, density=0.05, random_state=4), k=1)
    f = S.factorize(to_pyst(spd + upper_noise), kind="cholesky")
    b = np.ones(60)
    assert np.allclose(spd @ S.factor_solve(f, pyst.asarray(b)).to_numpy(), b)


def test_complex_hermitian():
    rng = np.random.default_rng(2)
    r = ss.random(50, 50, density=0.1, random_state=5) + 1j * ss.random(
        50, 50, density=0.1, random_state=6
    )
    m = (r @ r.conj().T + ss.eye(50)).tocsc()
    f = S.factorize(to_pyst(m), kind="cholesky")
    assert f.dtype == pyst.complex128
    b = rng.standard_normal(50) + 1j * rng.standard_normal(50)
    assert np.allclose(m @ S.factor_solve(f, pyst.asarray(b)).to_numpy(), b)
    # transpose=True solves with a^H, which is a for a Hermitian matrix.
    y = S.factor_solve(f, pyst.asarray(b), transpose=True).to_numpy()
    assert np.allclose(m.conj().T @ y, b)
    assert isinstance(S.factor_logdet(f).sign, complex)


def test_dtypes(spd):
    a = to_pyst(spd)
    assert S.factorize(a.astype(pyst.float32), kind="cholesky").dtype == pyst.float32
    f = S.factorize(a, kind="cholesky")
    assert S.factor_solve(f, pyst.asarray(np.ones(60, np.float32))).dtype == pyst.float64
    assert S.factor_solve(f, pyst.asarray(np.ones(60) + 0j)).dtype == pyst.complex128
    assert S.factor_solve(f, pyst.asarray(np.ones(60, np.int64))).dtype == pyst.float64
    i = to_pyst((spd * 10).astype(np.int64) + ss.eye(60, dtype=np.int64) * 1000)
    assert S.factorize(i, kind="cholesky").dtype == pyst.float64


def test_refactorize(spd):
    a = to_pyst(spd)
    f = S.factorize(a, kind="cholesky")
    g = S.refactorize(f, a * 3.0)
    b = np.ones(60)
    assert np.allclose(3 * (spd @ S.factor_solve(g, pyst.asarray(b)).to_numpy()), b)
    assert np.allclose(spd @ S.factor_solve(f, pyst.asarray(b)).to_numpy(), b)
    with pytest.raises(ValueError, match="pattern"):
        S.refactorize(f, to_pyst(spd + ss.eye(60, k=5) * 0.0 + ss.eye(60, k=7) * 1e-3))
    with pytest.raises(ValueError, match="pattern"):
        S.refactorize(f, a.asformat("csr"))


def test_factor_object(spd):
    f = S.factorize(to_pyst(spd), kind="cholesky")
    assert f.kind == "cholesky" and f.shape == (60, 60) and f.nnz > 0
    assert "Factor cholesky, 60 x 60" in repr(f)
    b = pyst.asarray(np.ones(60))
    for g in (pickle.loads(pickle.dumps(f)), copy.deepcopy(f)):
        assert np.array_equal(S.factor_solve(g, b).to_numpy(), S.factor_solve(f, b).to_numpy())
    with pytest.raises(AttributeError):
        _ = f.solve


def test_errors(spd):
    a = to_pyst(spd)
    with pytest.raises(pyst.LinAlgError, match="not positive definite"):
        S.factorize(to_pyst(spd - ss.eye(60) * 100), kind="cholesky")
    with pytest.raises(ValueError, match="square"):
        S.factorize(S.random((3, 4), 0.5), kind="cholesky")
    with pytest.raises(ValueError, match="kind"):
        S.factorize(a, kind="cholesky_like")
    with pytest.raises(ValueError, match="ordering"):
        S.factorize(a, kind="cholesky", ordering="colamd")
    with pytest.raises(ValueError, match="ordering"):
        S.factorize(a, kind="cholesky", ordering="metis")
    with pytest.raises(TypeError, match="expected a str for 'kind'"):
        S.factorize(a, kind=None)
    with pytest.raises(TypeError, match="expected a str for 'kind'"):
        S.incomplete_factorize(a, kind=1)
    f = S.factorize(a, kind="cholesky")
    with pytest.raises(ValueError, match="rows"):
        S.factor_solve(f, pyst.asarray(np.ones(5)))
    with pytest.raises(TypeError, match="Factor"):
        S.factor_solve(a, pyst.asarray(np.ones(60)))


def kkt(n, m, seed):
    h = ss.random(n, n, density=0.05, random_state=seed)
    h = h @ h.T + ss.eye(n)
    a = ss.random(m, n, density=0.1, random_state=seed + 1)
    return ss.bmat([[h, a.T], [a, None]]).tocsc()


def test_ldlt_indefinite():
    rng = np.random.default_rng(4)
    m = kkt(120, 40, 1)
    for format in ("csc", "csr"):
        f = S.factorize(to_pyst(m, format), kind="ldlt")
        assert f.kind == "ldlt"
        b = rng.standard_normal((160, 2))
        assert np.allclose(m @ S.factor_solve(f, pyst.asarray(b)).to_numpy(), b, atol=1e-10)
        with np.errstate(all="ignore"):
            with np.errstate(all="ignore"):
                sign, exact = np.linalg.slogdet(m.toarray())
        ld = S.factor_logdet(f)
        assert ld.sign == sign and np.isclose(ld.log_abs_det, exact, rtol=1e-12)
        g = pickle.loads(pickle.dumps(f))
        assert np.array_equal(
            S.factor_solve(g, pyst.asarray(b)).to_numpy(),
            S.factor_solve(f, pyst.asarray(b)).to_numpy(),
        )
        h = S.refactorize(f, to_pyst(m * 2.0, format))
        assert np.allclose(2 * (m @ S.factor_solve(h, pyst.asarray(b)).to_numpy()), b, atol=1e-10)


def test_ldlt_needs_two_by_two_pivots():
    m = ss.csc_matrix(np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 2.0], [0.0, 2.0, 0.0]]) + np.eye(3) * 0)
    m = (m + ss.csc_matrix(np.diag([0.0, 0.0, 1e-3]))).tocsc()
    f = S.factorize(to_pyst(m), kind="ldlt")
    b = np.array([1.0, 2.0, 3.0])
    assert np.allclose(m @ S.factor_solve(f, pyst.asarray(b)).to_numpy(), b)


def test_ldlt_complex_hermitian():
    rng = np.random.default_rng(5)
    r = ss.random(80, 80, density=0.05, random_state=3) + 1j * ss.random(
        80, 80, density=0.05, random_state=4
    )
    m = (r + r.conj().T + ss.eye(80) * 0.01).tocsc()
    f = S.factorize(to_pyst(m), kind="ldlt")
    b = rng.standard_normal(80) + 1j * rng.standard_normal(80)
    assert np.allclose(m @ S.factor_solve(f, pyst.asarray(b)).to_numpy(), b, atol=1e-10)
    assert np.allclose(
        m.conj().T @ S.factor_solve(f, pyst.asarray(b), transpose=True).to_numpy(), b, atol=1e-10
    )


def test_ldlt_singular():
    with pytest.raises(pyst.LinAlgError, match="singular"):
        S.factorize(to_pyst(ss.csc_matrix(np.ones((2, 2)))), kind="ldlt")


def test_lu_general():
    rng = np.random.default_rng(6)
    m = (ss.random(200, 200, density=0.03, random_state=8) + ss.eye(200) * 0.2).tocsc()
    with np.errstate(all="ignore"):
        sign, exact = np.linalg.slogdet(m.toarray())
    for format in ("csc", "csr"):
        for ordering in ("default", "colamd", "amd", "natural"):
            f = S.factorize(to_pyst(m, format), kind="lu", ordering=ordering)
            assert f.kind == "lu" and f.ordering == (
                "colamd" if ordering == "default" else ordering
            )
            b = rng.standard_normal((200, 2))
            assert np.allclose(m @ S.factor_solve(f, pyst.asarray(b)).to_numpy(), b, atol=1e-10)
            assert np.allclose(
                m.T @ S.factor_solve(f, pyst.asarray(b), transpose=True).to_numpy(), b, atol=1e-10
            )
            ld = S.factor_logdet(f)
            assert ld.sign == sign and np.isclose(ld.log_abs_det, exact, rtol=1e-12)


def test_lu_pivoting_and_complex():
    p = ss.csc_matrix(np.eye(5)[[2, 0, 4, 1, 3]])
    f = S.factorize(to_pyst(p), kind="lu")
    b = np.arange(5.0)
    assert np.allclose(p @ S.factor_solve(f, pyst.asarray(b)).to_numpy(), b)
    assert S.factor_logdet(f).sign == np.linalg.det(p.toarray())
    rng = np.random.default_rng(7)
    m = (
        ss.random(80, 80, density=0.05, random_state=9)
        + 1j * ss.random(80, 80, density=0.05, random_state=10)
        + ss.eye(80)
    ).tocsc()
    f = S.factorize(to_pyst(m), kind="lu")
    z = rng.standard_normal(80) + 1j * rng.standard_normal(80)
    assert np.allclose(m @ S.factor_solve(f, pyst.asarray(z)).to_numpy(), z)
    assert np.allclose(
        m.conj().T @ S.factor_solve(f, pyst.asarray(z), transpose=True).to_numpy(), z
    )
    ld = S.factor_logdet(f)
    with np.errstate(all="ignore"):
        sign, exact = np.linalg.slogdet(m.toarray())
    assert abs(ld.sign - sign) < 1e-12 and np.isclose(ld.log_abs_det, exact)
    g = S.refactorize(f, to_pyst(m * 2.0))
    assert np.allclose(2 * (m @ S.factor_solve(g, pyst.asarray(z)).to_numpy()), z)
    h = pickle.loads(pickle.dumps(f))
    assert np.array_equal(
        S.factor_solve(h, pyst.asarray(z)).to_numpy(), S.factor_solve(f, pyst.asarray(z)).to_numpy()
    )


@pytest.mark.parametrize(
    ("stencil", "delays"), [((-0.3, 2.0, -1.7), False), ((-1.5, 1.0, -0.5), True)]
)
def test_lu_multifrontal(stencil, delays):
    # A grid has a symmetric pattern: the default LU is multifrontal on AMD of a + a^T. Strong
    # convection puts the largest entries off the diagonal, so pivots are delayed up the tree.
    g = 20
    t = ss.diags(list(stencil), [-1, 0, 1], shape=(g, g))
    m = (ss.kron(ss.eye(g), t) + ss.kron(t, ss.eye(g)) + 0.01 * ss.eye(g * g)).tocsc()
    n = g * g
    rng = np.random.default_rng(8)
    with np.errstate(all="ignore"):
        sign, exact = np.linalg.slogdet(m.toarray())
    for format in ("csc", "csr"):
        f = S.factorize(to_pyst(m, format), kind="lu")
        assert f.ordering == "amd"
        state = f.__getstate__()
        # The column order of the numeric phase (the last part) against the analysis's.
        assert np.any(state[-1][7].to_numpy() != state[8].to_numpy()) == delays
        b = rng.standard_normal((n, 3))
        for transpose in (False, True):
            x = S.factor_solve(f, pyst.asarray(b), transpose=transpose).to_numpy()
            op = m.T if transpose else m
            backward = np.linalg.norm(op @ x - b) / (
                abs(op).sum(axis=1).max() * np.linalg.norm(x) + np.linalg.norm(b)
            )
            assert backward < n * np.finfo(float).eps
        ld = S.factor_logdet(f)
        assert ld.sign == sign and np.isclose(ld.log_abs_det, exact, rtol=1e-10)
        h = S.refactorize(f, to_pyst(m * 3.0, format))
        y = S.factor_solve(h, pyst.asarray(b)).to_numpy()
        assert np.allclose(S.factor_solve(f, pyst.asarray(b)).to_numpy(), 3 * y, rtol=1e-6)
        p = pickle.loads(pickle.dumps(f))
        assert np.array_equal(
            S.factor_solve(p, pyst.asarray(b)).to_numpy(),
            S.factor_solve(f, pyst.asarray(b)).to_numpy(),
        )


def test_saved_state_is_checked():
    m = (ss.random(50, 50, density=0.05, random_state=4) + ss.eye(50)).tocsc()
    f = S.factorize(to_pyst(m), kind="lu", ordering="colamd")
    state = list(f.__getstate__())

    def restore(s):
        g = type(f).__new__(type(f))
        g.__setstate__(tuple(s))
        return g

    b = pyst.asarray(np.arange(50.0))
    assert np.array_equal(
        S.factor_solve(restore(state), b).to_numpy(), S.factor_solve(f, b).to_numpy()
    )
    # The arrays of the analysis are checked: a dtype or dimension that does not match, or an
    # object that is not an array, is a ValueError, never a read past the end.
    for i, bad in [
        (8, state[8].astype(pyst.int64)),
        (9, state[9].astype(pyst.int32)),
        (17, pyst.zeros((2, 2), dtype=pyst.int64)),
        (14, [1, 2, 3]),
        (-1, tuple(state[-1][:7])),
    ]:
        broken = list(state)
        broken[i] = bad
        with pytest.raises(ValueError, match="Factor"):
            restore(broken)


def test_lu_singular():
    with pytest.raises(pyst.LinAlgError, match="singular"):
        S.factorize(to_pyst(ss.csc_matrix(np.array([[1.0, 2.0], [2.0, 4.0]]))), kind="lu")


def test_qr_least_squares_and_minimum_norm():
    rng = np.random.default_rng(8)
    for shape in ((120, 50), (50, 120), (60, 60)):
        m = (ss.random(*shape, density=0.05, random_state=11) + ss.eye(*shape)).tocsc()
        dense = m.toarray()
        for format in ("csc", "csr"):
            f = S.factorize(to_pyst(m, format), kind="qr")
            assert f.kind == "qr" and f.shape == shape and f.ordering == "colamd"
            b = rng.standard_normal((shape[0], 2))
            c = rng.standard_normal((shape[1], 2))
            x = S.factor_solve(f, pyst.asarray(b)).to_numpy()
            assert np.allclose(x, np.linalg.lstsq(dense, b, rcond=None)[0], atol=1e-10)
            y = S.factor_solve(f, pyst.asarray(c), transpose=True).to_numpy()
            assert np.allclose(y, np.linalg.lstsq(dense.T, c, rcond=None)[0], atol=1e-10)
    m = (ss.random(40, 40, density=0.1, random_state=12) + ss.eye(40)).tocsc()
    with np.errstate(all="ignore"):
        sign, exact = np.linalg.slogdet(m.toarray())
    ld = S.factor_logdet(S.factorize(to_pyst(m), kind="qr"))
    assert ld.sign == sign and np.isclose(ld.log_abs_det, exact, rtol=1e-12)


def test_qr_complex_and_errors():
    rng = np.random.default_rng(9)
    m = (
        ss.random(70, 40, density=0.05, random_state=13)
        + 1j * ss.random(70, 40, density=0.05, random_state=14)
        + ss.eye(70, 40)
    ).tocsc()
    f = S.factorize(to_pyst(m), kind="qr")
    b = rng.standard_normal(70) + 1j * rng.standard_normal(70)
    assert np.allclose(
        S.factor_solve(f, pyst.asarray(b)).to_numpy(),
        np.linalg.lstsq(m.toarray(), b, rcond=None)[0],
        atol=1e-10,
    )
    g = pickle.loads(pickle.dumps(f))
    assert np.array_equal(
        S.factor_solve(g, pyst.asarray(b)).to_numpy(), S.factor_solve(f, pyst.asarray(b)).to_numpy()
    )
    with pytest.raises(pyst.LinAlgError, match="rank deficient"):
        S.factorize(
            to_pyst(ss.csc_matrix(np.array([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]]))), kind="qr"
        )
    with pytest.raises(ValueError, match="square"):
        S.factor_logdet(f)
    with pytest.raises(ValueError, match="rows"):
        S.factor_solve(f, pyst.asarray(np.ones(40)))


def test_qr_many_fronts():
    # A grid large enough for parallel subtrees, tiled panels and Accelerate fronts: least
    # squares, minimum norm and a structurally missing column.
    k = 60
    one = ss.diags([-np.ones(k - 1), 4 * np.ones(k), -1.3 * np.ones(k - 1)], [-1, 0, 1])
    grid = (ss.kron(one, ss.eye(k)) + ss.kron(ss.eye(k), one)).tocsc()
    tall = ss.vstack([grid, ss.eye(k * k)]).tocsc()
    rng = np.random.default_rng(31)
    b = rng.standard_normal(tall.shape[0])
    f = S.factorize(to_pyst(tall), kind="qr")
    x = S.factor_solve(f, pyst.asarray(b)).to_numpy()
    normal = tall.T @ (tall @ x - b)
    assert np.linalg.norm(normal) <= 1e-12 * np.linalg.norm(tall.T @ b)
    c = rng.standard_normal(k * k)
    y = S.factor_solve(f, pyst.asarray(c), transpose=True).to_numpy()
    assert np.allclose(tall.T @ y, c, atol=1e-10)
    assert np.allclose(y, np.linalg.lstsq(tall.T.toarray(), c, rcond=None)[0], atol=1e-10)
    for threads in (1, 3):
        before = pyst.get_num_threads()
        pyst.set_num_threads(threads)
        try:
            g = S.factorize(to_pyst(tall), kind="qr")
        finally:
            pyst.set_num_threads(before)
        assert np.array_equal(S.factor_solve(g, pyst.asarray(b)).to_numpy(), x)
    missing = grid.tolil()
    missing[:, 7] = 0
    with pytest.raises(pyst.LinAlgError, match="column 7 depends"):
        S.factorize(to_pyst(ss.csc_matrix(missing)), kind="qr")


@pytest.mark.parametrize("kind", ["cholesky", "ldlt", "lu", "qr"])
def test_empty_matrix(kind):
    e = S.from_dense(pyst.zeros((0, 0)))
    f = S.factorize(e, kind=kind)
    assert S.factor_solve(f, pyst.zeros((0,))).shape == (0,)
    assert tuple(S.factor_logdet(f)) == (1.0, 0.0)
    for structure in ("positive_definite", "hermitian", "symmetric", "general"):
        assert pyst.linalg.solve(e, pyst.zeros((0,)), structure=structure).shape == (0,)


def test_factor_lives_in_results(spd):
    f = S.factorize(to_pyst(spd), kind="cholesky")
    assert isinstance(f, S.results.Factor)
    assert not hasattr(S, "Factor")


def test_one_shot_errors_name_the_function():
    singular = to_pyst(ss.csc_matrix(np.array([[1.0, 2.0], [2.0, 4.0]])))
    with pytest.raises(pyst.LinAlgError, match="^solve:"):
        pyst.linalg.solve(singular, pyst.asarray(np.ones(2)))


def test_dense_only_functions_point_to_to_dense(spd):
    a = to_pyst(spd)
    for f in (pyst.median, pyst.sort, pyst.cumsum, pyst.linalg.det):
        with pytest.raises(TypeError, match="to_dense"):
            f(a)
    with pytest.raises(TypeError, match="^median:"):
        pyst.median(a)


def test_no_mixing_with_numpy(spd):
    a = to_pyst(spd)
    with pytest.raises(TypeError):
        np.ones(spd.shape) * a


def test_transpose_solves_with_the_conjugate_transpose_of_complex_input():
    # transpose=True means a^H for complex a, as dense solve does.
    rng = np.random.default_rng(14)
    n = 40
    r = ss.random(n, n, density=0.15, random_state=15) + 1j * ss.random(
        n, n, density=0.15, random_state=16
    )
    general = (r + 4 * ss.eye(n)).tocsc()
    hermitian = (r @ r.conj().T + n * ss.eye(n)).tocsc()
    b = rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2))
    cases = [
        (general, S.factorize(to_pyst(general), kind="lu")),
        (general, S.factorize(to_pyst(general), kind="qr")),
        (hermitian, S.factorize(to_pyst(hermitian), kind="cholesky")),
        (hermitian, S.factorize(to_pyst(hermitian), kind="ldlt")),
        (hermitian, S.incomplete_factorize(to_pyst(hermitian), kind="cholesky")),
    ]
    for m, f in cases:
        dense = pyst.linalg.solve(pyst.asarray(m.toarray()), pyst.asarray(b), transpose=True)
        x = S.factor_solve(f, pyst.asarray(b), transpose=True).to_numpy()
        if f.kind.startswith("incomplete"):
            # IC(0) is inexact on this pattern; its transposed solve equals the plain one.
            assert np.array_equal(x, S.factor_solve(f, pyst.asarray(b)).to_numpy())
            continue
        assert np.allclose(x, dense.to_numpy(), atol=1e-12), f.kind
    # ILU(0) is complete on a tridiagonal pattern.
    t = ss.diags(
        [rng.standard_normal(n - 1) + 1j, 4.0 + 2j * rng.standard_normal(n), 1j - 1.5],
        [-1, 0, 1],
        shape=(n, n),
    ).tocsr()
    f = S.incomplete_factorize(to_pyst(t))
    dense = pyst.linalg.solve(pyst.asarray(t.toarray()), pyst.asarray(b), transpose=True)
    x = S.factor_solve(f, pyst.asarray(b), transpose=True).to_numpy()
    assert np.allclose(x, dense.to_numpy(), atol=1e-12)
