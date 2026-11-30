# SPDX-License-Identifier: MIT
"""pystat.linalg: empty and non-finite input, strided views, ConditioningWarning, batches."""

import warnings

import numpy as np
import pytest

import pystat as pyst
from pystat.warnings import ConditioningWarning

L = pyst.linalg


def arr(x):
    return pyst.asarray(np.asarray(x))


@pytest.fixture
def rng():
    return np.random.default_rng(61)


E = np.zeros((0, 0))
Z = np.zeros(0)

# Every function on 0 x 0 input: an empty result, no error and no LAPACK message.
EMPTY = {
    "solve": lambda: L.solve(arr(E), arr(Z)),
    "solve symmetric": lambda: L.solve(arr(E), arr(Z), structure="symmetric"),
    "solve positive definite": lambda: L.solve(arr(E), arr(Z), structure="positive_definite"),
    "solve lower": lambda: L.solve(arr(E), arr(Z), structure="lower"),
    "inv": lambda: L.inv(arr(E)),
    "inv upper": lambda: L.inv(arr(E), structure="upper"),
    "lu": lambda: L.lu(arr(E)),
    "lu_solve": lambda: L.lu_solve(arr(E), arr(np.zeros(0, dtype=np.int64)), arr(Z)),
    "cholesky": lambda: L.cholesky(arr(E)),
    "cholesky pivoted": lambda: L.cholesky(arr(E), pivoting=True),
    "cholesky_solve": lambda: L.cholesky_solve(arr(E), arr(Z)),
    "cholesky_update": lambda: L.cholesky_update(arr(E), arr(Z)),
    "qr": lambda: L.qr(arr(E)),
    "svd": lambda: L.svd(arr(E)),
    "eig": lambda: L.eig(arr(E)),
    "eig hermitian": lambda: L.eig(arr(E), structure="hermitian"),
    "least_squares": lambda: L.least_squares(arr(E), arr(Z)),
    "pinv": lambda: L.pinv(arr(E)),
    "matrix_power": lambda: L.matrix_power(arr(E), 5),
    "matrix_power negative": lambda: L.matrix_power(arr(E), -2),
    "ldl": lambda: L.ldl(arr(E)),
    "hessenberg": lambda: L.hessenberg(arr(E)),
    "schur": lambda: L.schur(arr(E)),
    "qz": lambda: L.qz(arr(E), arr(E)),
    "polar": lambda: L.polar(arr(E)),
    "expm": lambda: L.expm(arr(E)),
    "sqrtm": lambda: L.sqrtm(arr(E)),
    "logm": lambda: L.logm(arr(E)),
    "solve_sylvester": lambda: L.solve_sylvester(arr(E), arr(E), arr(E)),
    "solve_lyapunov": lambda: L.solve_lyapunov(arr(E), arr(E)),
    "solve_lyapunov discrete": lambda: L.solve_lyapunov(arr(E), arr(E), discrete=True),
    "solve_riccati": lambda: L.solve_riccati(arr(E), arr(E), arr(E), arr(E)),
    "toeplitz": lambda: L.toeplitz(arr(Z)),
    "hankel": lambda: L.hankel(arr(Z)),
    "circulant": lambda: L.circulant(arr(Z)),
    "solve_toeplitz": lambda: L.solve_toeplitz(arr(Z), arr(Z), arr(Z)),
    "solve_banded": lambda: L.solve_banded(
        arr(np.zeros((3, 0))), arr(Z), lower_bandwidth=1, upper_bandwidth=1
    ),
    "null_space": lambda: L.null_space(arr(E)),
    "eig_tridiagonal": lambda: L.eig_tridiagonal(arr(Z), arr(Z)),
    "kron": lambda: L.kron(arr(E), arr(E)),
}


@pytest.mark.parametrize("name", sorted(EMPTY))
def test_empty_matrices(name, capfd):
    EMPTY[name]()
    assert capfd.readouterr().err == ""


def test_empty_values():
    assert L.det(arr(E)) == 1.0
    assert tuple(L.logdet(arr(E))) == (1.0, 0.0)
    assert L.trace(arr(E)) == 0.0 and L.rank(arr(E)) == 0
    # An empty matrix and its inverse have norm 0: every condition number is 0.
    for o in (2, 1, np.inf, "fro"):
        assert L.cond(arr(E), ord=o) == 0.0
    assert L.cond(arr(E), ord=1, estimate=True) == 0.0
    # An empty batch keeps its shapes.
    w, v = L.eig(arr(np.zeros((0, 3, 3))), structure="hermitian")
    assert w.shape == (0, 3) and v.shape == (0, 3, 3)
    q, r = L.qr_update(*L.qr(arr(np.zeros((0, 4, 3)))), arr(np.zeros((0, 4))), arr(np.zeros(3)))
    assert q.shape == (0, 4, 3) and r.shape == (0, 3, 3)


NAN = np.array([[4.0, 1.0, 0.0], [1.0, np.nan, 1.0], [0.0, 1.0, 4.0]])

# Factorizations, decompositions and solves raise LinAlgError naming the function.
NON_FINITE = {
    "solve": lambda a: L.solve(a, arr(np.ones(3))),
    "solve symmetric": lambda a: L.solve(a, arr(np.ones(3)), structure="symmetric"),
    "solve positive definite": lambda a: L.solve(a, arr(np.ones(3)), structure="positive_definite"),
    "solve lower": lambda a: L.solve(a, arr(np.ones(3)), structure="lower"),
    "inv": L.inv,
    "inv symmetric": lambda a: L.inv(a, structure="symmetric"),
    "det": L.det,
    "logdet": L.logdet,
    "lu": L.lu,
    "cholesky": L.cholesky,
    "qr": L.qr,
    "svd": L.svd,
    "eig": L.eig,
    "least_squares": lambda a: L.least_squares(a, arr(np.ones(3))),
    "rank": L.rank,
    "pinv": L.pinv,
    "cond": L.cond,
    "ldl": L.ldl,
    "hessenberg": L.hessenberg,
    "schur": L.schur,
    "polar": L.polar,
    "null_space": L.null_space,
    "expm": L.expm,
    "sqrtm": L.sqrtm,
    "logm": L.logm,
    "solve_sylvester": lambda a: L.solve_sylvester(a, a, a),
    "solve_lyapunov": lambda a: L.solve_lyapunov(a, a),
    "solve_lyapunov discrete": lambda a: L.solve_lyapunov(a, a, discrete=True),
    "solve_riccati": lambda a: L.solve_riccati(a, a, a, a),
    "solve_banded": lambda a: L.solve_banded(
        a, arr(np.ones(3)), lower_bandwidth=1, upper_bandwidth=1
    ),
}


@pytest.mark.parametrize("name", sorted(NON_FINITE))
def test_non_finite_input(name):
    function = name.split()[0]
    for bad in (np.nan, np.inf):
        a = NAN.copy()
        a[1, 1] = bad
        with pytest.raises(pyst.LinAlgError, match=f"^{function}: .*nan or inf"):
            NON_FINITE[name](arr(a))


def test_non_finite_propagates_where_nothing_is_factored():
    a = arr(NAN)
    assert np.isnan(L.matrix_norm(a))
    for order in (1, np.inf):
        for i in range(2):
            m = np.ones((3, 3))
            m[i, i] = np.nan
            assert np.isnan(L.matrix_norm(arr(m), ord=order))
    assert np.isnan(L.vector_norm(arr(np.r_[np.ones(20), np.nan, np.ones(3)]), ord=np.inf))
    assert np.isnan(L.trace(a))
    assert np.isnan(L.matrix_power(a, 2).to_numpy()).any()
    # nan in the right-hand side only reaches its own column.
    x = L.solve(arr(np.eye(2)), arr([[1.0, np.nan], [2.0, 3.0]])).to_numpy()
    assert np.array_equal(x[:, 0], [1.0, 2.0]) and np.isnan(x[0, 1])


def _values(x):
    return x.to_numpy() if hasattr(x, "to_numpy") else np.asarray(x)


@pytest.mark.parametrize("n", [8, 40])
def test_views(rng, n):
    # Strided and reversed views give the bits of their contiguous copies. A column-major view
    # (a transposed C-order matrix) is factored as it lies where that is faster, which may round
    # differently (conventions section 8): its results meet the backward-error contracts and agree
    # with those of the copy within the forward error the contracts imply, 2 n eps cond_1(a)
    # relative to the largest entry. Kernels that copy it into the same column-major buffer as a
    # C-order matrix (qr, lu, the tall svd) keep the bits.
    eps = np.finfo(np.float64).eps
    base = rng.standard_normal((n, n)) + n * np.eye(n)
    spd = base @ base.T
    b = arr(np.ones(n))
    same = (
        lambda m: L.svd(m).s,
        lambda m: L.eig(m).w,
        lambda m: L.qr(m).r,
        lambda m: L.lu(m).u,
        L.expm,
        lambda m: L.matrix_norm(m, ord=1),
    )
    layout = {
        "solve": lambda m: L.solve(m, b),
        "solve transpose": lambda m: L.solve(m, b, transpose=True),
        "solve lower": lambda m: L.solve(m, b, structure="lower"),
        "solve upper": lambda m: L.solve(m, b, structure="upper", transpose=True),
        "inv": L.inv,
        "det": L.det,
    }
    spd_layout = {
        "solve positive_definite": lambda m: L.solve(m, b, structure="positive_definite"),
        "solve symmetric": lambda m: L.solve(m, b, structure="symmetric"),
        "inv positive_definite": lambda m: L.inv(m, structure="positive_definite"),
        "cholesky": L.cholesky,
        "cholesky upper": lambda m: L.cholesky(m, output="upper"),
    }
    for view, dense, fortran, functions in (
        (arr(base).T, base.T, True, layout),
        (arr(np.repeat(base, 2, axis=1))[:, ::2], base, False, layout),
        (arr(spd)[::-1, ::-1], spd[::-1, ::-1], False, spd_layout),
        (arr(spd).T, spd.T, True, spd_layout),
    ):
        copy = arr(np.ascontiguousarray(dense))
        cond = np.linalg.cond(dense, 1)
        for f in same:
            assert np.array_equal(_values(f(view)), _values(f(copy)))
        for name, f in functions.items():
            got, ref = _values(f(view)), _values(f(copy))
            if not fortran:
                assert np.array_equal(got, ref), name
            else:
                assert np.abs(got - ref).max() <= 2 * n * eps * cond * np.abs(ref).max(), name
    # The backward errors of the column-major results.
    a = arr(base).T
    x = L.solve(a, b).to_numpy()
    assert np.abs(base.T @ x - 1).max() <= n * eps * (
        np.abs(base).sum(0).max() * np.abs(x).max() + 1
    )
    inverse = L.inv(a).to_numpy()
    assert np.abs(inverse @ base.T - np.eye(n)).max() <= n * eps * np.abs(base).sum(0).max() * (
        np.abs(inverse).sum(1).max()
    )


def test_conditioning_warnings():
    near = np.array([[1.0, 2.0], [2.0, 4.0 + 1e-15]])
    with pytest.warns(ConditioningWarning, match="^inv: 1 of 1 matrices were nearly singular"):
        L.inv(arr(near))
    with pytest.warns(ConditioningWarning, match="^matrix_power: "):
        L.matrix_power(arr(near), -1)
    for structure in ("symmetric", "hermitian"):
        with pytest.warns(ConditioningWarning, match="^solve: "):
            L.solve(arr(near), arr([1.0, 2.0]), structure=structure)
    pd = np.array([[1.0, 1.0], [1.0, 1.0 + 4e-16]])
    with pytest.warns(ConditioningWarning, match="^solve: "):
        L.solve(arr(pd), arr([1.0, 2.0]), structure="positive_definite")
    tri = np.array([[1.0, 0.0], [1e17, 1.0]])
    with pytest.warns(ConditioningWarning, match="^solve: "):
        L.solve(arr(tri), arr([1.0, 2.0]), structure="lower")
    # One warning per call, counting the nearly singular matrices of a batch.
    with pytest.warns(ConditioningWarning, match="^solve: 2 of 3 matrices") as record:
        L.solve(arr(np.stack([near, np.eye(2), near])), arr([1.0, 2.0]))
    assert len(record) == 1
    # lu_solve and cholesky_solve take a given factor and do not estimate its condition.
    f = L.lu(arr(near), packed=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        L.lu_solve(f.lu, f.permutation, arr([1.0, 2.0]))
        L.cholesky_solve(L.cholesky(arr(pd)), arr([1.0, 2.0]))
    # A well-conditioned system gives no warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        L.solve(arr(np.eye(3)), arr(np.ones(3)), structure="upper")


def test_batch_errors_name_the_lowest_matrix(rng):
    # Batches of small matrices run in parallel blocks; the error names the first failure.
    a = np.tile(np.eye(4), (5000, 1, 1))
    a[3100] = 0.0
    a[4900] = 0.0
    with pytest.raises(pyst.LinAlgError, match="matrix 3100 of the batch is singular"):
        L.solve(arr(a), arr(np.ones(4)))
    a[1234, 1, 1] = np.nan
    with pytest.raises(pyst.LinAlgError, match="matrix 1234 of the batch has nan"):
        L.inv(arr(a))


def test_batches_match_single_matrices(rng):
    # The bits of a matrix do not depend on the batch it is part of.
    a = rng.standard_normal((300, 6, 6)) + 6 * np.eye(6)
    b = rng.standard_normal((300, 6, 2))
    x = L.solve(arr(a), arr(b)).to_numpy()
    w = L.eig(arr(a + a.transpose(0, 2, 1)), structure="symmetric").w.to_numpy()
    for t in (0, 137, 299):
        assert np.array_equal(x[t], L.solve(arr(a[t]), arr(b[t])).to_numpy())
        single = L.eig(arr(a[t] + a[t].T), structure="symmetric").w.to_numpy()
        assert np.array_equal(w[t], single)


def test_options_of_one_mode():
    i = arr(np.eye(2))
    with pytest.raises(ValueError, match="full applies to vectors=True"):
        L.svd(i, full=True, vectors=False)
    with pytest.raises(ValueError, match="unit_diagonal applies"):
        L.solve(i, arr([1.0, 2.0]), unit_diagonal=False)
    with pytest.raises(ValueError, match="estimate applies to ord=1"):
        L.cond(i, estimate=False)
    assert L.cond(i, ord=1, estimate=False) == 1.0


def test_option_values_and_dtypes():
    i = arr(np.eye(2))
    c = arr(np.eye(2) + 0j)
    for f in (L.matrix_norm, L.cond, L.vector_norm):
        with pytest.raises(ValueError, match="ord must be"):
            f(i, ord="inf")
        with pytest.raises(ValueError, match="ord must be"):
            f(i, ord=True)
    with pytest.raises(ValueError, match='ord must be 1, 2, inf or "fro"'):
        L.cond(i, ord="nuc")
    with pytest.raises(ValueError, match="structure must be"):
        L.eig(i, structure="positive_definite")
    with pytest.raises(ValueError, match="structure must be"):
        L.expm(i, structure="normal")
    with pytest.raises(TypeError, match="complex symmetric"):
        L.eig(c, structure="symmetric")
    with pytest.raises(TypeError, match="conflicts with complex input"):
        L.qz(c, c, output="real")
    assert L.eig(i, structure="symmetric").w.dtype == pyst.float64
    assert L.qz(c, c).aa.dtype == pyst.complex128
    l, d, p = L.ldl(arr(np.array([[1.0, 2.0j], [2.0j, 1.0]])), structure="symmetric")
    a = p.to_numpy()
    lm = l.to_numpy()
    assert np.allclose(lm @ d.to_numpy() @ lm.T, np.array([[1.0, 2.0j], [2.0j, 1.0]])[a][:, a])


def test_option_types():
    i = arr(np.eye(2))
    b = arr([1.0, 2.0])
    # A wrong type is a TypeError, a value outside the set a ValueError (conventions section 7).
    for call in (
        lambda: L.solve(i, b, structure=3),
        lambda: L.qr(i, mode=1),
        lambda: L.cholesky(i, output=None),
        lambda: L.polar(i, side=0),
        lambda: L.least_squares(i, b, method=b"qr"),
        lambda: L.expm(i, structure=None),
    ):
        with pytest.raises(TypeError, match="expected a str"):
            call()
    with pytest.raises(ValueError, match='side must be "right" or "left", got "up"'):
        L.polar(i, side="up")
    with pytest.raises(ValueError, match="mode must be"):
        L.qr(i, mode="full")
    # Numbers: bools and fractions are not ints, and bools are not numbers.
    with pytest.raises(TypeError, match="index_range"):
        L.eig(i, structure="hermitian", index_range=("a", 2))
    with pytest.raises(TypeError, match="index_range"):
        L.eig(i, structure="hermitian", index_range=(0.7, 2.2))
    with pytest.raises(TypeError, match="value_range"):
        L.eig_tridiagonal(b, arr([0.5]), value_range=(True, 2.0))
    with pytest.raises(TypeError, match="rtol"):
        L.rank(i, rtol=True)
    with pytest.raises(TypeError, match="'k'"):
        L.trace(i, k=True)
    with pytest.raises(TypeError, match="'n'"):
        L.matrix_power(i, True)
    with pytest.raises(TypeError, match="axis"):
        L.cross(arr([1.0, 0.0, 0.0]), arr([0.0, 1.0, 0.0]), axis=False)
    assert L.eig(i, structure="hermitian", index_range=(0, 1)).w.shape == (1,)


def test_keyword_only_options():
    i = arr(np.eye(2))
    with pytest.raises(TypeError):
        L.eig(i, i)
    with pytest.raises(TypeError):
        L.toeplitz(arr([1.0, 2.0]), arr([1.0, 3.0]))
    with pytest.raises(TypeError):
        L.hankel(arr([1.0, 2.0]), arr([1.0, 3.0]))
    with pytest.raises(TypeError):
        L.block_diag(i, i)
    with pytest.raises(TypeError, match="list or tuple"):
        L.block_diag(i)
    with pytest.raises(TypeError, match="expected a pystat.ndarray for 'arrays'"):
        L.block_diag([i, [[1.0]]])
    with pytest.raises(ValueError, match="at least one"):
        L.block_diag([])
    assert L.block_diag((i, i)).shape == (4, 4)


def test_cholesky_paths():
    # Orders of the small kernels and of LAPACK, C- and F-order input.
    rng = np.random.default_rng(4)
    for n in (8, 9, 12, 16, 17, 40):
        m = rng.standard_normal((n, n))
        a = m @ m.T / n + np.eye(n)
        expected = np.linalg.cholesky(a)
        # The transposed view of the symmetric a is a in F order.
        for given in (arr(a), arr(a).T):
            assert np.allclose(L.cholesky(given).to_numpy(), expected)
            assert np.allclose(L.cholesky(given, output="upper").to_numpy(), expected.T)
        bad = a.copy()
        bad[n - 1, n - 1] = -1.0
        with pytest.raises(pyst.LinAlgError, match=f"leading minor of order {n}"):
            L.cholesky(arr(bad))


def test_triangular_factors():
    a = np.array([[4.0, 2.0, 0.0], [2.0, 5.0, 1.0], [0.0, 1.0, 3.0]])
    c = L.cholesky(arr(a))
    u = L.cholesky(arr(a), output="upper")
    assert np.allclose(u.to_numpy(), c.to_numpy().T)
    b = arr(np.arange(1.0, 4.0))
    x = np.linalg.solve(a, np.arange(1.0, 4.0))
    assert np.allclose(L.cholesky_solve(c, b).to_numpy(), x)
    assert np.allclose(L.cholesky_solve(u, b, structure="upper").to_numpy(), x)
    v = arr(np.array([0.5, -0.2, 0.1]))
    lower = L.cholesky_update(c, v).to_numpy()
    upper = L.cholesky_update(u, v, structure="upper").to_numpy()
    assert np.allclose(upper, lower.T)
    with pytest.raises(ValueError, match="output must be"):
        L.cholesky(arr(a), output="symmetric")
    with pytest.raises(ValueError, match="structure must be"):
        L.cholesky_solve(c, b, structure="general")
