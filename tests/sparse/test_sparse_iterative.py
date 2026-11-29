# SPDX-License-Identifier: MIT
"""iterative_solve, iterative_least_squares, LinearOperator, incomplete factorizations,
one_norm_estimate and expm_multiply."""

import pickle
import warnings

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as ss

import pystat as pyst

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


def laplacian(g):
    t = ss.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(g, g))
    eye = ss.eye(g)
    return (ss.kron(eye, t) + ss.kron(t, eye)).tocsr()


def matvec_of(a):
    return lambda x: a @ x


@pytest.fixture
def lap():
    return laplacian(20)


@pytest.mark.parametrize("method", ["cg", "minres", "gmres", "bicgstab"])
@pytest.mark.parametrize("format", ["csr", "csc"])
def test_methods(lap, method, format):
    rng = np.random.default_rng(1)
    b = rng.standard_normal(400)
    r = S.iterative_solve(to_pyst(lap, format), pyst.asarray(b), method=method)
    assert isinstance(r, S.results.IterativeResult)
    assert r.converged and r.iterations > 0
    assert np.linalg.norm(lap @ r.x.to_numpy() - b) <= np.sqrt(
        np.finfo(float).eps
    ) * np.linalg.norm(b)
    assert np.isclose(r.residual_norm, np.linalg.norm(lap @ r.x.to_numpy() - b), rtol=1e-6)


def test_options_and_preconditioners(lap):
    rng = np.random.default_rng(2)
    a = to_pyst(lap)
    b = pyst.asarray(rng.standard_normal(400))
    base = S.iterative_solve(a, b, method="cg")
    for pre in (
        S.incomplete_factorize(a, kind="cholesky"),
        S.factorize(a.asformat("csc"), kind="cholesky"),
    ):
        r = S.iterative_solve(a, b, method="cg", preconditioner=pre)
        assert r.converged and r.iterations < base.iterations
    jac = S.from_diagonals(pyst.asarray(1 / lap.diagonal()), 0, (400, 400))
    assert S.iterative_solve(a, b, method="cg", preconditioner=jac).converged
    assert S.iterative_solve(a, b, method="cg", preconditioner=S.to_dense(jac)).converged
    r = S.iterative_solve(a, b, method="cg", rtol=1e-12, atol=0.0)
    assert np.linalg.norm(lap @ r.x.to_numpy() - b.to_numpy()) <= 1e-12 * np.linalg.norm(
        b.to_numpy()
    )
    r0 = S.iterative_solve(a, b, method="cg", x0=base.x)
    assert r0.iterations <= 1
    r = S.iterative_solve(a, b, method="gmres", restart=10)
    assert r.converged
    u = to_pyst(lap + ss.diags([0.4], [1], shape=(400, 400)))
    ilu = S.incomplete_factorize(u)
    plain = S.iterative_solve(u, b, method="bicgstab")
    pre = S.iterative_solve(u, b, method="bicgstab", preconditioner=ilu)
    assert pre.converged and pre.iterations < plain.iterations


def test_not_converging_warns(lap):
    b = pyst.asarray(np.ones(400))
    with pytest.warns(
        pyst.warnings.ConvergenceWarning,
        match=r"^iterative_solve: 1 of 1 systems did not converge in 3 iterations \(residual "
        r"norm 37\) and hold the last iterate; raise max_iter",
    ):
        r = S.iterative_solve(to_pyst(lap), b, method="cg", max_iter=3)
    assert not r.converged and r.iterations == 3


def test_complex_and_float32(lap):
    rng = np.random.default_rng(3)
    n = 400
    h = lap + 1j * (ss.diags([0.3], [1], shape=(n, n)) - ss.diags([0.3], [-1], shape=(n, n)))
    b = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    for method in ("cg", "minres", "bicgstab"):
        r = S.iterative_solve(to_pyst(h), pyst.asarray(b), method=method)
        assert r.converged and r.x.dtype == pyst.complex128
    r = S.iterative_solve(
        to_pyst(lap).astype(pyst.float32), pyst.asarray(np.ones(n, np.float32)), method="cg"
    )
    assert r.converged and r.x.dtype == pyst.float32


def test_linear_operator(lap):
    a = to_pyst(lap)
    op = S.LinearOperator((400, 400), matvec_of(a), rmatvec=matvec_of(a), dtype="float64")
    b = pyst.asarray(np.ones(400))
    r = S.iterative_solve(op, b, method="cg")
    assert r.converged
    assert np.allclose((op @ b).to_numpy(), lap @ np.ones(400))
    assert np.allclose(((2.0 * op - a) @ b).to_numpy(), lap @ np.ones(400))
    assert np.allclose(((op @ op) @ b).to_numpy(), lap @ (lap @ np.ones(400)))
    assert np.allclose((op.T @ b).to_numpy(), lap.T @ np.ones(400))
    x = pyst.asarray(np.arange(400.0))
    assert np.allclose((x @ op).to_numpy(), np.arange(400.0) @ lap)
    block = pyst.asarray(np.ones((400, 3)))
    assert (op @ block).shape == (400, 3)
    assert op.shape == (400, 400) and op.dtype == pyst.float64 and "LinearOperator" in repr(op)
    bad = S.LinearOperator((400, 400), lambda x: x.to_numpy(), dtype="float64")
    with pytest.raises(TypeError, match="pystat.ndarray"):
        S.iterative_solve(bad, b, method="cg")
    with pytest.raises(TypeError, match="rmatvec"):
        S.iterative_least_squares(S.LinearOperator((400, 400), matvec_of(a), dtype="float64"), b)
    with pytest.raises(TypeError, match="transpose"):
        _ = S.LinearOperator((400, 400), matvec_of(a), dtype="float64").T


def _double(x):
    return x * 2.0


def test_linear_operator_scalars_promote_weakly():
    single = S.LinearOperator((3, 3), lambda x: x, rmatvec=lambda y: y, dtype="float32")
    # As in array arithmetic: a Python scalar keeps the precision (conventions section 3).
    assert (single * 1j).dtype == pyst.complex64
    assert (2.0 * single).dtype == pyst.float32
    assert (-single).dtype == pyst.float32
    x = pyst.asarray(np.ones(3, dtype=np.float32))
    assert (x * 1j).dtype == (single * 1j).dtype
    assert np.allclose(((single * 1j) @ x).to_numpy(), 1j * np.ones(3))
    double = S.LinearOperator((3, 3), lambda x: x, dtype="float64")
    assert (double * 1j).dtype == pyst.complex128


def test_linear_operator_pickles():
    op = S.LinearOperator((3, 3), _double, rmatvec=_double, dtype="float64")
    back = pickle.loads(pickle.dumps(op))
    assert np.array_equal((back @ pyst.asarray(np.ones(3))).to_numpy(), [2.0, 2.0, 2.0])


def test_lsmr():
    rng = np.random.default_rng(4)
    m = (ss.random(300, 120, density=0.03, random_state=5) + ss.eye(300, 120)).tocsr()
    b = rng.standard_normal(300)
    r = S.iterative_least_squares(to_pyst(m), pyst.asarray(b))
    assert r.converged
    assert np.allclose(r.x.to_numpy(), np.linalg.lstsq(m.toarray(), b, rcond=None)[0], atol=1e-5)
    d = S.iterative_least_squares(to_pyst(m), pyst.asarray(b), damp=0.7)
    exact = np.linalg.solve(m.T @ m + 0.49 * np.eye(120), m.T @ b)
    assert np.allclose(d.x.to_numpy(), exact, atol=1e-6)
    dense = S.iterative_least_squares(pyst.asarray(m.toarray()), pyst.asarray(b))
    assert np.allclose(dense.x.to_numpy(), r.x.to_numpy(), atol=1e-7)


def test_incomplete_factorizations():
    t = ss.diags([-1.0, 4.0, -1.5], [-1, 0, 1], shape=(30, 30)).tocsr()
    b = np.arange(30.0)
    f = S.incomplete_factorize(to_pyst(t))
    assert f.kind == "incomplete_lu" and f.nnz == t.nnz
    assert np.allclose(t @ S.factor_solve(f, pyst.asarray(b)).to_numpy(), b)
    assert np.allclose(t.T @ S.factor_solve(f, pyst.asarray(b), transpose=True).to_numpy(), b)
    s = ss.diags([-1.0, 4.0, -1.0], [-1, 0, 1], shape=(30, 30)).tocsr()
    c = S.incomplete_factorize(to_pyst(s), kind="cholesky")
    assert np.allclose(s @ S.factor_solve(c, pyst.asarray(b)).to_numpy(), b)
    with pytest.raises(pyst.LinAlgError, match="breaks down"):
        S.incomplete_factorize(to_pyst(s - ss.eye(30) * 10), kind="cholesky")
    with pytest.raises(pyst.LinAlgError, match="diagonal"):
        S.incomplete_factorize(to_pyst(ss.diags([1.0], [1], shape=(4, 4)).tocsr()))
    with pytest.raises(ValueError, match="incomplete"):
        S.factor_logdet(f)


def test_one_norm_estimate():
    m = (ss.random(200, 200, density=0.05, random_state=6) - ss.eye(200)).tocsr()
    exact = float(abs(m).sum(axis=0).max())
    est = S.one_norm_estimate(to_pyst(m))
    assert exact / 3 <= est <= exact * (1 + 1e-14)
    assert S.one_norm_estimate(to_pyst(m), blocks=200) == pytest.approx(exact)
    assert S.one_norm_estimate(to_pyst(m)) == est  # reproducible
    with pytest.raises(TypeError, match="rmatvec"):
        S.one_norm_estimate(S.LinearOperator((3, 3), _double, dtype="float64"))


def test_expm_multiply():
    rng = np.random.default_rng(7)
    m = (ss.random(40, 40, density=0.1, random_state=8) - ss.eye(40)).tocsr()
    b = rng.standard_normal(40)
    for t in (0.0, 0.3, 2.0):
        y = S.expm_multiply(to_pyst(m), pyst.asarray(b), t=t).to_numpy()
        assert np.allclose(y, sla.expm(t * m.toarray()) @ b, rtol=1e-12, atol=1e-13)
    times = pyst.asarray(np.array([1.0, 0.0, 0.5]))
    ys = S.expm_multiply(to_pyst(m), pyst.asarray(b), t=times).to_numpy()
    assert ys.shape == (3, 40)
    for i, t in enumerate((1.0, 0.0, 0.5)):
        assert np.allclose(ys[i], sla.expm(t * m.toarray()) @ b, rtol=1e-12, atol=1e-13)
    block = rng.standard_normal((40, 2))
    assert np.allclose(
        S.expm_multiply(pyst.asarray(m.toarray()), pyst.asarray(block)).to_numpy(),
        sla.expm(m.toarray()) @ block,
    )
    assert (
        S.expm_multiply(to_pyst(m).astype(pyst.float32), pyst.asarray(b.astype(np.float32))).dtype
        == pyst.float32
    )
    with pytest.raises(ValueError, match="square"):
        S.expm_multiply(S.random((3, 4), 0.5), pyst.asarray(np.ones(4)))


def test_errors(lap):
    a = to_pyst(lap)
    b = pyst.asarray(np.ones(400))
    with pytest.raises(ValueError, match="method"):
        S.iterative_solve(a, b, method="qmr")
    with pytest.raises(ValueError, match="restart"):
        S.iterative_solve(a, b, method="cg", restart=5)
    with pytest.raises(ValueError, match="square"):
        S.iterative_solve(S.random((3, 4), 0.5), pyst.asarray(np.ones(3)), method="gmres")
    with pytest.raises(TypeError, match="LinearOperator"):
        S.iterative_solve([[1.0]], b, method="cg")
    with pytest.raises(ValueError, match="one-dimensional"):
        S.iterative_solve(a, pyst.asarray(np.ones((400, 2))), method="cg")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        S.iterative_solve(a, pyst.asarray(np.zeros(400)), method="cg")


def test_option_types_and_limits(lap):
    a = to_pyst(lap)
    b = pyst.asarray(np.ones(400))
    with pytest.raises(TypeError, match="expected a str for 'method'"):
        S.iterative_solve(a, b, method=1)
    with pytest.raises(TypeError, match="rtol"):
        S.iterative_solve(a, b, method="cg", rtol=True)
    with pytest.raises(TypeError, match="atol"):
        S.iterative_solve(a, b, method="cg", atol=None)
    with pytest.raises(ValueError, match="atol must be a number >= 0"):
        S.iterative_solve(a, b, method="cg", atol=-1.0)
    with pytest.raises(ValueError, match="max_iter must be at least 1"):
        S.iterative_solve(a, b, method="cg", max_iter=0)
    with pytest.raises(ValueError, match="max_iter must be at least 1"):
        S.iterative_least_squares(a, b, max_iter=0)
    with pytest.raises(TypeError, match="normal_rtol"):
        S.iterative_least_squares(a, b, normal_rtol="x")
    with pytest.raises(TypeError, match="damp"):
        S.iterative_least_squares(a, b, damp=False)
    # rtol=0 is a valid tolerance: the solve runs to max_iter and reports no convergence.
    with pytest.warns(pyst.warnings.ConvergenceWarning):
        S.iterative_solve(a, b, method="cg", rtol=0.0, max_iter=2)


def test_nan_right_hand_side_does_not_converge():
    a = S.from_dense(pyst.asarray(np.diag(np.arange(1.0, 6.0))))
    for method in ("cg", "minres", "gmres", "bicgstab"):
        with pytest.warns(pyst.warnings.ConvergenceWarning):
            r = S.iterative_solve(a, pyst.full(5, float("nan")), method=method)
        assert r.converged is False


def test_review_errors():
    a = S.from_dense(pyst.asarray(np.diag(np.arange(1.0, 6.0))))
    with pytest.raises(TypeError, match="expected an int for 'blocks'"):
        S.one_norm_estimate(a, blocks=2.0)
    with pytest.raises(ValueError, match="finite"):
        S.expm_multiply(a, pyst.full(5, 1.0), t=float("nan"))
    op = S.LinearOperator((5, 5), lambda x: x[:2], dtype="float64")
    with pytest.raises(TypeError, match="matvec returned shape"):
        op @ pyst.full(5, 1.0)
    with pytest.raises(TypeError):
        np.ones(5) * op
    with pytest.raises(TypeError, match="x @ v"):
        pyst.sum(op)


def test_review_correctness():
    # LSMR with b = 0 returns x = 0 whatever x0 is.
    a = to_pyst(ss.random(30, 10, density=0.5, random_state=3) + ss.eye(30, 10))
    r = S.iterative_least_squares(a, pyst.zeros((30,)), x0=pyst.full(10, 1.0))
    assert r.converged and np.all(r.x.to_numpy() == 0)
    # from_components does not share the caller's index arrays.
    ptr = pyst.asarray(np.array([0, 1, 2, 3], dtype=np.int64))
    idx = pyst.asarray(np.array([0, 1, 2], dtype=np.int32))
    m = S.from_components(pyst.asarray(np.ones(3)), idx, ptr, (3, 3), format="csr")
    ptr[3] = 1_000_000
    idx[0] = 2
    assert m.indptr.to_numpy().tolist() == [0, 1, 2, 3]
    assert m.indices.to_numpy().tolist() == [0, 1, 2]
    # expm_multiply applies a LinearOperator to a block through matmat or column by column.
    d = to_pyst(ss.diags([1.0, 2.0]).tocsr())
    op = S.LinearOperator((2, 2), lambda x: d @ x, rmatvec=lambda y: d @ y, dtype="float64")
    out = S.expm_multiply(op, pyst.asarray(np.eye(2))).to_numpy()
    assert np.allclose(out, np.diag(np.exp([1.0, 2.0])), rtol=1e-14)
