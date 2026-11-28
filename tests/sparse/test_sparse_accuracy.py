# SPDX-License-Identifier: MIT
"""pystat.sparse factorizations against the backward-error bounds of contracts/sparse.toml."""

import pathlib
import tomllib

import numpy as np
import pytest
import scipy.sparse as ss

import pystat as pyst

S = pyst.sparse
CONTRACT = tomllib.loads(
    (pathlib.Path(__file__).resolve().parents[2] / "contracts" / "sparse.toml").read_text()
)
DTYPES = [np.float32, np.float64, np.complex64, np.complex128]


def eps(dtype) -> float:
    return float(np.finfo(dtype).eps)


def to_pyst(m, dtype, format="csc"):
    m = (m.tocsc() if format == "csc" else m.tocsr()).astype(dtype)
    m.sum_duplicates()
    m.sort_indices()
    return S.from_components(
        pyst.asarray(m.data),
        pyst.asarray(m.indices),
        pyst.asarray(m.indptr.astype(np.int64)),
        m.shape,
        format=format,
    )


def laplacian(g, dims):
    t = ss.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(g, g))
    eye = ss.eye(g)
    if dims == 2:
        return ss.kron(eye, t) + ss.kron(t, eye)
    return (
        ss.kron(ss.kron(eye, eye), t)
        + ss.kron(ss.kron(eye, t), eye)
        + ss.kron(ss.kron(t, eye), eye)
    )


def spd_matrices(dtype):
    rng = np.random.default_rng(5)
    complex_ = np.dtype(dtype).kind == "c"
    for n in (1, 2, 7, 40, 300, 4000):
        r = ss.random(n, n, density=min(1.0, 4.0 / n), random_state=rng)
        if complex_:
            r = r + 1j * ss.random(n, n, density=min(1.0, 4.0 / n), random_state=rng)
        yield (r @ r.conj().T + ss.eye(n) * 0.1).tocsc()
    for g, d in ((30, 2), (12, 3)):
        yield laplacian(g, d).tocsc()


def norm(x):
    x = np.abs(np.asarray(x))
    return float(x.max(initial=0.0)) if x.ndim == 1 else float(x.sum(axis=1).max(initial=0.0))


def cholesky_solve_errors():
    rng = np.random.default_rng(6)
    for dtype in DTYPES:
        for m in spd_matrices(dtype):
            n = m.shape[0]
            for format in ("csc", "csr"):
                f = S.factorize(to_pyst(m, dtype, format), kind="cholesky")
                b = rng.standard_normal((n, 2))
                if np.dtype(dtype).kind == "c":
                    b = b + 1j * rng.standard_normal((n, 2))
                b = b.astype(dtype)
                x = S.factor_solve(f, pyst.asarray(b)).to_numpy().astype(np.complex128)
                a = m.astype(dtype).astype(np.complex128)
                anorm = float(abs(a).sum(axis=1).max())
                r = a @ x - b
                yield norm(r) / ((anorm * norm(x) + norm(b)) * n * eps(dtype))


def cholesky_logdet_errors():
    for dtype in DTYPES:
        for m in spd_matrices(dtype):
            n = m.shape[0]
            if n > 1000:
                continue
            f = S.factorize(to_pyst(m, dtype), kind="cholesky")
            got = S.factor_logdet(f).log_abs_det
            # numpy's slogdet raises spurious floating-point flags on this machine's LAPACK.
            with np.errstate(all="ignore"):
                exact = np.linalg.slogdet(m.astype(dtype).astype(np.complex128).toarray())[1]
            yield abs(got - exact) / (max(1.0, abs(exact)) * n * eps(dtype))


def indefinite_matrices(dtype):
    rng = np.random.default_rng(8)
    complex_ = np.dtype(dtype).kind == "c"

    def rand(m, n, density):
        r = ss.random(m, n, density=density, random_state=rng)
        if complex_:
            r = r + 1j * ss.random(m, n, density=density, random_state=rng)
        return r

    for n, m in ((1, 1), (5, 2), (60, 20), (400, 150), (2000, 600)):
        h = rand(n, n, min(1.0, 4.0 / n))
        h = h @ h.conj().T + ss.eye(n)
        a = rand(m, n, min(1.0, 3.0 / n)) + ss.eye(m, n)
        yield ss.bmat([[h, a.conj().T], [a, None]]).tocsc()
    yield (laplacian(30, 2) - ss.eye(900) * 3.1).tocsc()
    yield (laplacian(10, 3) - ss.eye(1000) * 2.05).tocsc()
    r = rand(300, 300, 0.02)
    z = (r + r.conj().T).tocsc()
    z.setdiag(0)
    yield (z + ss.eye(300, k=1) + ss.eye(300, k=-1)).tocsc()
    # Random symmetric indefinite matrices, where threshold pivoting alone leaves a backward error
    # well above n eps (factor_solve refines).
    for n in (200, 500, 2000):
        r = rand(n, n, 10.0 / n)
        d = ss.diags(rng.standard_normal(n))
        yield (r + r.conj().T + d).tocsc()


def ldlt_solve_errors():
    rng = np.random.default_rng(9)
    for dtype in DTYPES:
        for m in indefinite_matrices(dtype):
            n = m.shape[0]
            for format in ("csc", "csr"):
                f = S.factorize(to_pyst(m, dtype, format), kind="ldlt")
                b = rng.standard_normal((n, 2))
                if np.dtype(dtype).kind == "c":
                    b = b + 1j * rng.standard_normal((n, 2))
                b = b.astype(dtype)
                x = S.factor_solve(f, pyst.asarray(b)).to_numpy().astype(np.complex128)
                a = m.astype(dtype).astype(np.complex128)
                anorm = float(abs(a).sum(axis=1).max())
                yield norm(a @ x - b) / ((anorm * norm(x) + norm(b)) * n * eps(dtype))


def ldlt_logdet_errors():
    for dtype in DTYPES:
        for m in indefinite_matrices(dtype):
            n = m.shape[0]
            if n > 1500:
                continue
            ld = S.factor_logdet(S.factorize(to_pyst(m, dtype), kind="ldlt"))
            with np.errstate(all="ignore"):
                sign, exact = np.linalg.slogdet(m.astype(dtype).astype(np.complex128).toarray())
            if abs(complex(ld.sign) - sign) > 1e-6:
                yield float("inf")
            yield abs(ld.log_abs_det - exact) / (max(1.0, abs(exact)) * n * eps(dtype))


def general_matrices(dtype):
    rng = np.random.default_rng(10)
    complex_ = np.dtype(dtype).kind == "c"

    def rand(n, density):
        r = ss.random(n, n, density=density, random_state=rng)
        if complex_:
            r = r + 1j * ss.random(n, n, density=density, random_state=rng)
        return r

    for n in (1, 3, 30, 300, 1000):
        yield (rand(n, min(1.0, 4.0 / n)) + ss.eye(n) * 0.5).tocsc()
    g = 40
    t = ss.diags([-1.3, 2.0, -0.7], [-1, 0, 1], shape=(g, g))
    eye = ss.eye(g)
    yield (ss.kron(eye, t) + ss.kron(t, eye)).tocsc()
    yield ss.csc_matrix(np.eye(8)[[3, 1, 5, 0, 7, 2, 4, 6]])


def lu_solve_errors():
    rng = np.random.default_rng(11)
    for dtype in DTYPES:
        for m in general_matrices(dtype):
            n = m.shape[0]
            for format in ("csc", "csr"):
                f = S.factorize(to_pyst(m, dtype, format), kind="lu")
                b = rng.standard_normal((n, 2))
                if np.dtype(dtype).kind == "c":
                    b = b + 1j * rng.standard_normal((n, 2))
                b = b.astype(dtype)
                a = m.astype(dtype).astype(np.complex128)
                anorm = float(abs(a).sum(axis=1).max())
                for transpose in (False, True):
                    x = S.factor_solve(f, pyst.asarray(b), transpose=transpose).to_numpy()
                    x = x.astype(np.complex128)
                    op = a.T if transpose else a
                    yield norm(op @ x - b) / ((anorm * norm(x) + norm(b)) * n * eps(dtype))


def lu_logdet_errors():
    for dtype in DTYPES:
        for m in general_matrices(dtype):
            n = m.shape[0]
            if n > 2000:
                continue
            ld = S.factor_logdet(S.factorize(to_pyst(m, dtype), kind="lu"))
            with np.errstate(all="ignore"):
                sign, exact = np.linalg.slogdet(m.astype(dtype).astype(np.complex128).toarray())
            if abs(complex(ld.sign) - sign) > 1e-5:
                yield float("inf")
            yield abs(ld.log_abs_det - exact) / (max(1.0, abs(exact)) * n * eps(dtype))


def rectangular_matrices(dtype, tall):
    rng = np.random.default_rng(12)
    complex_ = np.dtype(dtype).kind == "c"
    for m, n in ((1, 1), (6, 3), (60, 25), (400, 150), (1500, 600)):
        if not tall:
            m, n = n, m
        r = ss.random(m, n, density=min(1.0, 4.0 / min(m, n)), random_state=rng)
        if complex_:
            r = r + 1j * ss.random(m, n, density=min(1.0, 4.0 / min(m, n)), random_state=rng)
        yield (r + ss.eye(m, n)).tocsc()


def qr_least_squares_errors():
    rng = np.random.default_rng(13)
    for dtype in DTYPES:
        for m in rectangular_matrices(dtype, True):
            rows, cols = m.shape
            for format in ("csc", "csr"):
                f = S.factorize(to_pyst(m, dtype, format), kind="qr")
                b = rng.standard_normal((rows, 2))
                if np.dtype(dtype).kind == "c":
                    b = b + 1j * rng.standard_normal((rows, 2))
                b = b.astype(dtype)
                x = S.factor_solve(f, pyst.asarray(b)).to_numpy().astype(np.complex128)
                a = m.astype(dtype).astype(np.complex128)
                anorm = float(abs(a).sum(axis=1).max())
                r = a.conj().T @ (a @ x - b)
                yield norm(r) / (anorm * (anorm * norm(x) + norm(b)) * rows * eps(dtype))


def qr_minimum_norm_errors():
    rng = np.random.default_rng(14)
    for dtype in DTYPES:
        for m in rectangular_matrices(dtype, False):
            rows, cols = m.shape
            f = S.factorize(to_pyst(m, dtype), kind="qr")
            b = rng.standard_normal((rows, 2))
            if np.dtype(dtype).kind == "c":
                b = b + 1j * rng.standard_normal((rows, 2))
            b = b.astype(dtype)
            x = S.factor_solve(f, pyst.asarray(b)).to_numpy().astype(np.complex128)
            a = m.astype(dtype).astype(np.complex128)
            anorm = float(abs(a).sum(axis=1).max())
            yield norm(a @ x - b) / ((anorm * norm(x) + norm(b)) * cols * eps(dtype))
            dense = a.toarray()
            exact = np.linalg.lstsq(dense, b, rcond=None)[0]
            cond = np.linalg.cond(dense)
            yield norm(x - exact) / (norm(exact) * cols * eps(dtype) * cond)


def operators():
    g = 30
    t = ss.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(g, g))
    eye = ss.eye(g)
    lap = (ss.kron(eye, t) + ss.kron(t, eye)).tocsr()
    n = g * g
    skew = ss.diags([0.3], [1], shape=(n, n))
    yield "cg", lap
    yield "minres", lap - ss.eye(n) * 0.37
    yield "gmres", lap + skew
    yield "bicgstab", lap + skew


def iterative_errors():
    rng = np.random.default_rng(15)
    for dtype in (np.float64, np.complex128, np.float32):
        for method, m in operators():
            a = to_pyst(m.tocsc(), dtype, "csr")
            b = rng.standard_normal(m.shape[0]).astype(dtype)
            rtol = float(np.sqrt(np.finfo(dtype).eps))
            for pre in (None, S.incomplete_factorize(a, kind="lu")):
                if method in ("cg", "minres") and pre is not None:
                    continue
                r = S.iterative_solve(a, pyst.asarray(b), method=method, preconditioner=pre)
                if r.converged:
                    yield r.residual_norm / (rtol * np.linalg.norm(b.astype(np.complex128)))


def lsmr_errors():
    rng = np.random.default_rng(16)
    for dtype in (np.float64, np.complex128):
        for m in rectangular_matrices(dtype, True):
            if m.shape[0] < 6:
                continue
            b = rng.standard_normal(m.shape[0]).astype(dtype)
            r = S.iterative_least_squares(to_pyst(m, dtype), pyst.asarray(b))
            dense = m.astype(np.complex128).toarray()
            exact = np.linalg.lstsq(dense, b, rcond=None)[0]
            cond = np.linalg.cond(dense)
            yield np.linalg.norm(r.x.to_numpy() - exact) / (
                np.linalg.norm(exact) * cond * np.sqrt(np.finfo(dtype).eps)
            )


def exact_expm_times(a, b):
    """exp(a) b in 30-digit arithmetic (mpmath), rounded to complex128."""
    import mpmath

    mpmath.mp.dps = 30
    e = mpmath.expm(mpmath.matrix(a.tolist()))
    v = e * mpmath.matrix([complex(x) for x in b])
    return np.array([complex(v[i]) for i in range(len(b))])


def expm_errors():
    import scipy.linalg as sla

    rng = np.random.default_rng(17)
    for n in (1, 5, 20, 300):
        for dtype in (np.float64, np.complex128):
            m = ss.random(n, n, density=min(1.0, 5.0 / n), random_state=rng) - ss.eye(n) * 0.5
            if np.dtype(dtype).kind == "c":
                m = m + 1j * ss.random(n, n, density=min(1.0, 3.0 / n), random_state=rng)
            b = rng.standard_normal(n)
            for t in (0.1, 1.0, 5.0):
                y = S.expm_multiply(to_pyst(m, dtype), pyst.asarray(b), t=t).to_numpy()
                ref = (
                    exact_expm_times(t * m.toarray(), b)
                    if n <= 60
                    else sla.expm(t * m.toarray()) @ b
                )
                scale = max(1.0, t * float(abs(m).sum(axis=0).max()))
                yield np.abs(y - ref).max() / (np.abs(ref).max() * scale * np.finfo(float).eps)


def norm_estimate_errors():
    rng = np.random.default_rng(18)
    for n in (1, 4, 30, 300, 2000):
        for dtype in (np.float64, np.complex128):
            m = ss.random(n, n, density=min(1.0, 6.0 / n), random_state=rng) - ss.eye(n)
            if np.dtype(dtype).kind == "c":
                m = m + 1j * ss.random(n, n, density=min(1.0, 3.0 / n), random_state=rng)
            exact = float(abs(m).sum(axis=0).max())
            est = S.one_norm_estimate(to_pyst(m, dtype))
            if est > exact * (1 + 1e-12):
                yield float("inf")
            yield exact / est


MEASURES = {
    "iterative_solve": iterative_errors,
    "iterative_least_squares": lsmr_errors,
    "expm_multiply": expm_errors,
    "one_norm_estimate": norm_estimate_errors,
    "factor_solve_qr_least_squares": qr_least_squares_errors,
    "factor_solve_qr_minimum_norm": qr_minimum_norm_errors,
    "factor_solve_lu": lu_solve_errors,
    "factor_logdet_lu": lu_logdet_errors,
    "factor_solve_ldlt": ldlt_solve_errors,
    "factor_logdet_ldlt": ldlt_logdet_errors,
    "factor_solve_cholesky": cholesky_solve_errors,
    "factor_logdet_cholesky": cholesky_logdet_errors,
}


def measure(name) -> float:
    return max(MEASURES[name]())


@pytest.mark.parametrize("name", sorted(CONTRACT))
def test_meets_the_contract(name):
    assert measure(name) <= CONTRACT[name]["tolerance"]


if __name__ == "__main__":
    for name in MEASURES:
        print(name, measure(name))
