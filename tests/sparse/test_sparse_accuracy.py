# SPDX-License-Identifier: MIT
"""pystat.sparse factorizations against the backward-error bounds of contracts/sparse.toml."""

import math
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
    # Hard ones: a Laplacian graded by D L D (condition number 1e12 or 1e20) and one shifted to
    # within 400 000 n ε of singular (condition number about 1/(1000 n ε)).
    lap = laplacian(20, 2)
    grade = np.geomspace(
        1, 1e-3 if np.dtype(dtype).itemsize == 4 or dtype == np.complex64 else 1e-10, 400
    )
    yield (ss.diags(grade) @ lap @ ss.diags(grade)).tocsc()
    smallest = 2 * (2 - 2 * np.cos(np.pi / 21))
    yield (lap - (smallest - 8000 * 400 * eps(dtype)) * ss.eye(400)).tocsc()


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
            # log det changes by up to cond(a) n eps under a backward error of n eps, which
            # bounds the error near singularity.
            dense = m.astype(dtype).astype(np.complex128).toarray()
            scale = max(1.0, abs(exact), np.linalg.cond(dense, 1))
            yield abs(got - exact) / (scale * n * eps(dtype))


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
    # Strong convection, and rows or columns graded down to 1e-10 (1e-5 in single precision).
    t = ss.diags([-1.9, 2.0, -0.1], [-1, 0, 1], shape=(30, 30))
    yield (ss.kron(ss.eye(30), t) + ss.kron(t, ss.eye(30))).tocsc()
    r = rand(400, 4.0 / 400) + ss.eye(400)
    grade = ss.diags(np.geomspace(1, 1e-5 if eps(dtype) > 1e-10 else 1e-10, 400))
    yield (grade @ r).tocsc()
    yield (r @ grade).tocsc()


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
                    op = a.conj().T if transpose else a
                    yield norm(op @ x - b) / ((anorm * norm(x) + norm(b)) * n * eps(dtype))


def lu_logdet_errors():
    for dtype in DTYPES:
        for m in general_matrices(dtype):
            n = m.shape[0]
            if n > 2000:
                continue
            ld = S.factor_logdet(S.factorize(to_pyst(m, dtype), kind="lu"))
            dense = m.astype(dtype).astype(np.complex128).toarray()
            with np.errstate(all="ignore"):
                sign, exact = np.linalg.slogdet(dense)
            # The factors are exact for a + E, which changes log det by tr(a⁻¹ E) to first order;
            # the phase error is its imaginary part. With a componentwise backward error
            # |E| <= n eps |a|, |tr(a⁻¹ E)| <= n eps tr(|a⁻¹| |a|): a bound that does not change
            # when rows or columns are scaled, as the phase does not, but grows with the
            # conditioning that the pivot order meets. (Measured: at most 0.17 of it.)
            bound = n * eps(dtype) * float(np.sum(np.abs(np.linalg.inv(dense)).T * np.abs(dense)))
            if abs(complex(ld.sign) - sign) > bound:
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
            default = float(np.sqrt(np.finfo(dtype).eps))
            pres = (None, S.incomplete_factorize(a, kind="lu"))
            for rtol in (None, 1e-3, 1e-12 if dtype != np.float32 else 1e-6):
                for pre in pres:
                    if method in ("cg", "minres") and pre is not None:
                        continue
                    # A tight rtol may not be reached; only converged runs are measured.
                    with pyst.warnings.ignore(pyst.warnings.ConvergenceWarning):
                        r = S.iterative_solve(
                            a, pyst.asarray(b), method=method, preconditioner=pre, rtol=rtol
                        )
                    if r.converged:
                        # The true residual, recomputed here, against the requested tolerance.
                        x = r.x.to_numpy().astype(np.complex128)
                        true = np.linalg.norm(b - m.astype(dtype).astype(np.complex128) @ x)
                        target = (rtol or default) * np.linalg.norm(b.astype(np.complex128))
                        yield max(r.residual_norm, true) / target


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
    # Non-normal and defective matrices, and an array of times (steps between sorted times).
    for n in (5, 40):
        for dtype in (np.float64, np.complex128):
            hard = (
                ss.diags([np.full(n, -1.0), np.full(n - 1, 8.0)], [0, 1], shape=(n, n)),
                ss.diags([np.full(n, 0.3), np.ones(n - 1)], [0, 1], shape=(n, n)),
            )
            for m in hard:
                if np.dtype(dtype).kind == "c":
                    m = m + 1j * ss.random(n, n, density=3.0 / n, random_state=rng)
                b = rng.standard_normal(n)
                times = np.array([0.0, 2.0, 0.1, 1.0])
                y = S.expm_multiply(to_pyst(m, dtype), pyst.asarray(b), t=pyst.asarray(times))
                for t, row in zip(times, y.to_numpy(), strict=True):
                    ref = exact_expm_times(t * m.toarray(), b)
                    scale = max(1.0, t * float(abs(m).sum(axis=0).max()))
                    yield np.abs(row - ref).max() / (
                        np.abs(ref).max() * scale * np.finfo(float).eps
                    )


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


def exact_products(a, x):
    """a @ x for a scipy matrix and a dense 2-d x, every product split exactly by a fused
    multiply-add and the parts summed by math.fsum; also sum_j |a_ij| |x_jk|."""
    a = a.tocsr().astype(np.complex128)
    x = np.asarray(x, dtype=np.complex128)
    out = np.zeros((a.shape[0], x.shape[1]), dtype=np.complex128)
    mag = np.zeros((a.shape[0], x.shape[1]))
    for i in range(a.shape[0]):
        cols = a.indices[a.indptr[i] : a.indptr[i + 1]]
        vals = a.data[a.indptr[i] : a.indptr[i + 1]]
        for k in range(x.shape[1]):
            xs = x[cols, k]
            parts = ([], [])
            for av, xv in zip(vals, xs, strict=True):
                for u, v, sign, target in (
                    (av.real, xv.real, 1.0, 0),
                    (av.imag, xv.imag, -1.0, 0),
                    (av.real, xv.imag, 1.0, 1),
                    (av.imag, xv.real, 1.0, 1),
                ):
                    product = u * v
                    parts[target].extend([sign * product, sign * math.fma(u, v, -product)])
            out[i, k] = complex(math.fsum(parts[0]), math.fsum(parts[1]))
            mag[i, k] = float(np.sum(np.abs(vals) * np.abs(xs)))
    return out, mag


def worst_relative(err, scale):
    return float(np.max(np.where(scale > 0, err / np.where(scale > 0, scale, 1), 0), initial=0))


def componentwise(y, ref, complex_):
    d = np.asarray(y, dtype=np.complex128) - ref
    return np.maximum(np.abs(d.real), np.abs(d.imag)) if complex_ else np.abs(d)


def product_errors():
    """|y - exact| / (eps sum_j |a_ij| |x_j|) entry by entry for a @ x with dense x (CSR and CSC
    storage) and for a @ b with sparse b (columns of b as x)."""
    rng = np.random.default_rng(19)
    for dtype in DTYPES:
        complex_ = np.dtype(dtype).kind == "c"
        for n, density in ((1, 1.0), (50, 0.1), (400, 0.02), (3000, 0.002)):

            def rand(rows, cols, density=density, complex_=complex_):
                m = ss.random(rows, cols, density=density, random_state=rng)
                m = m - ss.random(rows, cols, density=density, random_state=rng)
                if complex_:
                    m = m + 1j * ss.random(rows, cols, density=density, random_state=rng)
                return m

            m = rand(n, n + 3)
            x = rng.standard_normal((n + 3, 3)) + (
                1j * rng.standard_normal((n + 3, 3)) if complex_ else 0
            )
            x = x.astype(dtype)
            ref, mag = exact_products(m.astype(dtype), x)
            for format in ("csr", "csc"):
                y = (to_pyst(m, dtype, format) @ pyst.asarray(x)).to_numpy()
                yield worst_relative(componentwise(y, ref, complex_), mag * eps(dtype))
            if n <= 400:
                b = rand(n + 3, 5, density=0.5)
                ref, mag = exact_products(m.astype(dtype), b.astype(dtype).toarray())
                for format in ("csr", "csc"):
                    y = S.to_dense(to_pyst(m, dtype, format) @ to_pyst(b, dtype, format)).to_numpy()
                    yield worst_relative(componentwise(y, ref, complex_), mag * eps(dtype))


def sum_errors():
    """|sum - exact| / (eps sum |x|) for pyst.sum of a sparse matrix over all entries, along the
    compressed axis (pairwise per line) and across it (compensated per position)."""
    rng = np.random.default_rng(20)
    for dtype in DTYPES:
        complex_ = np.dtype(dtype).kind == "c"
        for n, density in ((1, 1.0), (50, 0.1), (400, 0.02), (200, 0.9)):
            m = ss.random(n, n + 3, density=density, random_state=rng)
            m = m - 0.5 * ss.random(n, n + 3, density=density, random_state=rng)
            if complex_:
                m = m + 1j * ss.random(n, n + 3, density=density, random_state=rng)
            dense = m.astype(dtype).toarray().astype(np.complex128)
            for format in ("csr", "csc"):
                a = to_pyst(m, dtype, format)
                for axis in (None, 0, 1):
                    got = pyst.sum(a, axis=axis)
                    got = np.asarray(got.to_numpy() if axis is not None else got)
                    if axis is None:
                        lines = dense.reshape(1, -1)
                    else:
                        lines = np.moveaxis(dense, axis, -1).reshape(-1, dense.shape[axis])
                    exact = np.array([complex(math.fsum(r.real), math.fsum(r.imag)) for r in lines])
                    scale = np.abs(lines).sum(axis=1) * eps(dtype)
                    yield worst_relative(componentwise(got.ravel(), exact, complex_), scale)


def refactorize_errors():
    """The backward error of factor_solve after refactorize with new values on the same pattern,
    for every kind of factor."""
    rng = np.random.default_rng(21)
    for dtype in DTYPES:
        complex_ = np.dtype(dtype).kind == "c"
        sets = (
            ("cholesky", list(spd_matrices(dtype))[:5]),
            ("ldlt", list(indefinite_matrices(dtype))[:4]),
            ("lu", list(general_matrices(dtype))[:5]),
        )
        for kind, matrices in sets:
            for m in matrices:
                n = m.shape[0]
                f = S.factorize(to_pyst(m, dtype), kind=kind)
                m2 = m.tocsc(copy=True)
                m2.data = m2.data * (1 + 0.2 * rng.standard_normal(m2.data.size))
                if kind != "lu":
                    m2 = ((m2 + m2.conj().T) / 2).tocsc()
                if kind == "cholesky":
                    m2 = (m2 + ss.diags(np.asarray(abs(m2).sum(axis=1)).ravel())).tocsc()
                m2 = m2 + 0 * m
                b = rng.standard_normal((n, 2)) + (
                    1j * rng.standard_normal((n, 2)) if complex_ else 0
                )
                b = b.astype(dtype)
                x = S.factor_solve(S.refactorize(f, to_pyst(m2, dtype)), pyst.asarray(b))
                x = x.to_numpy().astype(np.complex128)
                a = m2.astype(dtype).astype(np.complex128)
                anorm = float(abs(a).sum(axis=1).max())
                yield norm(a @ x - b) / ((anorm * norm(x) + norm(b)) * n * eps(dtype))


def incomplete_errors():
    """ILU(0) and IC(0) are the exact factors when the pattern admits no fill (tridiagonal and
    block-diagonal matrices): the backward error of factor_solve with them."""
    rng = np.random.default_rng(22)
    for dtype in DTYPES:
        complex_ = np.dtype(dtype).kind == "c"
        for n in (1, 5, 1000, 20000):
            sub = rng.standard_normal(max(n - 1, 0)) + (
                1j * rng.standard_normal(max(n - 1, 0)) if complex_ else 0
            )
            sup = rng.standard_normal(max(n - 1, 0)) + (
                1j * rng.standard_normal(max(n - 1, 0)) if complex_ else 0
            )
            # Diagonally dominant, so that IC(0) of the Hermitian matrix exists.
            reach = np.abs(np.concatenate([[0], sub])) + np.abs(np.concatenate([sub, [0]]))
            diag = 1 + reach + np.abs(rng.standard_normal(n))
            general = ss.diags([sub, diag, sup], [-1, 0, 1], shape=(n, n)).tocsc()
            hermitian = ss.diags([sub, diag, sub.conj()], [-1, 0, 1], shape=(n, n)).tocsc()
            for kind, m in (("lu", general), ("cholesky", hermitian)):
                f = S.incomplete_factorize(to_pyst(m, dtype, "csr"), kind=kind)
                b = rng.standard_normal(n).astype(dtype)
                x = S.factor_solve(f, pyst.asarray(b)).to_numpy().astype(np.complex128)
                a = m.astype(dtype).astype(np.complex128)
                anorm = float(abs(a).sum(axis=1).max())
                yield norm(a @ x - b) / ((anorm * norm(x) + norm(b)) * n * eps(dtype))


MEASURES = {
    "matmul": product_errors,
    "sum": sum_errors,
    "refactorize": refactorize_errors,
    "incomplete_factorize": incomplete_errors,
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
