# SPDX-License-Identifier: MIT
"""pystat.linalg against the backward-error bounds of contracts/linalg.toml.

Each measure is a normwise error in units of n·ε of the computation dtype, taken over random
matrices of several sizes, condition numbers and dtypes (docs/design/linalg.md section 1), and
over matrices built to be hard: condition numbers 1/ε and 10/ε, graded, Hilbert, nearly singular,
Kahan's matrix, Jordan blocks, clustered eigenvalues. Forward errors are measured against values
in ball arithmetic (python-flint) or mpmath, divided by the condition number.
"""

import math
import pathlib
import tomllib

import numpy as np
import pytest

import pystat as pyst

L = pyst.linalg
CONTRACT = tomllib.loads(
    (pathlib.Path(__file__).resolve().parents[2] / "contracts" / "linalg.toml").read_text()
)
SIZES = [1, 2, 5, 17, 64, 150]
CONDITIONS = [1.0, 1e4, 1e10]
# Sizes of the hard matrices of `ill_conditioned`.
ILL_SIZES = [2, 7, 33, 100]
DTYPES = [np.float32, np.float64, np.complex64, np.complex128]


def eps(dtype) -> float:
    return float(np.finfo(dtype).eps)


def ill_conditioned(rng, n, dtype, kind="general"):
    """Hard matrices of order n with a name: singular values down to ε and ε/10 of the largest,
    graded rows and columns, the Hilbert matrix, a nearly singular matrix, Kahan's matrix, a
    Jordan block in a rotated basis, and for Hermitian kinds clustered eigenvalues."""
    real = np.dtype(dtype).kind == "f"
    e = eps(dtype)
    single = dtype in (np.float32, np.complex64)

    def draw(*shape):
        z = rng.standard_normal(shape)
        return z if real else z + 1j * rng.standard_normal(shape)

    def unitary():
        return np.linalg.qr(draw(n, n))[0]

    i = np.arange(n)
    hilbert = 1.0 / (i[:, None] + i[None, :] + 1)
    grade = np.geomspace(1.0, 1e-6 if single else 1e-12, n)
    out = {}
    if kind == "general":
        for c in (1 / e, 10 / e):
            out[f"cond {c:.0e}"] = (
                unitary() @ np.diag(np.geomspace(1, 1 / c, n)) @ unitary().conj().T
            )
        out["graded"] = grade[:, None] * draw(n, n) * grade[None, :]
        out["row graded"] = grade[:, None] * draw(n, n)
        out["hilbert"] = hilbert
        if n > 1:
            out["nearly singular"] = draw(n, n - 1) @ draw(n - 1, n) + 1e3 * e * draw(n, n)
        out["kahan"] = kahan(n)
        q = unitary()
        out["jordan"] = q @ (0.5 * np.eye(n) + np.eye(n, k=1)) @ q.conj().T
    elif kind in ("symmetric", "hermitian"):
        signs = np.where(i % 2 == 0, 1.0, -1.0)
        q = unitary()
        out["cond 1/eps"] = q @ np.diag(signs * np.geomspace(1, e, n)) @ q.conj().T
        cluster = 1 + 1e-13 * i * (i < n - 1) + 2.0 * (i == n - 1)
        out["clustered"] = q @ np.diag(cluster) @ q.conj().T
        out["hilbert"] = hilbert
        h = draw(n, n)
        out["graded"] = grade[:, None] * (h + h.conj().T) * grade[None, :]
        if kind == "symmetric" and not real:
            z = draw(n, n)
            out = {"complex symmetric": z + z.T}
    elif kind == "positive_definite":
        q = unitary()
        out["cond 1e-2/eps"] = q @ np.diag(np.geomspace(1, 100 * e, n)) @ q.conj().T
        h = draw(n, n)
        out["graded"] = grade[:, None] * (h @ h.conj().T / n + np.eye(n)) * grade[None, :]
        if np.linalg.cond(hilbert) < 0.01 / e:
            out["hilbert"] = hilbert
    else:
        out["kahan"] = kahan(n)
        out["graded"] = np.triu(grade[:, None] * draw(n, n) + np.diag(grade))
        if kind == "lower":
            out = {k: v.conj().T for k, v in out.items()}
    return {k: v.astype(dtype) for k, v in out.items()}


def kahan(n, theta=1.2):
    """Kahan's upper triangular matrix: rows scaled by sⁱ, -c above the unit diagonal."""
    s, c = math.sin(theta), math.cos(theta)
    return np.diag(s ** np.arange(n)) @ (np.eye(n) + np.triu(-c * np.ones((n, n)), 1))


def matrix(rng, n, cond, dtype, kind="general"):
    """A random matrix with singular values spread geometrically from 1 to 1/cond."""
    real = np.dtype(dtype).kind == "f"
    if dtype in (np.float32, np.complex64) and cond > 1e5:
        cond = 1e5

    def unitary():
        z = rng.standard_normal((n, n)) + (0 if real else 1j * rng.standard_normal((n, n)))
        q, r = np.linalg.qr(z)
        return q

    s = np.geomspace(1.0, 1.0 / cond, n)
    if kind == "general":
        a = unitary() @ np.diag(s) @ unitary().conj().T
    elif kind in ("symmetric", "hermitian"):
        q = unitary()
        signs = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
        a = q @ np.diag(s * signs) @ q.conj().T
        if kind == "symmetric" and not real:
            z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
            a = (z + z.T) / 2
    elif kind == "positive_definite":
        q = unitary()
        a = q @ np.diag(s) @ q.conj().T
    else:
        a = np.tril(rng.standard_normal((n, n)) + 3 * np.eye(n))
        if not real:
            a = a + 1j * np.tril(rng.standard_normal((n, n)))
        if kind == "upper":
            a = a.T
    return a.astype(dtype)


def norm(x) -> float:
    """The infinity norm of a matrix (largest row sum) or vector."""
    x = np.abs(np.asarray(x, dtype=complex))
    return float(np.max(np.sum(x, axis=-1))) if x.ndim == 2 else float(np.max(x))


def solve_error(a, x, b, n, dtype) -> float:
    a, x, b = (np.asarray(v, dtype=np.complex128) for v in (a, x, b))
    r = a @ x - b
    return norm(r) / ((norm(a) * norm(x) + norm(b)) * n * eps(dtype))


def factor_error(a, f, n, dtype) -> float:
    a, f = (np.asarray(v, dtype=np.complex128) for v in (a, f))
    return norm(a - f) / (norm(a) * n * eps(dtype))


def read_matrix(a, kind):
    """The matrix a solver sees: the named triangle, or the lower one mirrored."""
    if kind == "lower":
        return np.tril(a)
    if kind == "upper":
        return np.triu(a)
    if kind == "general":
        return a
    low = np.tril(a, -1)
    diag = np.diag(np.diag(a))
    if kind == "symmetric":
        return low + low.T + diag
    return low + low.conj().T + diag.real


def cases(kind="general", hard=True):
    """Random matrices of every size, condition number and dtype, then (with `hard`) the
    matrices of `ill_conditioned`."""
    rng = np.random.default_rng(7)
    for dtype in DTYPES:
        for n in SIZES:
            for cond in CONDITIONS:
                yield dtype, n, matrix(rng, n, cond, dtype, kind)
        if hard:
            for n in ILL_SIZES:
                for a in ill_conditioned(rng, n, dtype, kind).values():
                    yield dtype, n, a


def measure(name: str) -> float:
    worst = 0.0
    rng = np.random.default_rng(11)
    structure = CONTRACT[name].get("structure")
    with pyst.warnings.ignore(pyst.warnings.ConditioningWarning):
        if name.startswith("inv"):
            kind = structure or "general"
            for dtype, n, a in cases(kind):
                m = read_matrix(a, kind).astype(complex)
                if kind in ("symmetric", "hermitian") and np.linalg.cond(m, 1) * eps(dtype) > 1:
                    # Bunch-Kaufman inverses hold their bound up to condition numbers of 1/ε.
                    continue
                x = L.inv(pyst.asarray(a), structure=kind).to_numpy()
                # The general inverse solves aᵀ xᵀ = I, which bounds the left residual x a - I;
                # a structured inverse is bounded on one side, x a - I or a x - I.
                left = norm(x @ m - np.eye(n))
                residual = left if kind == "general" else min(left, norm(m @ x - np.eye(n)))
                worst = max(worst, residual / (norm(m) * norm(x) * n * eps(dtype)))
        elif name.startswith("solve_unit_diagonal"):
            for kind in ("lower", "upper"):
                for dtype, n, a in cases(kind):
                    b = rng.standard_normal((n, 3)).astype(dtype)
                    x = L.solve(
                        pyst.asarray(a), pyst.asarray(b), structure=kind, unit_diagonal=True
                    )
                    m = read_matrix(a, kind).astype(complex)
                    np.fill_diagonal(m, 1.0)
                    worst = max(worst, solve_error(m, x.to_numpy(), b, n, dtype))
        elif name == "solve" or (structure is not None and name.startswith("solve")):
            kind = structure or "general"
            for dtype, n, a in cases(kind):
                b = rng.standard_normal((n, 3)).astype(dtype)
                for transpose in (False, True):
                    x = L.solve(
                        pyst.asarray(a), pyst.asarray(b), structure=kind, transpose=transpose
                    )
                    m = read_matrix(a, kind)
                    if transpose:
                        m = m.conj().T if np.dtype(dtype).kind == "c" else m.T
                    worst = max(worst, solve_error(m, x.to_numpy(), b, n, dtype))
        elif name in FORWARD:
            worst = FORWARD[name]()
        elif name == "logdet":
            for dtype, n, a in cases():
                ac = a.astype(np.complex128)
                with np.errstate(all="ignore"):
                    ref_sign, ref = np.linalg.slogdet(ac)
                if not np.isfinite(ref):
                    continue
                sign, got = L.logdet(pyst.asarray(a))
                cond = np.linalg.cond(ac, 1)
                # An error in log |det| is a relative error of det, bounded by cond n eps.
                err = abs(got - ref) + abs(complex(sign) - ref_sign)
                worst = max(worst, err / (cond * n * eps(dtype)))
        elif name == "eig_generalized":
            for dtype, n, a in cases():
                b = matrix(rng, n, 10.0, dtype)
                w, v = L.eig(pyst.asarray(a), b=pyst.asarray(b))
                w, v = w.to_numpy(), v.to_numpy().astype(complex)
                ac, bc = a.astype(complex), b.astype(complex)
                finite = np.isfinite(w)
                residual = norm((ac @ v - (bc @ v) * w)[:, finite])
                scale = (norm(ac) + norm(bc) * float(np.max(np.abs(w[finite])))) * norm(v)
                worst = max(worst, residual / (scale * n * eps(dtype)))
        elif name == "cond_estimate":
            # The estimate is a lower bound of the 1-norm condition number: the measure is the
            # largest underestimation factor.
            for _, _, a in cases():
                exact = np.linalg.cond(a.astype(np.complex128), 1)
                got = L.cond(pyst.asarray(a), ord=1, estimate=True)
                worst = max(worst, exact / got)
        elif name == "lu":
            for dtype, n, a in cases():
                l, u, perm = L.lu(pyst.asarray(a))
                worst = max(
                    worst,
                    factor_error(
                        a[perm.to_numpy()], l.to_numpy().astype(complex) @ u.to_numpy(), n, dtype
                    ),
                )
        elif name == "lu_solve":
            for dtype, n, a in cases():
                b = rng.standard_normal(n).astype(dtype)
                f = L.lu(pyst.asarray(a), packed=True)
                x = L.lu_solve(f.lu, f.permutation, pyst.asarray(b)).to_numpy()
                worst = max(worst, solve_error(a, x, b, n, dtype))
        elif name == "cholesky":
            for dtype, n, a in cases("positive_definite"):
                c = L.cholesky(pyst.asarray(a)).to_numpy().astype(complex)
                worst = max(worst, factor_error(a, c @ c.conj().T, n, dtype))
        elif name == "cholesky_solve":
            for dtype, n, a in cases("positive_definite"):
                b = rng.standard_normal(n).astype(dtype)
                c = L.cholesky(pyst.asarray(a))
                x = L.cholesky_solve(c, pyst.asarray(b)).to_numpy()
                worst = max(worst, solve_error(a, x, b, n, dtype))
        elif name == "det":
            for dtype, n, a in cases():
                with np.errstate(all="ignore"):
                    ref = np.linalg.det(a.astype(np.complex128))
                # A determinant outside the range of the dtype over- or underflows, as it should.
                info = np.finfo(dtype)
                if not (np.isfinite(ref) and 1e3 * info.tiny < abs(ref) < 1e-3 * info.max):
                    continue
                cond = np.linalg.cond(a.astype(np.complex128), 1)
                err = abs(complex(L.det(pyst.asarray(a))) - ref) / abs(ref)
                worst = max(worst, err / (cond * n * eps(dtype)))
        elif name == "trace":
            for dtype, n, a in cases():
                ref = math.fsum(np.diag(a).astype(np.complex128).real) + 1j * math.fsum(
                    np.diag(a).astype(np.complex128).imag
                )
                scale = max(1e-300, float(np.sum(np.abs(np.diag(a)))))
                worst = max(
                    worst, abs(complex(L.trace(pyst.asarray(a))) - ref) / (scale * n * eps(dtype))
                )
        elif name in ("qr", "qr_pivoted"):
            for dtype, a in rectangular_cases():
                n = max(a.shape)
                if name == "qr":
                    q, r = L.qr(pyst.asarray(a))
                    target = a
                else:
                    q, r, perm = L.qr(pyst.asarray(a), pivoting=True)
                    target = a[:, perm.to_numpy()]
                q = q.to_numpy().astype(complex)
                worst = max(
                    worst,
                    factor_error(target, q @ r.to_numpy(), n, dtype),
                    orthogonality(q, n, dtype),
                )
        elif name == "svd":
            for dtype, a in rectangular_cases():
                n = max(a.shape)
                u, s_, vh = L.svd(pyst.asarray(a))
                u, vh = u.to_numpy().astype(complex), vh.to_numpy().astype(complex)
                worst = max(
                    worst,
                    factor_error(a, (u * s_.to_numpy()) @ vh, n, dtype),
                    orthogonality(u, n, dtype),
                    orthogonality(vh.conj().T, n, dtype),
                )
        elif name == "eig_hermitian":
            for dtype, n, a in cases("hermitian"):
                m = read_matrix(a, "hermitian")
                w, v = L.eig(pyst.asarray(a), structure="hermitian")
                v = v.to_numpy().astype(complex)
                residual = norm(m @ v - v * w.to_numpy())
                worst = max(
                    worst, residual / (norm(m) * n * eps(dtype)), orthogonality(v, n, dtype)
                )
        elif name == "eig_hermitian_subset":
            for dtype, n, a in cases("hermitian"):
                m = read_matrix(a, "hermitian")
                first, last = n // 4, max(n // 4 + 1, (3 * n) // 4)
                w, v = L.eig(pyst.asarray(a), structure="hermitian", index_range=(first, last))
                v = v.to_numpy().astype(complex)
                residual = norm(m @ v - v * w.to_numpy())
                worst = max(
                    worst, residual / (norm(m) * n * eps(dtype)), orthogonality(v, n, dtype)
                )
        elif name == "eig":
            for dtype, n, a in cases():
                w, v = L.eig(pyst.asarray(a))
                v = v.to_numpy().astype(complex)
                residual = norm(a @ v - v * w.to_numpy())
                worst = max(worst, residual / (norm(a) * norm(v) * n * eps(dtype)))
        elif name == "eig_generalized_hermitian":
            for dtype, n, a in cases("hermitian"):
                b = matrix(rng, n, 10.0, dtype, "positive_definite")
                m, bm = read_matrix(a, "hermitian"), read_matrix(b, "hermitian")
                w, v = L.eig(pyst.asarray(a), b=pyst.asarray(b), structure="hermitian")
                v, w = v.to_numpy().astype(complex), w.to_numpy()
                residual = norm(m @ v - (bm @ v) * w)
                scale = (norm(m) + norm(bm) * float(np.max(np.abs(w)))) * norm(v)
                worst = max(worst, residual / (scale * n * eps(dtype)))
        elif name == "least_squares":
            # Pivoted QR does not reveal the numerical rank of Kahan's matrix: the discarded
            # block of r is far above the rank tolerance, so only the SVD meets the bound there.
            hard = [(dtype, kahan(100).astype(dtype), ("svd",)) for dtype in DTYPES]
            easy = [(dtype, a, ("qr", "svd")) for dtype, a in rectangular_cases(tall=True)]
            for dtype, a, methods in [*easy, *hard]:
                n = max(a.shape)
                b = rng.standard_normal(a.shape[0]).astype(dtype)
                for method in methods:
                    x, _ = L.least_squares(pyst.asarray(a), pyst.asarray(b), method=method)
                    x = x.to_numpy().astype(complex)
                    ac = a.astype(complex)
                    # The optimality residual a^H (a x - b) against its natural scale.
                    r = ac.conj().T @ (ac @ x - b)
                    scale = norm(ac) * (norm(ac) * norm(x) + norm(b))
                    worst = max(worst, norm(r) / (scale * n * eps(dtype)))
        elif name == "pinv":
            for dtype, a in rectangular_cases():
                n = max(a.shape)
                x = L.pinv(pyst.asarray(a)).to_numpy().astype(complex)
                ac = a.astype(complex)
                worst = max(
                    worst, norm(ac @ x @ ac - ac) / (norm(ac) * norm(x) * norm(ac) * n * eps(dtype))
                )
        elif name in ("matrix_norm", "vector_norm"):
            for dtype, a in rectangular_cases():
                n = a.size
                ac = a.astype(np.complex128)
                exact = {
                    "fro": math.sqrt(math.fsum(np.abs(ac.ravel()) ** 2)),
                    1: max(math.fsum(np.abs(c)) for c in ac.T),
                    np.inf: max(math.fsum(np.abs(c)) for c in ac),
                }
                if name == "matrix_norm" and max(a.shape) <= 17:
                    import mpmath

                    mpmath.mp.dps = 40
                    sv = mpmath.svd_c(mpmath.matrix(ac.tolist()), compute_uv=False)
                    exact[2] = float(max(sv))
                    exact["nuc"] = float(mpmath.fsum(sv))
                for o, ref in exact.items():
                    if name == "matrix_norm":
                        got = L.matrix_norm(pyst.asarray(a), ord=o)
                    else:
                        got = (
                            L.vector_norm(pyst.asarray(a), ord=2 if o == "fro" else o)
                            if o != np.inf
                            else ref
                        )
                        if o == 1:
                            ref = math.fsum(np.abs(ac.ravel()))
                    worst = max(worst, abs(got - ref) / (ref * n * eps(dtype)))
            if name == "vector_norm":
                worst = max(worst, vector_norm_error())
        elif name == "cond":
            for dtype, n, a in cases():
                ac = a.astype(np.complex128)
                ref = np.linalg.cond(ac)
                got = L.cond(pyst.asarray(a))
                if not np.isfinite(ref):
                    # Singular to working precision: the condition number must say so.
                    worst = max(worst, 0.0 if got > 1 / eps(dtype) else math.inf)
                    continue
                worst = max(worst, abs(got - ref) / (ref * ref * n * eps(dtype)))
            # The other norms from the inverse, against the inverse in ball arithmetic.
            for dtype, n, a in forward_cases("general"):
                inverse = from_ball(ball_matrix(a).inv())
                ac = a.astype(np.complex128)
                for o in (1, np.inf, "fro"):
                    ref = np.linalg.norm(ac, o) * np.linalg.norm(inverse, o)
                    got = L.cond(pyst.asarray(a), ord=o)
                    worst = max(worst, abs(got - ref) / (ref * ref * n * eps(dtype)))
        elif name == "rank":
            for dtype in DTYPES:
                for k in (0, 1, 3, 7):
                    left = rng.standard_normal((20, k)).astype(dtype)
                    right = rng.standard_normal((k, 15)).astype(dtype)
                    worst = max(worst, abs(L.rank(pyst.asarray(left @ right)) - k))
        elif name == "ldl":
            for dtype, n, a in cases("hermitian"):
                for hermitian in (True, False):
                    kind = "hermitian" if hermitian else "symmetric"
                    m = read_matrix(a, kind)
                    l, d, perm = L.ldl(pyst.asarray(a), structure=kind)
                    l, d, p = l.to_numpy().astype(complex), d.to_numpy(), perm.to_numpy()
                    adj = l.conj().T if hermitian else l.T
                    worst = max(worst, factor_error(m[p][:, p], l @ d @ adj, n, dtype))
        elif name == "cholesky_update":
            for dtype, n, a in cases("positive_definite"):
                v = (0.3 * rng.standard_normal(n)).astype(dtype)
                m = read_matrix(a, "positive_definite").astype(complex)
                vv = np.outer(v, v.conj()).astype(complex)
                c = L.cholesky(pyst.asarray(a))
                up = L.cholesky_update(c, pyst.asarray(v)).to_numpy().astype(complex)
                worst = max(worst, factor_error(m + vv, up @ up.conj().T, n, dtype))
                factor = up if np.dtype(dtype).kind == "c" else up.real
                try:
                    down = L.cholesky_update(
                        pyst.asarray(factor.astype(dtype)), pyst.asarray(v), downdate=True
                    )
                except pyst.LinAlgError:
                    # Downdating to a matrix whose condition number is near 1/ε can leave it
                    # numerically indefinite, which the downdate reports.
                    if np.linalg.cond(m) * eps(dtype) > 1e-3:
                        continue
                    raise
                down = down.to_numpy().astype(complex)
                worst = max(worst, factor_error(m, down @ down.conj().T, n, dtype))
        elif name in ("solve_banded", "solve_banded_positive_definite"):
            pd = name.endswith("definite")
            for dtype, n, band, lo, up in banded_cases(pd):
                ab = np.zeros((lo + up + 1, n), dtype=dtype)
                for i in range(n):
                    for j in range(n):
                        if -up <= i - j <= lo:
                            ab[up + i - j, j] = band[i, j]
                b = rng.standard_normal(n).astype(dtype)
                structure = "positive_definite" if pd else "general"
                x = L.solve_banded(
                    pyst.asarray(ab),
                    pyst.asarray(b),
                    lower_bandwidth=lo,
                    upper_bandwidth=None if pd else up,
                    structure=structure,
                )
                m = band if not pd else np.tril(band) + np.tril(band, -1).conj().T
                worst = max(worst, solve_error(m, x.to_numpy(), b, n, dtype))
        elif name == "solve_toeplitz":
            for dtype in DTYPES:
                for n in SIZES:
                    real = np.dtype(dtype).kind == "f"
                    # Symmetric positive definite (autocovariances) and diagonally dominant cases.
                    lag = 0.7 ** np.arange(n)
                    for c, r in ((lag, lag), (rng.standard_normal(n), rng.standard_normal(n))):
                        c = c.astype(dtype)
                        r = r.astype(dtype)
                        if not real:
                            c = c + 0j
                        c[0] = r[0] = 1.0 + (0 if c is lag else 2 * n**0.5)
                        t = np.array(
                            [[c[i - j] if i >= j else r[j - i] for j in range(n)] for i in range(n)]
                        )
                        b = rng.standard_normal(n).astype(dtype)
                        x = L.solve_toeplitz(pyst.asarray(c), pyst.asarray(r), pyst.asarray(b))
                        worst = max(worst, solve_error(t, x.to_numpy(), b, n, dtype))
        elif name == "matrix_power":
            import mpmath

            for dtype in DTYPES:
                for n in (2, 5, 12):
                    a = (rng.standard_normal((n, n)) / math.sqrt(n)).astype(dtype)
                    for k in (2, 7, -3):
                        got = L.matrix_power(pyst.asarray(a), k).to_numpy().astype(complex)
                        exact = mpmath.matrix(a.astype(complex).tolist()) ** k
                        ref = np.array(exact.tolist(), dtype=complex)
                        scale = (
                            norm(a) ** abs(k)
                            if k > 0
                            else norm(np.linalg.inv(a.astype(complex))) ** abs(k)
                        )
                        worst = max(worst, norm(got - ref) / (scale * abs(k) * n * eps(dtype)))
        elif name == "cross":
            for dtype in DTYPES:
                u = rng.standard_normal((50, 3)).astype(dtype)
                v = rng.standard_normal((50, 3)).astype(dtype)
                got = L.cross(pyst.asarray(u), pyst.asarray(v)).to_numpy().astype(complex)
                ref = np.cross(u.astype(complex), v.astype(complex))
                scale = np.linalg.norm(u.astype(complex), axis=1) * np.linalg.norm(
                    v.astype(complex), axis=1
                )
                worst = max(
                    worst, float(np.max(np.abs(got - ref).max(axis=1) / (scale * eps(dtype))))
                )
        elif name in ("kron", "block_diag", "toeplitz", "circulant", "hankel"):
            for dtype in DTYPES:
                a = rng.standard_normal((3, 4)).astype(dtype)
                b = rng.standard_normal((2, 5)).astype(dtype)
                c = rng.standard_normal(6).astype(dtype)
                if name == "kron":
                    got, ref = L.kron(pyst.asarray(a), pyst.asarray(b)), np.kron(a, b)
                elif name == "block_diag":
                    got = L.block_diag([pyst.asarray(a), pyst.asarray(b)])
                    ref = np.zeros((5, 9), dtype=dtype)
                    ref[:3, :4], ref[3:, 4:] = a, b
                elif name == "toeplitz":
                    got = L.toeplitz(pyst.asarray(c), r=pyst.asarray(c[::-1].copy()))
                    ref = np.array(
                        [
                            [c[i - j] if i >= j else c[::-1][j - i] for j in range(6)]
                            for i in range(6)
                        ]
                    )
                elif name == "circulant":
                    got = L.circulant(pyst.asarray(c))
                    ref = np.array([[c[(i - j) % 6] for j in range(6)] for i in range(6)])
                else:
                    got = L.hankel(pyst.asarray(c), r=pyst.asarray(c))
                    ref = np.array(
                        [
                            [c[i + j] if i + j < 6 else c[i + j - 5] for j in range(6)]
                            for i in range(6)
                        ]
                    )
                worst = max(worst, float(np.max(np.abs(got.to_numpy() - ref))))
        elif name in ("qr_update", "qr_insert", "qr_delete"):
            for dtype, a in rectangular_cases():
                m, n = a.shape
                real = np.dtype(dtype).kind == "f"

                def draw(*shape, real=real, dtype=dtype):
                    z = rng.standard_normal(shape)
                    return (z if real else z + 1j * rng.standard_normal(shape)).astype(dtype)

                for mode in ("complete", "reduced"):
                    q, r = L.qr(pyst.asarray(a), mode=mode)
                    if name == "qr_update":
                        u, v = draw(m), draw(n)
                        q2, r2 = L.qr_update(q, r, pyst.asarray(u), pyst.asarray(v))
                        target = a.astype(complex) + np.outer(u, v.conj())
                        # The natural scale of a + u vᴴ, which may cancel.
                        scale = norm(a) + norm(u) * norm(v)
                    elif name == "qr_insert":
                        x = draw(n)
                        q2, r2 = L.qr_insert(q, r, pyst.asarray(x), m // 2, axis=0)
                        target = np.insert(a.astype(complex), m // 2, x, axis=0)
                        q3, r3 = L.qr_insert(q, r, pyst.asarray(draw(m)), n // 2, axis=1)
                        worst = max(
                            worst, orthogonality(q3.to_numpy().astype(complex), max(m, n), dtype)
                        )
                    else:
                        if m < 2 or n < 2:
                            continue
                        q2, r2 = L.qr_delete(q, r, m // 2, axis=0)
                        target = np.delete(a.astype(complex), m // 2, axis=0)
                    q2 = q2.to_numpy().astype(complex)
                    size = max(m, n)
                    if name != "qr_update":
                        scale = norm(target)
                    difference = norm(target - q2 @ r2.to_numpy()) / (scale * size * eps(dtype))
                    worst = max(worst, difference, orthogonality(q2, size, dtype))
        elif name == "hessenberg":
            for dtype, n, a in cases():
                h, q = L.hessenberg(pyst.asarray(a))
                q = q.to_numpy().astype(complex)
                worst = max(
                    worst,
                    factor_error(a, q @ h.to_numpy() @ q.conj().T, n, dtype),
                    orthogonality(q, n, dtype),
                )
        elif name in ("schur", "schur_sorted"):
            for dtype, n, a in cases():
                outputs = ("real", "complex") if np.dtype(dtype).kind == "f" else ("complex",)
                for output in outputs:
                    sort = "left_half_plane" if name == "schur_sorted" else None
                    t, z, _ = L.schur(pyst.asarray(a), output=output, sort=sort)
                    z = z.to_numpy().astype(complex)
                    worst = max(
                        worst,
                        factor_error(a, z @ t.to_numpy() @ z.conj().T, n, dtype),
                        orthogonality(z, n, dtype),
                    )
        elif name == "qz":
            for dtype, n, a in cases():
                b = matrix(rng, n, 10.0, dtype)
                aa, bb, q, z = list(
                    L.qz(
                        pyst.asarray(a),
                        pyst.asarray(b),
                        output="complex",
                        sort="inside_unit_circle",
                    )
                )[:4]
                q, z = q.to_numpy().astype(complex), z.to_numpy().astype(complex)
                worst = max(
                    worst,
                    factor_error(a, q @ aa.to_numpy() @ z.conj().T, n, dtype),
                    factor_error(b, q @ bb.to_numpy() @ z.conj().T, n, dtype),
                    orthogonality(q, n, dtype),
                    orthogonality(z, n, dtype),
                )
        elif name == "polar":
            for dtype, a in rectangular_cases():
                n = max(a.shape)
                for side in ("right", "left"):
                    u, pp = L.polar(pyst.asarray(a), side=side)
                    u, pp = u.to_numpy().astype(complex), pp.to_numpy()
                    rec = u @ pp if side == "right" else pp @ u
                    basis = u if u.shape[0] >= u.shape[1] else u.conj().T
                    worst = max(
                        worst, factor_error(a, rec, n, dtype), orthogonality(basis, n, dtype)
                    )
        elif name in ("null_space", "column_space"):
            for dtype in DTYPES:
                for k in (1, 3):
                    left = rng.standard_normal((9, k)).astype(dtype)
                    right = rng.standard_normal((k, 6)).astype(dtype)
                    a = left @ right
                    basis = getattr(L, name)(pyst.asarray(a)).to_numpy().astype(complex)
                    if name == "null_space":
                        residual = norm(a.astype(complex) @ basis) / (norm(a) * 9 * eps(dtype))
                        worst = max(worst, residual, abs(basis.shape[1] - (6 - k)))
                    else:
                        proj = basis @ basis.conj().T @ a.astype(complex) - a
                        worst = max(
                            worst, norm(proj) / (norm(a) * 9 * eps(dtype)), abs(basis.shape[1] - k)
                        )
                    worst = max(worst, orthogonality(basis, 9, dtype))
        elif name == "subspace_angles":
            for dtype in DTYPES:
                for delta in (1e-3, 1e-9, 1.0):
                    x = rng.standard_normal((20, 3)).astype(dtype)
                    y = (x + delta * rng.standard_normal((20, 3))).astype(dtype)
                    got = L.subspace_angles(pyst.asarray(x), pyst.asarray(y)).to_numpy()
                    import scipy.linalg

                    ref = np.sort(
                        scipy.linalg.subspace_angles(
                            x.astype(np.complex128), y.astype(np.complex128)
                        )
                    )
                    # Absolute error in units of eps: angles are known to absolute accuracy.
                    worst = max(worst, float(np.max(np.abs(got - ref))) / (20 * eps(dtype)))
        elif name == "eig_tridiagonal":
            for dtype in (np.float32, np.float64):
                for n in SIZES:
                    d = rng.standard_normal(n).astype(dtype)
                    e = rng.standard_normal(max(n - 1, 0)).astype(dtype)
                    t = (
                        np.diag(d.astype(float))
                        + np.diag(e.astype(float), 1)
                        + np.diag(e.astype(float), -1)
                    )
                    for rng_kw in ({}, {"index_range": (n // 4, max(n // 4 + 1, n // 2))}):
                        w, v = L.eig_tridiagonal(pyst.asarray(d), pyst.asarray(e), **rng_kw)
                        v = v.to_numpy().astype(float)
                        residual = norm(t @ v - v * w.to_numpy()) / (
                            max(norm(t), 1e-300) * n * eps(dtype)
                        )
                        worst = max(worst, residual, orthogonality(v, n, dtype))
        elif name in ("expm", "sqrtm", "logm"):
            import mpmath

            mpmath.mp.dps = 40
            for dtype in DTYPES:
                real = np.dtype(dtype).kind == "f"
                for n in (2, 5, 9):
                    for scale in (0.05, 1.0, 6.0):
                        z = rng.standard_normal((n, n))
                        if not real:
                            z = z + 1j * rng.standard_normal((n, n))
                        if name == "expm":
                            a = (scale * z / math.sqrt(n)).astype(dtype)
                        else:
                            # Eigenvalues near the positive axis: spd plus a small perturbation.
                            spd = z @ z.conj().T / n + np.eye(n)
                            a = (scale * (spd + 0.1 * z / math.sqrt(n))).astype(dtype)
                        worst = max(worst, matrix_function_error(name, a))
                for n in (1, 2, 3, 6, 12) if name != "expm" else ():
                    # The logarithm of a matrix graded down to 1e-8 has a norm of 1e30.
                    smallest = 1e-8 if name == "sqrtm" else 1e-3
                    for a in function_cases(rng, n, dtype, True, smallest).values():
                        worst = max(worst, matrix_function_error(name, a))
        elif name == "expm_nonnormal":
            for dtype in DTYPES:
                for n in (1, 2, 3, 6, 12):
                    for a in function_cases(rng, n, dtype, False).values():
                        worst = max(worst, expm_condition_error(a))
        elif name in (
            "solve_sylvester",
            "solve_lyapunov",
            "solve_lyapunov_discrete",
            "solve_riccati",
            "solve_riccati_discrete",
        ):
            for dtype in DTYPES:
                real = np.dtype(dtype).kind == "f"

                def draw(*shape, real=real, dtype=dtype):
                    z = rng.standard_normal(shape)
                    return (z if real else z + 1j * rng.standard_normal(shape)).astype(dtype)

                for n in (2, 6, 17, 40):
                    a = draw(n, n) / math.sqrt(n)
                    ac = a.astype(complex)
                    if name == "solve_sylvester":
                        b, c = (
                            draw(n + 1, n + 1) / math.sqrt(n) + 3 * np.eye(n + 1, dtype=dtype),
                            draw(n, n + 1),
                        )
                        x = (
                            L.solve_sylvester(pyst.asarray(a), pyst.asarray(b), pyst.asarray(c))
                            .to_numpy()
                            .astype(complex)
                        )
                        res = ac @ x + x @ b.astype(complex) - c
                        scale = (norm(a) + norm(b)) * norm(x) + norm(c)
                    elif name.startswith("solve_lyapunov"):
                        q = draw(n, n)
                        q = (q @ q.conj().T).astype(dtype)
                        if name.endswith("discrete"):
                            a = (
                                0.8 * a / max(1.0, float(np.max(np.abs(np.linalg.eigvals(ac)))))
                            ).astype(dtype)
                            ac = a.astype(complex)
                            x = (
                                L.solve_lyapunov(pyst.asarray(a), pyst.asarray(q), discrete=True)
                                .to_numpy()
                                .astype(complex)
                            )
                            res = ac @ x @ ac.conj().T - x + q
                            scale = norm(a) ** 2 * norm(x) + norm(x) + norm(q)
                        else:
                            a = (a - 2 * np.eye(n)).astype(dtype)
                            ac = a.astype(complex)
                            x = (
                                L.solve_lyapunov(pyst.asarray(a), pyst.asarray(q))
                                .to_numpy()
                                .astype(complex)
                            )
                            res = ac @ x + x @ ac.conj().T + q
                            scale = 2 * norm(a) * norm(x) + norm(q)
                    else:
                        b = draw(n, max(1, n // 3))
                        qq = np.eye(n, dtype=dtype)
                        rr = np.eye(b.shape[1], dtype=dtype)
                        discrete = name.endswith("discrete")
                        x = L.solve_riccati(
                            pyst.asarray(a),
                            pyst.asarray(b),
                            pyst.asarray(qq),
                            pyst.asarray(rr),
                            discrete=discrete,
                        )
                        x = x.to_numpy().astype(complex)
                        bc = b.astype(complex)
                        if discrete:
                            g = ac.conj().T @ x @ bc
                            res = (
                                ac.conj().T @ x @ ac
                                - x
                                - g
                                @ np.linalg.solve(
                                    np.eye(bc.shape[1]) + bc.conj().T @ x @ bc, g.conj().T
                                )
                                + np.eye(n)
                            )
                            scale = (
                                norm(a) ** 2 * norm(x) + norm(x) + norm(g) ** 2 / max(1.0, 1.0) + 1
                            )
                        else:
                            res = ac.conj().T @ x + x @ ac - x @ bc @ bc.conj().T @ x + np.eye(n)
                            scale = 2 * norm(a) * norm(x) + norm(x) ** 2 * norm(b) ** 2 + 1
                    worst = max(worst, norm(res) / (scale * n * eps(dtype)))
        elif name.startswith("partial_"):
            worst = partial_measure(name)
        else:
            raise KeyError(name)
    return worst


def banded_cases(pd):
    """(dtype, n, band, lower, upper): diagonally dominant bands of the random matrices, then
    hard bands: Kahan's bidiagonal matrix, a tridiagonal Laplacian shifted to within 100 ε of
    singular, and graded bands (D T D for the positive definite structure)."""
    rng = np.random.default_rng(17)
    widths = ((1, 0), (3, 0)) if pd else ((1, 0), (1, 1), (2, 3))
    for dtype, n, a in cases("positive_definite" if pd else "general", hard=False):
        for lo, up in widths:
            band = np.array(
                [[a[i, j] if -up <= i - j <= lo else 0 for j in range(n)] for i in range(n)]
            )
            band = band + 2 * np.abs(band).sum(axis=1).max() * np.eye(n)
            yield dtype, n, band.astype(dtype), lo, up
    for dtype in DTYPES:
        e = eps(dtype)
        for n in ILL_SIZES:
            lap = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
            shift = 2 - 2 * math.cos(math.pi / (n + 1)) - 400 * e
            grade = np.geomspace(1.0, 1e-6 if e > 1e-10 else 1e-12, n)
            hard = [(lap - shift * np.eye(n), 1, 0 if pd else 1)]
            if pd:
                hard.append((grade[:, None] * lap * grade[None, :], 1, 0))
            else:
                hard.append((np.triu(np.tril(kahan(n), 1)), 0, 1))
                z = rng.standard_normal((n, n))
                hard.append((np.tril(np.triu(grade[:, None] * z, -2), 3) + np.diag(grade), 2, 3))
            for band, lo, up in hard:
                yield dtype, n, band.astype(dtype), lo, up


def function_cases(rng, n, dtype, positive, smallest=1e-8):
    """Hard arguments of matrix functions: Jordan blocks (plain and in a rotated basis), a
    non-normal triangular matrix in a rotated basis, clustered eigenvalues with a non-normal
    part, a graded triangular matrix (diagonal from 1 to `smallest`) and, with `positive`
    (eigenvalues away from the closed negative real axis, for sqrtm and logm), a nearly singular
    symmetric matrix."""
    real = np.dtype(dtype).kind == "f"
    z = rng.standard_normal((n, n)) + (0 if real else 1j * rng.standard_normal((n, n)))
    q = np.linalg.qr(z)[0]
    lam = 0.7 if positive else -0.4
    jordan = lam * np.eye(n) + np.eye(n, k=1)
    # Off-diagonal entries of 30 make the eigenvalues of a rotated 12 x 12 matrix move by
    # O(1) under rounding; the size of the non-normal part shrinks with n to keep them put.
    t = np.triu(rng.standard_normal((n, n)), 1) * (30 if n <= 6 else 3)
    t = t + np.diag(np.linspace(1, 2, n)) - (0 if positive else 1.5 * np.eye(n))
    cluster = (1 + 1e-9 * np.arange(n)) * (1 if positive else -1)
    out = {
        "jordan": q @ jordan @ q.conj().T,
        "jordan plain": jordan,
        "non-normal": q @ t @ q.conj().T,
        "clustered": q @ np.diag(cluster) @ q.conj().T + 1e-3 * np.triu(np.ones((n, n)), 1),
        "graded": np.diag(np.geomspace(1, smallest, n)) + 0.1 * np.triu(np.ones((n, n)), 1),
    }
    if positive:
        out["nearly singular"] = q @ np.diag(np.geomspace(1, 1e-10, n)) @ q.conj().T
        if real and dtype == np.float32:
            # Rounding to float32 moves eigenvalues of 1e-10 across zero.
            del out["nearly singular"]
    return {k: v.astype(dtype) for k, v in out.items()}


def ball_matrix(a, prec=256):
    """a as an exact acb matrix of python-flint."""
    import flint

    flint.ctx.prec = prec
    a = np.asarray(a, dtype=np.complex128)
    rows, cols = a.shape
    return flint.acb_mat(rows, cols, [flint.acb(v.real, v.imag) for v in a.ravel()])


def from_ball(m):
    rows, cols = m.nrows(), m.ncols()
    return np.array([[complex(m[i, j].mid()) for j in range(cols)] for i in range(rows)])


def matrix_function_error(name, a):
    """The measure of expm (forward error), sqrtm (residual) or logm (residual through the
    exponential, in ball arithmetic, relative to what the rounding of the logarithm allows:
    perturbing l by ε ||l|| moves exp(l) by up to kappa_exp(l) ε ||exp(l)||)."""
    n = a.shape[0]
    dtype = a.dtype.type
    got = getattr(L, name)(pyst.asarray(a)).to_numpy().astype(complex)
    if name == "expm":
        ref = from_ball(ball_matrix(a).exp())
        return norm(got - ref) / (norm(ref) * n * eps(dtype) * max(1.0, norm(a)))
    if name == "sqrtm":
        return norm(got @ got - a) / (norm(got) ** 2 * n * eps(dtype))
    import scipy.linalg

    back = from_ball(ball_matrix(got).exp())
    kappa = scipy.linalg.expm_cond(got)
    return norm(back - a) / (norm(a) * max(1.0, norm(got), kappa) * n * eps(dtype))


def expm_condition_error(a):
    """The relative Frobenius error of expm divided by the relative condition number of the
    exponential at a (at least 1, for the rounding of the result)."""
    import scipy.linalg

    n = a.shape[0]
    got = L.expm(pyst.asarray(a)).to_numpy().astype(complex)
    ref = from_ball(ball_matrix(a).exp())
    kappa = scipy.linalg.expm_cond(a.astype(np.complex128))
    err = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    return err / (max(1.0, kappa) * n * eps(a.dtype.type))


def forward_cases(kind):
    """Matrices up to order 33 for the forward errors: random ones of each condition number and
    the hard ones."""
    rng = np.random.default_rng(19)
    for dtype in DTYPES:
        for n in (1, 2, 7, 33):
            for cond in CONDITIONS:
                yield dtype, n, matrix(rng, n, cond, dtype, kind)
            if n > 1:
                for a in ill_conditioned(rng, n, dtype, kind).values():
                    yield dtype, n, a


def solve_forward_error() -> float:
    """||x - x_ref|| / (||x_ref|| cond(a) n eps) with x_ref and the inverse in ball arithmetic."""
    worst = 0.0
    rng = np.random.default_rng(23)
    with pyst.warnings.ignore(pyst.warnings.ConditioningWarning):
        for dtype, n, a in forward_cases("general"):
            b = rng.standard_normal((n, 2)).astype(dtype)
            x = L.solve(pyst.asarray(a), pyst.asarray(b)).to_numpy()
            exact = ball_matrix(a)
            ref = from_ball(exact.solve(ball_matrix(b)))
            cond = norm(a) * norm(from_ball(exact.inv()))
            err = norm(x - ref) / norm(ref)
            worst = max(worst, err / (cond * n * eps(dtype)))
    return worst


def eig_hermitian_values_error() -> float:
    """max |w - w_ref| / (||a||_2 n eps) with w_ref from mpmath at 40 digits."""
    import mpmath

    mpmath.mp.dps = 40
    worst = 0.0
    for dtype, n, a in forward_cases("hermitian"):
        m = read_matrix(a, "hermitian").astype(np.complex128)
        w = L.eig(pyst.asarray(a), structure="hermitian", vectors=False).to_numpy()
        if np.dtype(dtype).kind == "f":
            ref = mpmath.eigsy(mpmath.matrix(m.real.tolist()), eigvals_only=True)
        else:
            ref = mpmath.eighe(mpmath.matrix(m.tolist()), eigvals_only=True)
        ref = np.sort(np.array([float(v) for v in ref]))
        scale = float(np.max(np.abs(ref)))
        worst = max(worst, float(np.max(np.abs(w - ref))) / (scale * n * eps(dtype)))
    return worst


def svd_values_error() -> float:
    """max |s - s_ref| / (s_ref[0] max(m, n) eps) with s_ref from mpmath at 40 digits."""
    import mpmath

    mpmath.mp.dps = 40
    worst = 0.0
    rect = ((dtype, a) for dtype, a in rectangular_cases() if max(a.shape) <= 17)
    # mpmath's complex SVD takes seconds at order 33.
    square = (
        (dtype, a)
        for dtype, n, a in forward_cases("general")
        if n <= 7 or np.dtype(dtype).kind == "f"
    )
    for dtype, a in (*rect, *square):
        s = L.svd(pyst.asarray(a), vectors=False).to_numpy()
        ac = a.astype(np.complex128)
        if np.dtype(dtype).kind == "f":
            ref = mpmath.svd_r(mpmath.matrix(ac.real.tolist()), compute_uv=False)
        else:
            ref = mpmath.svd_c(mpmath.matrix(ac.tolist()), compute_uv=False)
        ref = np.sort(np.array([float(v) for v in ref]))[::-1]
        if ref[0] == 0:
            continue
        worst = max(worst, float(np.max(np.abs(s - ref))) / (ref[0] * max(a.shape) * eps(dtype)))
    return worst


def vector_norm_error() -> float:
    """|norm - exact| / (exact n eps) for ord 0.5, 1, 2, 3 and inf over vectors of moderate,
    huge and tiny magnitudes (the scaled path), exact in mpmath."""
    import mpmath

    mpmath.mp.dps = 40
    rng = np.random.default_rng(29)
    worst = 0.0
    for dtype in DTYPES:
        info = np.finfo(dtype)
        for n in (1, 7, 1000, 20_000):
            for scale in (1.0, float(info.max) / 1e4 / n, float(info.tiny) * 1e4):
                z = rng.standard_normal(n)
                if np.dtype(dtype).kind == "c":
                    z = z + 1j * rng.standard_normal(n)
                x = (z * scale).astype(dtype)
                values = x.astype(np.complex128)
                mags = [
                    mpmath.sqrt(mpmath.mpf(v.real) ** 2 + mpmath.mpf(v.imag) ** 2) for v in values
                ]
                for o in (0.5, 1, 2, 3, np.inf):
                    if o == np.inf:
                        ref = max(mags)
                    else:
                        ref = mpmath.fsum(m**o for m in mags) ** (mpmath.mpf(1) / o)
                    if ref > info.max:
                        continue
                    got = L.vector_norm(pyst.asarray(x), ord=o)
                    err = abs(mpmath.mpf(got) - ref) / ref
                    worst = max(worst, float(err) / (n * eps(dtype)))
    return worst


FORWARD = {
    "solve_forward": solve_forward_error,
    "eig_hermitian_values": eig_hermitian_values_error,
    "svd_values": svd_values_error,
}


def orthogonality(q, n, dtype) -> float:
    """||qᴴ q - I|| / (n eps) for a matrix with orthonormal columns."""
    g = q.conj().T @ q
    return norm(g - np.eye(g.shape[0])) / (n * eps(dtype))


def rectangular_cases(tall=False):
    rng = np.random.default_rng(13)
    shapes = [(1, 1), (1, 9), (9, 1), (3, 5), (5, 3), (17, 9), (9, 17), (64, 40), (40, 64)]
    shapes += [(300, 7), (7, 300)]
    for dtype in DTYPES:
        for m, n in shapes:
            if tall and m < n:
                continue
            for cond in [*CONDITIONS, 1 / eps(dtype)]:
                k = min(m, n)
                real = np.dtype(dtype).kind == "f"
                if dtype in (np.float32, np.complex64) and 1e5 < cond < 1 / eps(dtype):
                    cond = 1e5

                def basis(rows, k=k, real=real):
                    z = rng.standard_normal((rows, k))
                    if not real:
                        z = z + 1j * rng.standard_normal((rows, k))
                    return np.linalg.qr(z)[0]

                s = np.geomspace(1.0, 1.0 / cond, k)
                yield dtype, ((basis(m) * s) @ basis(n).conj().T).astype(dtype)


def _partial_cases(hermitian):
    import scipy.sparse as ss

    rng = np.random.default_rng(21)
    g = 20
    t = ss.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(g, g))
    eye = ss.eye(g)
    lap = (ss.kron(eye, t) + ss.kron(t, eye)).tocsr()
    n = g * g
    if hermitian:
        yield "sparse", lap
        r = ss.random(300, 300, density=0.02, random_state=rng)
        yield "sparse", (r + r.T).tocsr()
        d = rng.standard_normal((80, 80))
        yield "dense", d + d.T
        c = lap + 1j * (ss.diags([0.4], [1], shape=(n, n)) - ss.diags([0.4], [-1], shape=(n, n)))
        yield "sparse", c.tocsr()
    else:
        yield (
            "sparse",
            (
                ss.diags(np.linspace(1.0, 10.0, 300))
                + ss.random(300, 300, density=0.01, random_state=rng) * 0.3
            ).tocsr(),
        )
        d = rng.standard_normal((80, 80))
        yield "dense", d
        c = ss.random(200, 200, density=0.03, random_state=rng) + 1j * ss.random(
            200, 200, density=0.03, random_state=rng
        )
        yield "sparse", c.tocsr()


def _as_pyst(kind, m):
    if kind == "dense":
        return pyst.asarray(m)
    m = m.tocsr()
    m.sum_duplicates()
    m.sort_indices()
    return pyst.sparse.from_components(
        pyst.asarray(m.data),
        pyst.asarray(m.indices),
        pyst.asarray(m.indptr.astype(np.int64)),
        m.shape,
        format="csr",
    )


def partial_measure(name):
    worst = 0.0
    gen = pyst.random.Generator(5)
    if name == "partial_svd_randomized":
        # A matrix of rank 5 plus noise at 1e-13: the randomized range finder captures the
        # leading 5 triplets to the noise level.
        r = np.random.default_rng(23)
        for complex_input in (False, True):
            u0 = r.standard_normal((300, 5)) + (
                1j * r.standard_normal((300, 5)) if complex_input else 0
            )
            v0 = r.standard_normal((5, 120)) + (
                1j * r.standard_normal((5, 120)) if complex_input else 0
            )
            dense = u0 @ np.diag([10.0, 8.0, 6.0, 4.0, 2.0]) @ v0
            dense = dense + 1e-13 * r.standard_normal(dense.shape)
            res = L.partial_svd(pyst.asarray(dense), 5, method="randomized", rng=gen)
            u, s, vh = res.u.to_numpy(), res.s.to_numpy(), res.vh.to_numpy()
            a_norm = norm(dense)
            for i in range(5):
                v = vh[i].conj()
                e1 = np.linalg.norm(dense @ v - s[i] * u[:, i])
                e2 = np.linalg.norm(dense.conj().T @ u[:, i] - s[i] * v)
                worst = max(worst, max(e1, e2) / (a_norm * 300 * eps(np.float64)))
        return worst
    if name == "partial_svd":
        import scipy.sparse as ss

        for m in (
            ss.random(300, 120, density=0.05, random_state=1),
            ss.random(120, 300, density=0.05, random_state=2)
            + 1j * ss.random(120, 300, density=0.05, random_state=3),
        ):
            dense = m.toarray()
            r = L.partial_svd(_as_pyst("sparse", m), 5, rng=gen)
            u, s, vh = r.u.to_numpy(), r.s.to_numpy(), r.vh.to_numpy()
            a_norm = norm(dense)
            n = max(m.shape)
            for i in range(5):
                v = vh[i].conj()
                e1 = np.linalg.norm(dense @ v - s[i] * u[:, i])
                e2 = np.linalg.norm(dense.conj().T @ u[:, i] - s[i] * v)
                worst = max(worst, max(e1, e2) / (a_norm * n * eps(np.float64)))
        return worst
    for hermitian in (True, False):
        whiches = (
            ["largest", "smallest", "largest_magnitude"]
            if hermitian
            else ["largest_magnitude", "largest_real", "smallest_real"]
        )
        for kind, m in _partial_cases(hermitian):
            dense = m.toarray() if kind == "sparse" else m
            a = _as_pyst(kind, m)
            n = dense.shape[0]
            a_norm = norm(dense)
            runs = [dict(which=w) for w in whiches] + [dict(sigma=0.3)]
            for opts in runs:
                r = L.partial_eig(
                    a, 4, structure="hermitian" if hermitian else "general", rng=gen, **opts
                )
                w, v = r.w.to_numpy(), r.v.to_numpy()
                for i in range(4):
                    res = np.linalg.norm(dense @ v[:, i] - w[i] * v[:, i])
                    worst = max(worst, res / (a_norm * n * eps(np.float64)))
                if hermitian:
                    gram = v.conj().T @ v - np.eye(4)
                    worst = max(worst, np.abs(gram).max() / (n * eps(np.float64)))
    return worst


@pytest.mark.parametrize("name", sorted(CONTRACT))
def test_meets_the_contract(name):
    assert measure(name) <= CONTRACT[name]["tolerance"]
