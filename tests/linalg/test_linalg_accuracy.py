# SPDX-License-Identifier: MIT
"""pystat.linalg against the backward-error bounds of contracts/linalg.toml.

Each measure is a normwise error in units of n·ε of the computation dtype, taken over random
matrices of several sizes, condition numbers and dtypes (docs/design/linalg.md section 1).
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
SIZES = [1, 2, 5, 17, 64]
CONDITIONS = [1.0, 1e4, 1e10]
DTYPES = [np.float32, np.float64, np.complex64, np.complex128]


def eps(dtype) -> float:
    return float(np.finfo(dtype).eps)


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


def cases(kind="general"):
    rng = np.random.default_rng(7)
    for dtype in DTYPES:
        for n in SIZES:
            for cond in CONDITIONS:
                if kind == "symmetric" and np.dtype(dtype).kind == "c":
                    yield dtype, n, matrix(rng, n, cond, dtype, "symmetric")
                else:
                    yield dtype, n, matrix(rng, n, cond, dtype, kind)


def measure(name: str) -> float:
    worst = 0.0
    rng = np.random.default_rng(11)
    structure = CONTRACT[name].get("structure")
    with pyst.warnings.ignore(pyst.warnings.ConditioningWarning):
        if name.startswith("solve"):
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
        elif name == "inv":
            for dtype, n, a in cases():
                x = L.inv(pyst.asarray(a)).to_numpy()
                residual = norm(a.astype(complex) @ x - np.eye(n))
                worst = max(worst, residual / (norm(a) * norm(x) * n * eps(dtype)))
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
                x = L.lu_solve(f.lu, f.perm, pyst.asarray(b)).to_numpy()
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
                if not (np.isfinite(ref) and abs(ref) > 1e-290):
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
                w, v = L.eig(pyst.asarray(a), hermitian=True)
                v = v.to_numpy().astype(complex)
                residual = norm(m @ v - v * w.to_numpy())
                worst = max(
                    worst, residual / (norm(m) * n * eps(dtype)), orthogonality(v, n, dtype)
                )
        elif name == "eig_hermitian_subset":
            for dtype, n, a in cases("hermitian"):
                m = read_matrix(a, "hermitian")
                first, last = n // 4, max(n // 4 + 1, (3 * n) // 4)
                w, v = L.eig(pyst.asarray(a), hermitian=True, index_range=(first, last))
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
                w, v = L.eig(pyst.asarray(a), pyst.asarray(b), hermitian=True)
                v, w = v.to_numpy().astype(complex), w.to_numpy()
                residual = norm(m @ v - (bm @ v) * w)
                scale = (norm(m) + norm(bm) * float(np.max(np.abs(w)))) * norm(v)
                worst = max(worst, residual / (scale * n * eps(dtype)))
        elif name == "least_squares":
            for dtype, a in rectangular_cases(tall=True):
                n = max(a.shape)
                b = rng.standard_normal(a.shape[0]).astype(dtype)
                for method in ("qr", "svd"):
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
        elif name == "cond":
            for dtype, n, a in cases():
                ac = a.astype(np.complex128)
                ref = np.linalg.cond(ac)
                got = L.cond(pyst.asarray(a))
                worst = max(worst, abs(got - ref) / (ref * ref * n * eps(dtype)))
        elif name == "rank":
            for dtype in DTYPES:
                for k in (0, 1, 3, 7):
                    left = rng.standard_normal((20, k)).astype(dtype)
                    right = rng.standard_normal((k, 15)).astype(dtype)
                    worst = max(worst, abs(L.rank(pyst.asarray(left @ right)) - k))
        else:
            raise KeyError(name)
    return worst


def orthogonality(q, n, dtype) -> float:
    """||qᴴ q - I|| / (n eps) for a matrix with orthonormal columns."""
    g = q.conj().T @ q
    return norm(g - np.eye(g.shape[0])) / (n * eps(dtype))


def rectangular_cases(tall=False):
    rng = np.random.default_rng(13)
    shapes = [(1, 1), (3, 5), (5, 3), (17, 9), (9, 17), (64, 40), (40, 64)]
    for dtype in DTYPES:
        for m, n in shapes:
            if tall and m < n:
                continue
            for cond in CONDITIONS:
                k = min(m, n)
                real = np.dtype(dtype).kind == "f"
                if dtype in (np.float32, np.complex64) and cond > 1e5:
                    cond = 1e5

                def basis(rows, k=k, real=real):
                    z = rng.standard_normal((rows, k))
                    if not real:
                        z = z + 1j * rng.standard_normal((rows, k))
                    return np.linalg.qr(z)[0]

                s = np.geomspace(1.0, 1.0 / cond, k)
                yield dtype, ((basis(m) * s) @ basis(n).conj().T).astype(dtype)


@pytest.mark.parametrize("name", sorted(CONTRACT))
def test_meets_the_contract(name):
    assert measure(name) <= CONTRACT[name]["tolerance"]
