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
        else:
            raise KeyError(name)
    return worst


@pytest.mark.parametrize("name", sorted(CONTRACT))
def test_meets_the_contract(name):
    assert measure(name) <= CONTRACT[name]["tolerance"]
