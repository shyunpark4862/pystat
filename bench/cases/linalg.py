# SPDX-License-Identifier: MIT
"""Benchmarks of pystat.linalg.

The comparators are numpy.linalg and scipy.linalg, both built on Accelerate here (the fastest
LAPACK and BLAS on this machine), with Accelerate's threads matched to the condition. scipy runs
with check_finite=False, its fastest documented mode; inputs are never overwritten, since every
call must see the same matrix.
"""

import numpy as np
import scipy.linalg as sl
from benchkit import Case, own

import pystat as pyst

L = pyst.linalg
SIDES = [8, 64, 256, 1024]
SMALL_SIDES = [8, 64, 256, 512]
BATCHES = [10, 10**3, 10**5]
NUMPY = "numpy.linalg on Accelerate, the most widely used dense solver interface"
SCIPY = "scipy.linalg on Accelerate with check_finite=False, its fastest mode"
F = {"check_finite": False}


def _rng():
    return np.random.default_rng(17)


def _general(n):
    a = _rng().standard_normal((n, n)) + np.sqrt(n) * np.eye(n)
    b = _rng().standard_normal(n)
    return a, b, own(a), own(b)


def _spd(n):
    g = _rng()
    m = g.standard_normal((n, n))
    a = m @ m.T / n + np.eye(n)
    b = g.standard_normal(n)
    return a, b, own(a), own(b)


def _tall(n):
    g = _rng()
    a = g.standard_normal((2 * n, n))
    b = g.standard_normal(2 * n)
    return a, b, own(a), own(b)


def _scaled(n):
    a = _rng().standard_normal((n, n)) / np.sqrt(n)
    return a, None, own(a), None


def _batch(kind):
    def setup(k):
        g = _rng()
        m = g.standard_normal((k, 4, 4))
        a = m @ np.swapaxes(m, 1, 2) + 4 * np.eye(4) if kind == "spd" else m + 4 * np.eye(4)
        b = g.standard_normal((k, 4, 1))
        return a, b, own(a), own(b)

    return setup


def _case(name, sizes, setup, ours, numpy=None, scipy=None):
    impls = {"pystat": ours}
    reasons = {}
    if numpy is not None:
        impls["numpy"] = numpy
        reasons["numpy"] = NUMPY
    if scipy is not None:
        impls["scipy"] = scipy
        reasons["scipy"] = SCIPY
    return Case(name=name, sizes=sizes, setup=setup, impls=impls, reasons=reasons)


def _dense_cases():
    return [
        _case(
            "solve",
            SIDES,
            _general,
            lambda d: lambda: L.solve(d[2], d[3]),
            lambda d: lambda: np.linalg.solve(d[0], d[1]),
            lambda d: lambda: sl.solve(d[0], d[1], **F),
        ),
        _case(
            "solve positive_definite",
            SIDES,
            _spd,
            lambda d: lambda: L.solve(d[2], d[3], structure="positive_definite"),
            None,
            lambda d: lambda: sl.solve(d[0], d[1], assume_a="pos", **F),
        ),
        _case(
            "inv",
            SIDES,
            _general,
            lambda d: lambda: L.inv(d[2]),
            lambda d: lambda: np.linalg.inv(d[0]),
            lambda d: lambda: sl.inv(d[0], **F),
        ),
        _case(
            "det",
            SIDES,
            _general,
            lambda d: lambda: L.det(d[2]),
            lambda d: lambda: np.linalg.det(d[0]),
            lambda d: lambda: sl.det(d[0], **F),
        ),
        _case(
            "logdet",
            SIDES,
            _general,
            lambda d: lambda: L.logdet(d[2]),
            lambda d: lambda: np.linalg.slogdet(d[0]),
        ),
        _case(
            "lu",
            SIDES,
            _general,
            lambda d: lambda: L.lu(d[2]),
            None,
            lambda d: lambda: sl.lu(d[0], p_indices=True, **F),
        ),
        _case(
            "lu packed",
            SIDES,
            _general,
            lambda d: lambda: L.lu(d[2], packed=True),
            None,
            lambda d: lambda: sl.lu_factor(d[0], **F),
        ),
        Case(
            name="lu_solve",
            sizes=SIDES,
            setup=_lu_setup,
            impls={
                "pystat": lambda d: lambda: L.lu_solve(*d[1], d[3]),
                "scipy": lambda d: lambda: sl.lu_solve(d[0], d[2], **F),
            },
            reasons={"scipy": SCIPY},
        ),
        _case(
            "cholesky",
            SIDES,
            _spd,
            lambda d: lambda: L.cholesky(d[2]),
            lambda d: lambda: np.linalg.cholesky(d[0]),
            lambda d: lambda: sl.cholesky(d[0], lower=True, **F),
        ),
        Case(
            name="cholesky_solve",
            sizes=SIDES,
            setup=_cholesky_setup,
            impls={
                "pystat": lambda d: lambda: L.cholesky_solve(d[1], d[3]),
                "scipy": lambda d: lambda: sl.cho_solve((d[0], True), d[2], **F),
            },
            reasons={"scipy": SCIPY},
        ),
        _case(
            "qr",
            SIDES,
            _tall,
            lambda d: lambda: L.qr(d[2]),
            lambda d: lambda: np.linalg.qr(d[0]),
            lambda d: lambda: sl.qr(d[0], mode="economic", **F),
        ),
        _case(
            "svd",
            SIDES,
            _tall,
            lambda d: lambda: L.svd(d[2]),
            lambda d: lambda: np.linalg.svd(d[0], full_matrices=False),
            lambda d: lambda: sl.svd(d[0], full_matrices=False, **F),
        ),
        _case(
            "svd values",
            SIDES,
            _tall,
            lambda d: lambda: L.svd(d[2], vectors=False),
            lambda d: lambda: np.linalg.svd(d[0], compute_uv=False),
            lambda d: lambda: sl.svdvals(d[0], **F),
        ),
        _case(
            "eig hermitian",
            SIDES,
            _spd,
            lambda d: lambda: L.eig(d[2], structure="hermitian"),
            lambda d: lambda: np.linalg.eigh(d[0]),
            lambda d: lambda: sl.eigh(d[0], **F),
        ),
        _case(
            "eig hermitian values",
            SIDES,
            _spd,
            lambda d: lambda: L.eig(d[2], structure="hermitian", vectors=False),
            lambda d: lambda: np.linalg.eigvalsh(d[0]),
            lambda d: lambda: sl.eigvalsh(d[0], **F),
        ),
        _case(
            "eig general",
            SMALL_SIDES,
            _general,
            lambda d: lambda: L.eig(d[2]),
            lambda d: lambda: np.linalg.eig(d[0]),
            lambda d: lambda: sl.eig(d[0], **F),
        ),
        _case(
            "least_squares",
            SIDES,
            _tall,
            lambda d: lambda: L.least_squares(d[2], d[3]),
            lambda d: lambda: np.linalg.lstsq(d[0], d[1]),
            lambda d: lambda: sl.lstsq(d[0], d[1], lapack_driver="gelsy", **F),
        ),
        _case(
            "pinv",
            SIDES,
            _tall,
            lambda d: lambda: L.pinv(d[2]),
            lambda d: lambda: np.linalg.pinv(d[0]),
            lambda d: lambda: sl.pinv(d[0], **F),
        ),
        _case(
            "cond",
            SIDES,
            _general,
            lambda d: lambda: L.cond(d[2]),
            lambda d: lambda: np.linalg.cond(d[0]),
        ),
        _case(
            "matrix_norm fro",
            SIDES,
            _general,
            lambda d: lambda: L.matrix_norm(d[2]),
            lambda d: lambda: np.linalg.norm(d[0]),
            lambda d: lambda: sl.norm(d[0], check_finite=False),
        ),
        _case(
            "matrix_power 5",
            SIDES,
            _scaled,
            lambda d: lambda: L.matrix_power(d[2], 5),
            lambda d: lambda: np.linalg.matrix_power(d[0], 5),
        ),
        _case(
            "kron",
            [4, 16, 64],
            _general,
            lambda d: lambda: L.kron(d[2], d[2]),
            lambda d: lambda: np.kron(d[0], d[0]),
        ),
    ]


def _lu_setup(n):
    a, b, _, pb = _general(n)
    return sl.lu_factor(a, check_finite=False), L.lu(own(a), packed=True), b, pb


def _cholesky_setup(n):
    a, b, _, pb = _spd(n)
    c = np.linalg.cholesky(a)
    return c, own(c), b, pb


def _vector_norm_case():
    def setup(n):
        x = _rng().standard_normal(n)
        return x, own(x)

    return Case(
        name="vector_norm",
        sizes=[10, 10**3, 10**5, 10**7],
        setup=setup,
        impls={
            "pystat": lambda d: lambda: L.vector_norm(d[1]),
            "numpy": lambda d: lambda: np.linalg.norm(d[0]),
        },
        reasons={"numpy": NUMPY},
    )


def _matrix_function_cases():
    return [
        _case(
            "expm",
            SIDES,
            _scaled,
            lambda d: lambda: L.expm(d[2]),
            None,
            lambda d: lambda: sl.expm(d[0]),
        ),
        _case(
            "sqrtm",
            SMALL_SIDES,
            _spd,
            lambda d: lambda: L.sqrtm(d[2]),
            None,
            lambda d: lambda: sl.sqrtm(d[0]),
        ),
        _case(
            "logm",
            SMALL_SIDES,
            _spd,
            lambda d: lambda: L.logm(d[2]),
            None,
            lambda d: lambda: sl.logm(d[0]),
        ),
        _case(
            "schur",
            SMALL_SIDES,
            _general,
            lambda d: lambda: L.schur(d[2]),
            None,
            lambda d: lambda: sl.schur(d[0], **F),
        ),
        _case(
            "hessenberg",
            SIDES,
            _general,
            lambda d: lambda: L.hessenberg(d[2]),
            None,
            lambda d: lambda: sl.hessenberg(d[0], calc_q=True, **F),
        ),
    ]


def _batch_cases():
    return [
        _case(
            "solve batch 4x4",
            BATCHES,
            _batch("general"),
            lambda d: lambda: L.solve(d[2], d[3]),
            lambda d: lambda: np.linalg.solve(d[0], d[1]),
        ),
        _case(
            "inv batch 4x4",
            BATCHES,
            _batch("general"),
            lambda d: lambda: L.inv(d[2]),
            lambda d: lambda: np.linalg.inv(d[0]),
        ),
        _case(
            "det batch 4x4",
            BATCHES,
            _batch("general"),
            lambda d: lambda: L.det(d[2]),
            lambda d: lambda: np.linalg.det(d[0]),
        ),
        _case(
            "cholesky batch 4x4",
            BATCHES,
            _batch("spd"),
            lambda d: lambda: L.cholesky(d[2]),
            lambda d: lambda: np.linalg.cholesky(d[0]),
        ),
        _case(
            "eig hermitian batch 4x4",
            BATCHES,
            _batch("spd"),
            lambda d: lambda: L.eig(d[2], structure="hermitian"),
            lambda d: lambda: np.linalg.eigh(d[0]),
        ),
        _case(
            "svd batch 4x4",
            BATCHES,
            _batch("general"),
            lambda d: lambda: L.svd(d[2]),
            lambda d: lambda: np.linalg.svd(d[0]),
        ),
    ]


def _structured_cases():
    def tridiagonal(n):
        g = _rng()
        ab = g.uniform(-1.0, 1.0, (3, n))
        ab[1] += 4.0
        b = g.standard_normal(n)
        return ab, b, own(ab), own(b)

    def tridiagonal_pd(n):
        ab = np.empty((2, n))
        ab[0] = 4.0
        ab[1] = -1.0
        b = _rng().standard_normal(n)
        return ab, b, own(ab), own(b)

    def toeplitz(n):
        g = _rng()
        c = g.standard_normal(n)
        c[0] = 2.0 * n
        r = g.standard_normal(n)
        r[0] = c[0]
        b = g.standard_normal(n)
        return (c, r, b), (own(c), own(r), own(b))

    def eig_tridiagonal(n):
        g = _rng()
        d = g.standard_normal(n)
        e = g.standard_normal(n - 1)
        return (d, e), (own(d), own(e))

    def qr_update(n):
        g = _rng()
        a = g.standard_normal((n, n))
        q, r = np.linalg.qr(a)
        u = g.standard_normal(n)
        v = g.standard_normal(n)
        return (q, r, u, v), tuple(own(x) for x in (q, r, u, v))

    long_sizes = [10, 10**3, 10**5, 10**6]
    return [
        Case(
            name="solve_banded tridiagonal",
            sizes=long_sizes,
            setup=tridiagonal,
            impls={
                "pystat": lambda d: (
                    lambda: L.solve_banded(d[2], d[3], lower_bandwidth=1, upper_bandwidth=1)
                ),
                "scipy": lambda d: lambda: sl.solve_banded((1, 1), d[0], d[1], **F),
            },
            reasons={"scipy": SCIPY},
        ),
        Case(
            name="solve_banded tridiagonal positive_definite",
            sizes=long_sizes,
            setup=tridiagonal_pd,
            impls={
                "pystat": lambda d: (
                    lambda: L.solve_banded(
                        d[2], d[3], lower_bandwidth=1, structure="positive_definite"
                    )
                ),
                "scipy": lambda d: lambda: sl.solveh_banded(d[0][::-1], d[1], **F),
            },
            reasons={"scipy": SCIPY + " (solveh_banded)"},
        ),
        Case(
            name="solve_toeplitz",
            sizes=[8, 64, 256, 1024, 4096],
            setup=toeplitz,
            impls={
                "pystat": lambda d: lambda: L.solve_toeplitz(*d[1]),
                "scipy": lambda d: lambda: sl.solve_toeplitz((d[0][0], d[0][1]), d[0][2], **F),
            },
            reasons={"scipy": SCIPY},
        ),
        Case(
            name="eig_tridiagonal values",
            sizes=[10, 100, 1000, 4000],
            setup=eig_tridiagonal,
            impls={
                "pystat": lambda d: lambda: L.eig_tridiagonal(*d[1], vectors=False),
                "scipy": lambda d: lambda: sl.eigh_tridiagonal(*d[0], eigvals_only=True, **F),
            },
            reasons={"scipy": SCIPY},
        ),
        Case(
            name="eig_tridiagonal",
            sizes=[10, 100, 1000],
            setup=eig_tridiagonal,
            impls={
                "pystat": lambda d: lambda: L.eig_tridiagonal(*d[1]),
                "scipy": lambda d: lambda: sl.eigh_tridiagonal(*d[0], **F),
            },
            reasons={"scipy": SCIPY},
        ),
        Case(
            name="qr_update",
            sizes=[16, 64, 256, 1024],
            setup=qr_update,
            impls={
                "pystat": lambda d: lambda: L.qr_update(*d[1]),
                "scipy": lambda d: lambda: sl.qr_update(*d[0], **F),
            },
            reasons={"scipy": SCIPY},
        ),
    ]


def cases() -> list[Case]:
    return (
        _dense_cases()
        + [_vector_norm_case()]
        + _matrix_function_cases()
        + _batch_cases()
        + _structured_cases()
    )
