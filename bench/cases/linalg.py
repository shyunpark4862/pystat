# SPDX-License-Identifier: MIT
"""Benchmarks of pystat.linalg.

The comparators are numpy.linalg and scipy.linalg, both built on Accelerate here (the fastest
LAPACK and BLAS on this machine), with Accelerate's threads matched to the condition. scipy runs
with check_finite=False, its fastest documented mode, and with assume_a="general" where it would
otherwise scan the matrix for structure; inputs are never overwritten, since every call must see
the same matrix. Matrix sides sweep up to where one call takes about a second: 4096 for the
cheapest factorizations, 2048 for most, 1024 for the Schur-based functions (eig of a general
matrix, schur, sqrtm, logm and pinv take 2 to 6 s at 2048), less for qz and the matrix equations.
"""

import numpy as np
import scipy.linalg as sl
import scipy.sparse.linalg as spl
from benchkit import Case, own, rng
from sklearn.utils.extmath import randomized_svd

import pystat as pyst

L = pyst.linalg
SIDES = [8, 64, 256, 1024, 2048]
LARGE_SIDES = [*SIDES, 4096]
HEAVY_SIDES = [8, 64, 256, 1024]
SWEEP = [10, 10**3, 10**4, 10**5, 10**6, 10**7]
NUMPY = "numpy.linalg on Accelerate, the most widely used dense solver interface"
SCIPY = "scipy.linalg on Accelerate with check_finite=False, its fastest mode"
F = {"check_finite": False}
G = {"check_finite": False, "assume_a": "general"}
DTYPES = {"float32": np.float32, "complex128": np.complex128}


def _rng():
    return rng(17)


def _normal(g, shape, dtype):
    x = g.standard_normal(shape)
    if np.issubdtype(dtype, np.complexfloating):
        x = (x + 1j * g.standard_normal(shape)) / np.sqrt(2.0)
    return x.astype(dtype)


def _general(n, dtype=np.float64):
    g = _rng()
    a = (_normal(g, (n, n), dtype) + np.sqrt(n) * np.eye(n)).astype(dtype)
    b = _normal(g, n, dtype)
    return a, b, own(a), own(b)


def _spd(n, dtype=np.float64):
    # Hermitian positive definite for complex dtypes.
    g = _rng()
    m = _normal(g, (n, n), dtype)
    a = (m @ m.conj().T / n + np.eye(n)).astype(dtype)
    b = _normal(g, n, dtype)
    return a, b, own(a), own(b)


def _tall(n, dtype=np.float64):
    g = _rng()
    a = _normal(g, (2 * n, n), dtype)
    b = _normal(g, 2 * n, dtype)
    return a, b, own(a), own(b)


def _scaled(n, dtype=np.float64):
    a = (_normal(_rng(), (n, n), dtype) / np.sqrt(n)).astype(dtype)
    return a, None, own(a), None


def _spectrum_right(n):
    # Eigenvalues in a disc of radius sqrt(n) around 3 sqrt(n): complex conjugate pairs, so the
    # real Schur form has 2 x 2 blocks, and none on the closed negative real axis, so the
    # principal square root and logarithm exist and are real.
    a = _general(n)[0] + 2.0 * np.sqrt(n) * np.eye(n)
    return a, None, own(a), None


def _symmetric(n):
    g = _rng()
    m = g.standard_normal((n, n))
    a = m + m.T
    b = g.standard_normal(n)
    return a, b, own(a), own(b)


def _triangle(lower):
    def setup(n):
        a, b, _, _ = _general(n)
        a = np.tril(a) if lower else np.triu(a)
        return a, b, own(a), own(b)

    return setup


def _many(setup, k):
    def wrapped(n):
        a, _, pa, _ = setup(n)
        b = _rng().standard_normal((n, k))
        return a, b, pa, own(b)

    return wrapped


def _f_order(setup):
    # The transposed view of the same data: F-ordered on both sides, same values as a.T.
    def wrapped(n):
        a, b, pa, pb = setup(n)
        return a.T, b, pa.T, pb

    return wrapped


def _semidefinite(n):
    g = _rng()
    h = g.standard_normal((n, max(1, n // 2)))
    a = h @ h.T
    return a, None, own(a), None


def _decaying(n):
    # Singular values decaying like 0.7^j, the regime where randomized range finding is accurate.
    a = _rng().standard_normal((2 * n, n)) * 0.7 ** np.arange(n)
    return a, None, own(a), None


def _normwise(ours, theirs, rtol):
    """None when every array of `ours` is within `rtol` of `theirs` in the max norm, relative to
    the largest magnitude of `theirs`; integer arrays must be equal."""
    if isinstance(ours, tuple):
        for i, (a, b) in enumerate(zip(ours, theirs, strict=True)):
            problem = _normwise(a, b, rtol)
            if problem is not None:
                return f"element {i}: {problem}"
        return None
    a, b = np.asarray(ours), np.asarray(theirs)
    if a.shape != b.shape:
        return f"shape {a.shape} against {b.shape}"
    if a.dtype.kind in "iub" and b.dtype.kind in "iub":
        return None if np.array_equal(a, b) else "integer values differ"
    scale = float(np.max(np.abs(b))) if b.size else 0.0
    error = float(np.max(np.abs(a - b))) if a.size else 0.0
    if error > rtol * max(scale, np.finfo(float).tiny):
        return f"normwise relative error {error / max(scale, 1e-300):.3g} above {rtol:g}"
    return None


def _swaps_applied(swaps):
    """LAPACK's row interchanges (row i swapped with row swaps[i], in order) as a permutation."""
    order = np.arange(len(swaps))
    for i, j in enumerate(swaps):
        order[[i, j]] = order[[j, i]]
    return order


def _invariant(ours, theirs=None, rtol=1e-8):
    """Compare quantities that do not depend on the free choices of a decomposition (signs and
    phases of vectors, order, representation): `ours` maps pystat's output, `theirs` (default
    the same) a comparator's."""
    theirs = theirs or ours

    def compare(a, b):
        return _normwise(ours(a), theirs(b), rtol)

    return compare


def _arrays(output):
    return tuple(np.asarray(x) for x in output)


def _reconstruct_svd(output):
    u, s, vh = _arrays(output)
    k = s.shape[-1]
    return s, (u[..., :, :k] * s[..., None, :]) @ vh[..., :k, :]


def _reconstruct_eigh(output):
    w, v = _arrays(output)[:2]
    return w, (v * w[..., None, :]) @ np.swapaxes(v.conj(), -1, -2)


def _phase_fixed(v):
    # Each column divided by the phase of its largest entry: unique for simple eigenvalues.
    index = np.argmax(np.abs(v), axis=-2)
    pivot = np.take_along_axis(v, index[..., None, :], axis=-2)
    return v * (np.abs(pivot) / pivot)


def _eig_general(output):
    w, v = _arrays(output)
    return w, _phase_fixed(v)


def _qr_pair(output):
    # Q D and D R for a diagonal D of unit-modulus entries give the same product and |R|.
    q, r = _arrays(output)[:2]
    return q @ r, np.abs(r)


def _partial_svd(output):
    u, s, vh = _arrays(output)[:3]
    return np.sort(s), (u * s) @ vh


def _partial_eig(output):
    w, v = _arrays(output)[:2]
    order = np.argsort(w)
    return w[order], (v * w) @ v.conj().T


def _lower(output):
    return np.tril(np.asarray(output))


def _projector(output):
    n = np.asarray(output)
    return n @ n.conj().T


RECONSTRUCT = (
    "singular and eigenvectors are unique only up to sign or phase, so the values and the "
    "reconstruction are compared"
)
FLOAT32 = "float32 results agree to the conditioning of the input times float32's eps, normwise"


def _case(name, sizes, setup, ours, numpy=None, scipy=None, scipy_reason=SCIPY):
    impls = {"pystat": ours}
    reasons = {}
    if numpy is not None:
        impls["numpy"] = numpy
        reasons["numpy"] = NUMPY
    if scipy is not None:
        impls["scipy"] = scipy
        reasons["scipy"] = scipy_reason
    return Case(name=name, sizes=sizes, setup=setup, impls=impls, reasons=reasons)


def _dense_cases():
    return [
        _case(
            "solve",
            LARGE_SIDES,
            _general,
            lambda d: lambda: L.solve(d[2], d[3]),
            lambda d: lambda: np.linalg.solve(d[0], d[1]),
            lambda d: lambda: sl.solve(d[0], d[1], **G),
        ),
        _case(
            "solve positive_definite",
            LARGE_SIDES,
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
            lambda d: lambda: sl.inv(d[0], **G),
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
            LARGE_SIDES,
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
            HEAVY_SIDES,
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
            HEAVY_SIDES,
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
            LARGE_SIDES,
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


def _dtype_cases():
    # Each dtype runs its own LAPACK routine (s, c, z prefixes) and its own pystat kernels.
    cases = []
    for tag, dtype in DTYPES.items():

        def setup(base, dtype=dtype):
            return lambda n: base(n, dtype)

        cases += [
            _case(
                f"solve {tag}",
                LARGE_SIDES,
                setup(_general),
                lambda d: lambda: L.solve(d[2], d[3]),
                lambda d: lambda: np.linalg.solve(d[0], d[1]),
                lambda d: lambda: sl.solve(d[0], d[1], **G),
            ),
            _case(
                f"cholesky {tag}",
                LARGE_SIDES,
                setup(_spd),
                lambda d: lambda: L.cholesky(d[2]),
                lambda d: lambda: np.linalg.cholesky(d[0]),
                lambda d: lambda: sl.cholesky(d[0], lower=True, **F),
            ),
            _case(
                f"eig hermitian {tag}",
                SIDES,
                setup(_spd),
                lambda d: lambda: L.eig(d[2], structure="hermitian"),
                lambda d: lambda: np.linalg.eigh(d[0]),
                lambda d: lambda: sl.eigh(d[0], **F),
            ),
            _case(
                f"svd {tag}",
                SIDES,
                setup(_tall),
                lambda d: lambda: L.svd(d[2]),
                lambda d: lambda: np.linalg.svd(d[0], full_matrices=False),
                lambda d: lambda: sl.svd(d[0], full_matrices=False, **F),
            ),
            _case(
                f"qr {tag}",
                SIDES,
                setup(_tall),
                lambda d: lambda: L.qr(d[2]),
                lambda d: lambda: np.linalg.qr(d[0]),
                lambda d: lambda: sl.qr(d[0], mode="economic", **F),
            ),
            _case(
                f"expm {tag}",
                HEAVY_SIDES if tag == "float32" else SIDES,
                setup(_scaled),
                lambda d: lambda: L.expm(d[2]),
                None,
                lambda d: lambda: sl.expm(d[0]),
                SCIPY + "; its float32 expm does not return at 1800 and 2048 (over an hour), so "
                "that sweep stops at 1024"
                if tag == "float32"
                else SCIPY,
            ),
        ]
    return cases


def _option_cases():
    def cond_estimate(d):
        # scipy has no condition estimate in one call: LU, the 1-norm and LAPACK's gecon, the
        # same three steps pystat takes.
        def run():
            lu, _ = sl.lu_factor(d[0], **F)
            rcond, _ = sl.lapack.dgecon(lu, np.linalg.norm(d[0], 1), norm="1")
            return 1.0 / rcond

        return run

    cases = [
        _case(
            "solve symmetric",
            LARGE_SIDES,
            _symmetric,
            lambda d: lambda: L.solve(d[2], d[3], structure="symmetric"),
            None,
            lambda d: lambda: sl.solve(d[0], d[1], assume_a="sym", lower=True, **F),
        ),
        _case(
            "solve lower",
            LARGE_SIDES,
            _triangle(True),
            lambda d: lambda: L.solve(d[2], d[3], structure="lower"),
            None,
            lambda d: lambda: sl.solve_triangular(d[0], d[1], lower=True, **F),
        ),
        _case(
            "solve upper",
            LARGE_SIDES,
            _triangle(False),
            lambda d: lambda: L.solve(d[2], d[3], structure="upper"),
            None,
            lambda d: lambda: sl.solve_triangular(d[0], d[1], lower=False, **F),
        ),
        _case(
            "solve transpose",
            LARGE_SIDES,
            _general,
            lambda d: lambda: L.solve(d[2], d[3], transpose=True),
            lambda d: lambda: np.linalg.solve(d[0].T, d[1]),
            lambda d: lambda: sl.solve(d[0], d[1], transposed=True, **G),
        ),
        _case(
            "solve 16 right-hand sides",
            LARGE_SIDES,
            _many(_general, 16),
            lambda d: lambda: L.solve(d[2], d[3]),
            lambda d: lambda: np.linalg.solve(d[0], d[1]),
            lambda d: lambda: sl.solve(d[0], d[1], **G),
        ),
        _case(
            "qr complete",
            SIDES,
            _tall,
            lambda d: lambda: L.qr(d[2], mode="complete"),
            lambda d: lambda: np.linalg.qr(d[0], mode="complete"),
            lambda d: lambda: sl.qr(d[0], mode="full", **F),
        ),
        _case(
            "qr r",
            SIDES,
            _tall,
            lambda d: lambda: L.qr(d[2], mode="r"),
            lambda d: lambda: np.linalg.qr(d[0], mode="r"),
            lambda d: lambda: sl.qr(d[0], mode="r", **F),
        ),
        _case(
            "qr pivoting",
            SIDES,
            _tall,
            lambda d: lambda: L.qr(d[2], pivoting=True),
            None,
            lambda d: lambda: sl.qr(d[0], mode="economic", pivoting=True, **F),
        ),
        _case(
            "svd full",
            SIDES,
            _tall,
            lambda d: lambda: L.svd(d[2], full=True),
            lambda d: lambda: np.linalg.svd(d[0], full_matrices=True),
            lambda d: lambda: sl.svd(d[0], full_matrices=True, **F),
        ),
        Case(
            name="eig hermitian generalized",
            sizes=SIDES,
            setup=_pencil,
            impls={
                "pystat": lambda d: lambda: L.eig(d[2], b=d[3], structure="hermitian"),
                "scipy": lambda d: lambda: sl.eigh(d[0], d[1], **F),
            },
            reasons={"scipy": SCIPY},
        ),
        _case(
            "eig hermitian index_range",
            SIDES,
            _spd,
            lambda d: lambda: L.eig(d[2], structure="hermitian", index_range=(0, _tenth(d))),
            None,
            lambda d: lambda: sl.eigh(d[0], subset_by_index=(0, _tenth(d) - 1), **F),
        ),
        _case(
            "eig general values",
            HEAVY_SIDES,
            _general,
            lambda d: lambda: L.eig(d[2], vectors=False),
            lambda d: lambda: np.linalg.eigvals(d[0]),
            lambda d: lambda: sl.eigvals(d[0], **F),
        ),
        _case(
            "least_squares svd",
            SIDES,
            _tall,
            lambda d: lambda: L.least_squares(d[2], d[3], method="svd"),
            lambda d: lambda: np.linalg.lstsq(d[0], d[1]),
            lambda d: lambda: sl.lstsq(d[0], d[1], lapack_driver="gelsd", **F),
        ),
        _case(
            "cholesky pivoting",
            SIDES,
            _semidefinite,
            lambda d: lambda: L.cholesky(d[2], pivoting=True),
            None,
            lambda d: lambda: sl.lapack.dpstrf(d[0], lower=1),
            "LAPACK's pstrf through scipy.linalg.lapack, the routine pystat calls; scipy.linalg "
            "has no pivoted Cholesky",
        ),
        _case(
            "cond 1 estimate",
            SIDES,
            _general,
            lambda d: lambda: L.cond(d[2], ord=1, estimate=True),
            None,
            cond_estimate,
            "scipy's lu_factor, norm and lapack.dgecon composed, its closest equivalent",
        ),
    ]
    for label, order in (("1", 1), ("inf", np.inf), ("2", 2), ("nuc", "nuc")):
        cases.append(
            _case(
                f"matrix_norm {label}",
                SIDES,
                _general,
                lambda d, o=order: lambda: L.matrix_norm(d[2], ord=o),
                lambda d, o=order: lambda: np.linalg.norm(d[0], o),
                lambda d, o=order: lambda: sl.norm(d[0], o, check_finite=False),
            )
        )
    return cases


def _tenth(d):
    return max(1, d[0].shape[0] // 10)


def _pencil(n):
    a, _, pa, _ = _spd(n)
    g = rng(19)
    m = g.standard_normal((n, n))
    b = m @ m.T / n + np.eye(n)
    return a, b, pa, own(b)


def _layout_cases():
    return [
        _case(
            "solve F-order",
            LARGE_SIDES,
            _f_order(_general),
            lambda d: lambda: L.solve(d[2], d[3]),
            lambda d: lambda: np.linalg.solve(d[0], d[1]),
            lambda d: lambda: sl.solve(d[0], d[1], **G),
        ),
        _case(
            "solve positive_definite F-order",
            LARGE_SIDES,
            _f_order(_spd),
            lambda d: lambda: L.solve(d[2], d[3], structure="positive_definite"),
            None,
            lambda d: lambda: sl.solve(d[0], d[1], assume_a="pos", **F),
        ),
        _case(
            "inv F-order",
            SIDES,
            _f_order(_general),
            lambda d: lambda: L.inv(d[2]),
            lambda d: lambda: np.linalg.inv(d[0]),
            lambda d: lambda: sl.inv(d[0], **G),
        ),
        _case(
            "det F-order",
            SIDES,
            _f_order(_general),
            lambda d: lambda: L.det(d[2]),
            lambda d: lambda: np.linalg.det(d[0]),
            lambda d: lambda: sl.det(d[0], **F),
        ),
        _case(
            "lu F-order",
            SIDES,
            _f_order(_general),
            lambda d: lambda: L.lu(d[2]),
            None,
            lambda d: lambda: sl.lu(d[0], p_indices=True, **F),
        ),
        _case(
            "cholesky F-order",
            LARGE_SIDES,
            _f_order(_spd),
            lambda d: lambda: L.cholesky(d[2]),
            lambda d: lambda: np.linalg.cholesky(d[0]),
            lambda d: lambda: sl.cholesky(d[0], lower=True, **F),
        ),
        _case(
            "qr F-order",
            SIDES,
            _f_order(_tall),
            lambda d: lambda: L.qr(d[2]),
            lambda d: lambda: np.linalg.qr(d[0]),
            lambda d: lambda: sl.qr(d[0], mode="economic", **F),
        ),
        _case(
            "svd F-order",
            SIDES,
            _f_order(_tall),
            lambda d: lambda: L.svd(d[2]),
            lambda d: lambda: np.linalg.svd(d[0], full_matrices=False),
            lambda d: lambda: sl.svd(d[0], full_matrices=False, **F),
        ),
    ]


def _vector_norm_cases():
    def setup(n):
        x = _rng().standard_normal(n)
        return x, own(x)

    def rows(n):
        # Row norms of a matrix with 10 columns, as in normalizing the rows of a design matrix.
        x = _rng().standard_normal((max(1, n // 10), 10))
        return x, own(x)

    cases = [
        Case(
            name="vector_norm",
            sizes=SWEEP,
            setup=setup,
            impls={
                "pystat": lambda d: lambda: L.vector_norm(d[1]),
                "numpy": lambda d: lambda: np.linalg.norm(d[0]),
            },
            reasons={"numpy": NUMPY},
        ),
        Case(
            name="vector_norm axis 1",
            sizes=SWEEP,
            setup=rows,
            impls={
                "pystat": lambda d: lambda: L.vector_norm(d[1], axis=1),
                "numpy": lambda d: lambda: np.linalg.norm(d[0], axis=1),
            },
            reasons={"numpy": NUMPY},
        ),
    ]
    for label, order in (("1", 1), ("inf", np.inf)):
        cases.append(
            Case(
                name=f"vector_norm {label}",
                sizes=SWEEP,
                setup=setup,
                impls={
                    "pystat": lambda d, o=order: lambda: L.vector_norm(d[1], ord=o),
                    "numpy": lambda d, o=order: lambda: np.linalg.norm(d[0], o),
                },
                reasons={"numpy": NUMPY},
            )
        )
    return cases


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
            HEAVY_SIDES,
            _spectrum_right,
            lambda d: lambda: L.sqrtm(d[2]),
            None,
            lambda d: lambda: sl.sqrtm(d[0]),
        ),
        _case(
            "logm",
            HEAVY_SIDES,
            _spectrum_right,
            lambda d: lambda: L.logm(d[2]),
            None,
            lambda d: lambda: sl.logm(d[0]),
            "scipy.linalg.logm, the standard implementation; it also computes expm of the result "
            "for an error estimate (about a fifth of its time), which it has no option to skip",
        ),
        _case(
            "schur",
            HEAVY_SIDES,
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
    # Batch counts keep one call at or below about 4 * 10^6 elements.
    counts = {4: [10, 10**3, 10**5], 16: [10, 10**3, 10**4], 64: [10, 100, 1000]}
    cases = []
    for side, sizes in counts.items():
        tag = f"{side}x{side}"
        cases += [
            _case(
                f"solve batch {tag}",
                sizes,
                _batch("general", side),
                lambda d: lambda: L.solve(d[2], d[3]),
                lambda d: lambda: np.linalg.solve(d[0], d[1]),
            ),
            _case(
                f"inv batch {tag}",
                sizes,
                _batch("general", side),
                lambda d: lambda: L.inv(d[2]),
                lambda d: lambda: np.linalg.inv(d[0]),
            ),
            _case(
                f"det batch {tag}",
                sizes,
                _batch("general", side),
                lambda d: lambda: L.det(d[2]),
                lambda d: lambda: np.linalg.det(d[0]),
            ),
            _case(
                f"cholesky batch {tag}",
                sizes,
                _batch("spd", side),
                lambda d: lambda: L.cholesky(d[2]),
                lambda d: lambda: np.linalg.cholesky(d[0]),
            ),
            _case(
                f"eig hermitian batch {tag}",
                sizes,
                _batch("spd", side),
                lambda d: lambda: L.eig(d[2], structure="hermitian"),
                lambda d: lambda: np.linalg.eigh(d[0]),
            ),
            _case(
                f"svd batch {tag}",
                sizes,
                _batch("general", side),
                lambda d: lambda: L.svd(d[2]),
                lambda d: lambda: np.linalg.svd(d[0]),
            ),
        ]
    return cases


def _batch(kind, side):
    def setup(k):
        g = _rng()
        m = g.standard_normal((k, side, side))
        eye = side * np.eye(side)
        a = m @ np.swapaxes(m, 1, 2) + eye if kind == "spd" else m + eye
        b = g.standard_normal((k, side, 1))
        return a, b, own(a), own(b)

    return setup


def _partial_cases():
    sides = [16, 64, 256, 1024, 2048]
    return [
        Case(
            name="partial_eig hermitian dense",
            sizes=sides,
            setup=_spd,
            impls={
                "pystat": lambda d: lambda: L.partial_eig(d[2], 6, structure="hermitian"),
                "scipy": lambda d: lambda: spl.eigsh(d[0], k=6),
                "scipy eigh": lambda d: (
                    lambda: sl.eigh(
                        d[0], subset_by_index=(d[0].shape[0] - 6, d[0].shape[0] - 1), **F
                    )
                ),
            },
            reasons={
                "scipy": "ARPACK's Lanczos through scipy's eigsh on the dense matrix, at full "
                "precision as pystat (tol=0)",
                "scipy eigh": "LAPACK's syevr through scipy.linalg.eigh for the 6 largest, the "
                "dense alternative",
            },
        ),
        Case(
            name="partial_svd dense",
            sizes=sides,
            setup=_tall,
            impls={
                "pystat": lambda d: lambda: L.partial_svd(d[2], 6),
                "scipy": lambda d: lambda: spl.svds(d[0], k=6),
            },
            reasons={"scipy": "ARPACK through scipy's svds on the dense matrix (tol=0)"},
        ),
        Case(
            name="partial_svd randomized",
            sizes=sides,
            setup=_decaying,
            impls={
                "pystat": lambda d: (
                    lambda: L.partial_svd(
                        d[2], 6, method="randomized", rng=pyst.random.Generator(1)
                    )
                ),
                "sklearn": lambda d: (
                    lambda: randomized_svd(
                        d[0],
                        6,
                        n_oversamples=10,
                        n_iter=2,
                        power_iteration_normalizer="QR",
                        random_state=1,
                    )
                ),
            },
            reasons={
                "sklearn": "scikit-learn's randomized_svd, the standard implementation, with "
                "pystat's defaults: 10 oversamples, 2 power iterations with QR after each pass"
            },
        ),
    ]


def _structured_cases():
    def tridiagonal(n):
        # Every band uniform on (-1, 1): partial pivoting swaps rows at about 57 % of the steps, in
        # an unpredictable order (the contract is a backward error bound, so the condition number,
        # about 10^8 at 10^6 rows, does not matter).
        g = _rng()
        ab = g.uniform(-1.0, 1.0, (3, n))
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

    long_sizes = [10, 10**3, 10**4, 10**5, 10**6]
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
            sizes=[16, 64, 256, 1024, 2048],
            setup=qr_update,
            impls={
                "pystat": lambda d: lambda: L.qr_update(*d[1]),
                "scipy": lambda d: lambda: sl.qr_update(*d[0], **F),
            },
            reasons={"scipy": SCIPY},
        ),
    ]


def _builder_cases():
    def vectors(n):
        g = _rng()
        c = g.standard_normal(n)
        r = g.standard_normal(n)
        return (c, r), (own(c), own(r))

    def blocks(k):
        g = _rng()
        parts = [g.standard_normal((8, 8)) for _ in range(k)]
        return parts, [own(p) for p in parts]

    def triples(n):
        # n elements per operand as n // 3 three-vectors.
        g = _rng()
        a = g.standard_normal((max(1, n // 3), 3))
        b = g.standard_normal((max(1, n // 3), 3))
        return (a, b), (own(a), own(b))

    def square(n):
        a = _rng().standard_normal((n, n))
        return a, own(a)

    return [
        Case(
            name="toeplitz",
            sizes=[8, 64, 256, 1024, 4096],
            setup=vectors,
            impls={
                "pystat": lambda d: lambda: L.toeplitz(d[1][0], r=d[1][1]),
                "scipy": lambda d: lambda: sl.toeplitz(d[0][0], d[0][1]),
            },
            reasons={"scipy": "scipy.linalg.toeplitz, the standard constructor"},
        ),
        Case(
            name="block_diag",
            sizes=[2, 16, 128, 512],
            setup=blocks,
            impls={
                "pystat": lambda d: lambda: L.block_diag(d[1]),
                "scipy": lambda d: lambda: sl.block_diag(*d[0]),
            },
            reasons={"scipy": "scipy.linalg.block_diag, the standard constructor (8 x 8 blocks)"},
        ),
        Case(
            name="cross",
            sizes=SWEEP,
            setup=triples,
            impls={
                "pystat": lambda d: lambda: L.cross(*d[1]),
                "numpy": lambda d: lambda: np.cross(*d[0]),
            },
            reasons={"numpy": "numpy.cross, the standard vector product"},
        ),
        Case(
            name="trace",
            sizes=[8, 64, 1024, 4096],
            setup=square,
            impls={
                "pystat": lambda d: lambda: L.trace(d[1]),
                "numpy": lambda d: lambda: np.trace(d[0]),
            },
            reasons={"numpy": "numpy.trace, the standard diagonal sum"},
        ),
    ]


def _factor_update_cases():
    def cholesky_update(n):
        a, _, _, _ = _spd(n)
        c = np.linalg.cholesky(a)
        v = rng(5).standard_normal(n)
        return (a + np.outer(v, v), c, v), (own(c), own(v))

    def qr_complete(n):
        g = _rng()
        a = g.standard_normal((n, n))
        q, r = np.linalg.qr(a, mode="complete")
        x = g.standard_normal(n)
        return (q, r, x), (own(q), own(r), own(x))

    return [
        Case(
            name="cholesky_update",
            sizes=[16, 64, 256, 1024, 2048, 4096],
            setup=cholesky_update,
            impls={
                "pystat": lambda d: lambda: L.cholesky_update(*d[1]),
                "scipy": lambda d: lambda: sl.cholesky(d[0][0], lower=True, **F),
            },
            reasons={
                "scipy": "informative only, no library has a rank-one Cholesky update: the new "
                "factor from scratch, O(n^3); the target is the O(n^2) bound, one read and one "
                "write of the n x n factor (0.27 GB at 4096, about 3 ms at 100 GB/s)"
            },
        ),
        Case(
            name="qr_insert row",
            sizes=[16, 64, 256, 1024, 2048],
            setup=qr_complete,
            impls={
                "pystat": lambda d: lambda: L.qr_insert(*d[1], d[0][0].shape[0] // 2, axis=0),
                "scipy": lambda d: (
                    lambda: sl.qr_insert(*d[0], d[0][0].shape[0] // 2, which="row", **F)
                ),
            },
            reasons={"scipy": SCIPY},
        ),
        Case(
            name="qr_insert column",
            sizes=[16, 64, 256, 1024, 2048],
            setup=qr_complete,
            impls={
                "pystat": lambda d: lambda: L.qr_insert(*d[1], d[0][0].shape[0] // 2, axis=1),
                "scipy": lambda d: (
                    lambda: sl.qr_insert(*d[0], d[0][0].shape[0] // 2, which="col", **F)
                ),
            },
            reasons={"scipy": SCIPY},
        ),
        Case(
            name="qr_delete row",
            sizes=[16, 64, 256, 1024, 2048],
            setup=qr_complete,
            impls={
                "pystat": lambda d: lambda: L.qr_delete(d[1][0], d[1][1], 1, axis=0),
                "scipy": lambda d: lambda: sl.qr_delete(d[0][0], d[0][1], 1, which="row", **F),
            },
            reasons={"scipy": SCIPY},
        ),
        Case(
            name="qr_delete column",
            sizes=[16, 64, 256, 1024, 2048],
            setup=qr_complete,
            impls={
                "pystat": lambda d: lambda: L.qr_delete(d[1][0], d[1][1], 1, axis=1),
                "scipy": lambda d: lambda: sl.qr_delete(d[0][0], d[0][1], 1, which="col", **F),
            },
            reasons={"scipy": SCIPY},
        ),
        _case(
            "ldl",
            SIDES,
            _symmetric,
            lambda d: lambda: L.ldl(d[2]),
            None,
            lambda d: lambda: sl.ldl(d[0], lower=True, **F),
            "scipy.linalg.ldl (LAPACK sytrf, then the permuted L and block D as pystat returns)",
        ),
    ]


def _decomposition_cases():
    def rank_deficient(n):
        g = _rng()
        h = max(1, n // 2)
        a = g.standard_normal((n, h)) @ g.standard_normal((h, n))
        return a, None, own(a), None

    def two_tall(n):
        g = _rng()
        a = g.standard_normal((2 * n, max(1, n // 2)))
        b = g.standard_normal((2 * n, max(1, n // 2)))
        return a, b, own(a), own(b)

    def pencil(n):
        g = _rng()
        a = g.standard_normal((n, n))
        b = g.standard_normal((n, n))
        return a, b, own(a), own(b)

    return [
        _case(
            "polar",
            SIDES,
            _general,
            lambda d: lambda: L.polar(d[2]),
            None,
            lambda d: lambda: sl.polar(d[0]),
        ),
        _case(
            "null_space",
            SIDES,
            rank_deficient,
            lambda d: lambda: L.null_space(d[2]),
            None,
            lambda d: lambda: sl.null_space(d[0], **F),
        ),
        _case(
            "subspace_angles",
            SIDES,
            two_tall,
            lambda d: lambda: L.subspace_angles(d[2], d[3]),
            None,
            lambda d: lambda: sl.subspace_angles(d[0], d[1]),
            "scipy.linalg.subspace_angles, the standard implementation (descending order)",
        ),
        _case(
            "qz",
            [8, 32, 128, 256],
            pencil,
            lambda d: lambda: L.qz(d[2], d[3]),
            None,
            lambda d: lambda: sl.qz(d[0], d[1], output="real", **F),
            SCIPY + "; qz of random pencils takes 1.9 s at 512",
        ),
    ]


def _equation_cases():
    def sylvester(n):
        # The spectra of a and -b are disjoint, so the solution is unique.
        g = _rng()
        shift = 3.0 * np.sqrt(n) * np.eye(n)
        a = g.standard_normal((n, n)) + shift
        b = g.standard_normal((n, n)) + shift
        c = g.standard_normal((n, n))
        return (a, b, c), (own(a), own(b), own(c))

    def lyapunov(n, discrete=False):
        # A stable a (left half-plane, or inside the unit circle) and a positive definite q;
        # scipy's continuous solver takes the right-hand side with the opposite sign.
        g = _rng()
        m = g.standard_normal((n, n))
        if discrete:
            a = 0.5 * m / np.sqrt(n)
        else:
            a = m - 3.0 * np.sqrt(n) * np.eye(n)
        h = g.standard_normal((n, n))
        q = h @ h.T / n + np.eye(n)
        return (a, q if discrete else -q), (own(a), own(q))

    def riccati(n):
        g = _rng()
        m = max(1, n // 4)
        a = g.standard_normal((n, n))
        b = g.standard_normal((n, m))
        q = np.eye(n)
        r = np.eye(m)
        return (a, b, q, r), tuple(own(x) for x in (a, b, q, r))

    equation_sides = [8, 64, 256, 512]
    riccati_sides = [8, 32, 64, 128]
    return [
        Case(
            name="solve_sylvester",
            sizes=equation_sides,
            setup=sylvester,
            impls={
                "pystat": lambda d: lambda: L.solve_sylvester(*d[1]),
                "scipy": lambda d: lambda: sl.solve_sylvester(*d[0]),
            },
            reasons={"scipy": "scipy.linalg.solve_sylvester (Bartels-Stewart); 2.3 s at 1024"},
        ),
        Case(
            name="solve_lyapunov",
            sizes=equation_sides,
            setup=lyapunov,
            impls={
                "pystat": lambda d: lambda: L.solve_lyapunov(*d[1]),
                "scipy": lambda d: lambda: sl.solve_continuous_lyapunov(*d[0]),
            },
            reasons={"scipy": "scipy.linalg.solve_continuous_lyapunov, given -q"},
        ),
        Case(
            name="solve_lyapunov discrete",
            sizes=equation_sides,
            setup=lambda n: lyapunov(n, discrete=True),
            impls={
                "pystat": lambda d: lambda: L.solve_lyapunov(*d[1], discrete=True),
                "scipy": lambda d: lambda: sl.solve_discrete_lyapunov(*d[0]),
            },
            reasons={"scipy": "scipy.linalg.solve_discrete_lyapunov (bilinear above 10 rows)"},
        ),
        Case(
            name="solve_riccati",
            sizes=riccati_sides,
            setup=riccati,
            impls={
                "pystat": lambda d: lambda: L.solve_riccati(*d[1]),
                "scipy": lambda d: lambda: sl.solve_continuous_are(*d[0], balanced=False),
            },
            reasons={
                "scipy": "scipy.linalg.solve_continuous_are without balancing, as pystat; "
                "0.3 s at 128 and 20 s at 512"
            },
        ),
        Case(
            name="solve_riccati discrete",
            sizes=riccati_sides,
            setup=riccati,
            impls={
                "pystat": lambda d: lambda: L.solve_riccati(*d[1], discrete=True),
                "scipy": lambda d: lambda: sl.solve_discrete_are(*d[0], balanced=False),
            },
            reasons={"scipy": "scipy.linalg.solve_discrete_are without balancing, as pystat"},
        ),
    ]


def _compares():
    """The case-specific comparisons, by case name, with their reasons."""
    lower = (
        "scipy.linalg.cholesky leaves stale entries above the diagonal; the triangles are compared"
    )
    table = {
        "lu": (
            _invariant(_arrays, lambda o: (o[1], o[2], np.argsort(o[0]))),
            "scipy returns the inverse permutation first; it is inverted",
        ),
        "lu F-order": (
            _invariant(_arrays, lambda o: (o[1], o[2], np.argsort(o[0]))),
            "scipy returns the inverse permutation first; it is inverted",
        ),
        "lu packed": (
            _invariant(_arrays, lambda o: (o[0], _swaps_applied(o[1]))),
            "scipy returns LAPACK's row interchanges; they are applied to give the permutation",
        ),
        "least_squares": (_invariant(_arrays, lambda o: (o[0], o[2])), "x and the rank only"),
        "least_squares svd": (_invariant(_arrays, lambda o: (o[0], o[2])), "x and the rank only"),
        "qr r": (
            _invariant(np.asarray, lambda o: o[0][: o[0].shape[1]] if isinstance(o, tuple) else o),
            "scipy returns the full (2n, n) r in a 1-tuple; its first n rows are compared",
        ),
        "cholesky pivoting": (
            _invariant(
                lambda o: (np.tril(o.c)[:, : o.rank], np.asarray(o.permutation), o.rank),
                lambda o: (np.tril(o[0])[:, : o[2]], o[1] - 1, o[2]),
            ),
            "pstrf leaves the columns beyond the rank and the upper triangle unset, and counts "
            "pivots from 1; the first rank columns of the lower triangle are compared",
        ),
        "schur": (_invariant(lambda o: _arrays(o)[:2], _arrays), "t and z; count is pystat's own"),
        "qz": (
            _invariant(lambda o: _arrays(o)[:4], _arrays),
            "aa, bb, q, z; count is pystat's own",
        ),
        "partial_eig hermitian dense": (_invariant(_partial_eig), RECONSTRUCT),
        "partial_svd dense": (_invariant(_partial_svd), RECONSTRUCT + "; svds sorts ascending"),
        "partial_svd randomized": (
            _invariant(_partial_svd, rtol=1e-6),
            RECONSTRUCT + "; different random blocks agree to the accuracy of the method",
        ),
        "eig_tridiagonal": (_invariant(_eig_general), RECONSTRUCT),
        "eig general": (_invariant(_eig_general), "eigenvectors compared with a fixed phase"),
        "ldl": (
            _invariant(_arrays, lambda o: (o[0][o[2]], o[1], o[2])),
            "scipy returns the permuted factor; its rows are put in pystat's order",
        ),
        "null_space": (_invariant(_projector), "a basis is unique only up to rotation: projectors"),
        "subspace_angles": (
            _invariant(lambda o: np.sort(np.asarray(o))),
            "scipy returns the angles in descending order",
        ),
        "cholesky": (_invariant(_lower), lower),
        "cholesky F-order": (_invariant(_lower), lower),
        "cholesky complex128": (_invariant(_lower), lower),
        "cholesky float32": (_invariant(_lower, rtol=1e-4), lower + "; " + FLOAT32),
        "cholesky_update": (_invariant(_lower), lower),
        "solve float32": (_invariant(np.asarray, rtol=1e-3), FLOAT32),
        "expm float32": (_invariant(np.asarray, rtol=1e-4), FLOAT32),
        "qr float32": (_invariant(_qr_pair, rtol=1e-4), FLOAT32),
        "svd float32": (_invariant(_reconstruct_svd, rtol=1e-4), RECONSTRUCT + "; " + FLOAT32),
        "eig hermitian float32": (
            _invariant(_reconstruct_eigh, rtol=1e-4),
            RECONSTRUCT + "; " + FLOAT32,
        ),
    }
    for name in ("svd", "svd full", "svd F-order", "svd complex128"):
        table[name] = (_invariant(_reconstruct_svd), RECONSTRUCT)
    for name in (
        "eig hermitian",
        "eig hermitian complex128",
        "eig hermitian generalized",
        "eig hermitian index_range",
    ):
        table[name] = (_invariant(_reconstruct_eigh), RECONSTRUCT)
    for side in (4, 16, 64):
        table[f"svd batch {side}x{side}"] = (_invariant(_reconstruct_svd), RECONSTRUCT)
        table[f"eig hermitian batch {side}x{side}"] = (_invariant(_reconstruct_eigh), RECONSTRUCT)
    for name in ("qr_update", "qr_insert row", "qr_insert column", "qr_delete row"):
        table[name] = (_invariant(_qr_pair), "q r and |r|, which do not depend on the signs")
    table["qr_delete column"] = table["qr_delete row"]
    return table


def cases() -> list[Case]:
    table = _compares()
    result = _all_cases()
    for case in result:
        if case.name in table:
            case.compare, case.compare_reason = table.pop(case.name)
    if table:
        raise ValueError(f"compares for unknown cases: {sorted(table)}")
    return result


def _all_cases() -> list[Case]:
    return (
        _dense_cases()
        + _dtype_cases()
        + _option_cases()
        + _layout_cases()
        + _vector_norm_cases()
        + _matrix_function_cases()
        + _batch_cases()
        + _partial_cases()
        + _structured_cases()
        + _builder_cases()
        + _factor_update_cases()
        + _decomposition_cases()
        + _equation_cases()
    )
