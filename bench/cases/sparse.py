# SPDX-License-Identifier: MIT
"""Benchmarks of pystat.sparse and of the dense names that take sparse input.

scipy.sparse (CSR and CSC arrays) is the comparator: it is the standard sparse matrix library and
there is no faster widely used one in Python. Direct solvers are compared with SuperLU (scipy's
splu and spsolve); Cholesky with SuperLU in its symmetric mode (minimum degree on a + a^T and
diagonal pivots), the setting its documentation gives for positive definite matrices, since no
sparse Cholesky ships with scipy and Accelerate's sparse solvers have no widely used binding.
Sparse QR is compared with SuiteSparseQR (SPQR), the standard multifrontal sparse QR, from the
pyspqr wheel through its C interface (bench/spqr.py).
Iterative methods and partial decompositions are compared with scipy.sparse.linalg (ARPACK for
eigsh and svds) at the same tolerances.
"""

import importlib.util
import pathlib

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from benchkit import Case, own

import pystat as pyst

S = pyst.sparse
ROWS = [100, 10**4, 10**5, 10**6]
GRID = [10, 30, 100, 200]
SCIPY = "scipy.sparse, the standard sparse matrix library"
SUPERLU = "SuperLU through scipy (splu), the standard sparse direct solver in Python"
SUPERLU_SPD = "SuperLU in symmetric mode (MMD_AT_PLUS_A, diag_pivot_thresh=0), scipy's best for SPD"
ITERATIVE = "scipy.sparse.linalg, the standard iterative solvers, at the same tolerance"
REASON = {"scipy": SCIPY}
SPQR = (
    "SuiteSparseQR 4.3 with Accelerate's BLAS (pyspqr wheel, C interface), the standard "
    "multifrontal sparse QR, in its default ordering (COLAMD here)"
)


def _load_spqr():
    path = pathlib.Path(__file__).resolve().parent.parent / "spqr.py"
    spec = importlib.util.spec_from_file_location("_bench_spqr", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


spqr = _load_spqr()


def _to_pystat(a):
    a = a.copy()
    a.sum_duplicates()
    a.sort_indices()
    return S.from_components(
        own(a.data),
        own(a.indices.astype(np.int64)),
        own(a.indptr.astype(np.int64)),
        a.shape,
        format=a.format,
    )


def _random(n, seed=23, per_row=10):
    g = np.random.default_rng(seed)
    rows = np.repeat(np.arange(n), per_row)
    cols = g.integers(0, n, n * per_row)
    values = g.standard_normal(n * per_row)
    a = sp.coo_array((values, (rows, cols)), shape=(n, n)).tocsr()
    a.sum_duplicates()
    a.sort_indices()
    return a


def _laplacian(k, shift=0.0):
    one = sp.diags_array([-np.ones(k - 1), 2 * np.ones(k), -np.ones(k - 1)], offsets=[-1, 0, 1])
    eye = sp.eye_array(k)
    a = (sp.kron(one, eye) + sp.kron(eye, one) + shift * sp.eye_array(k * k)).tocsr()
    a.sort_indices()
    return a


def _unsymmetric(k):
    a = _laplacian(k).tolil()
    n = k * k
    # A convection term makes the matrix unsymmetric, as in the LU benchmarks of the design note.
    for i in range(n - 1):
        a[i, i + 1] += -0.3
    a = a.tocsr()
    a.sort_indices()
    return a


def _one(n):
    a = _random(n)
    x = np.random.default_rng(1).standard_normal(n)
    return {"a": a, "p": _to_pystat(a), "x": x, "px": own(x), "n": n}


def _two(n):
    d = _one(n)
    b = _random(n, seed=29)
    d["b"] = b
    d["pb"] = _to_pystat(b)
    block = np.random.default_rng(2).standard_normal((n, 16))
    d["block"] = block
    d["pblock"] = own(block)
    picks = np.random.default_rng(3).integers(0, n, max(1, n // 10))
    d["picks"] = picks
    d["ppicks"] = own(picks)
    return d


def _case(name, sizes, setup, ours, theirs, reason=SCIPY):
    return Case(
        name=name,
        sizes=sizes,
        setup=setup,
        impls={"pystat": ours, "scipy": theirs},
        reasons={"scipy": reason},
    )


def _construction_cases():
    def coordinates(n):
        g = np.random.default_rng(31)
        r = g.integers(0, n, 10 * n)
        c = g.integers(0, n, 10 * n)
        v = g.standard_normal(10 * n)
        return (r, c, v), (own(r), own(c), own(v)), n

    def dense(n):
        g = np.random.default_rng(37)
        x = g.standard_normal((n, n))
        x[g.random((n, n)) < 0.95] = 0.0
        return x, own(x)

    dense_sides = [10, 300, 1000, 3000]
    return [
        _case(
            "from_coordinates",
            ROWS,
            coordinates,
            lambda d: lambda: S.from_coordinates(*d[1], (d[2], d[2])),
            lambda d: (
                lambda: sp.coo_array((d[0][2], (d[0][0], d[0][1])), shape=(d[2], d[2])).tocsr()
            ),
        ),
        _case(
            "from_dense",
            dense_sides,
            dense,
            lambda d: lambda: S.from_dense(d[1]),
            lambda d: lambda: sp.csr_array(d[0]),
        ),
        _case(
            "to_dense",
            dense_sides,
            lambda n: (lambda x: (sp.csr_array(x[0]), S.from_dense(x[1])))(dense(n)),
            lambda d: lambda: S.to_dense(d[1]),
            lambda d: lambda: d[0].toarray(),
        ),
        _case(
            "coordinates",
            ROWS,
            _one,
            lambda d: lambda: S.coordinates(d["p"]),
            lambda d: lambda: d["a"].tocoo(),
        ),
        _case(
            "asformat csc",
            ROWS,
            _one,
            lambda d: lambda: d["p"].asformat("csc"),
            lambda d: lambda: d["a"].tocsc(),
        ),
        _case(
            "random",
            ROWS,
            lambda n: n,
            lambda n: lambda: S.random((n, n), 10.0 / n, rng=pyst.random.Generator(1)),
            lambda n: lambda: sp.random_array((n, n), density=10.0 / n, format="csr", rng=1),
        ),
    ]


def _elementwise_cases():
    return [
        _case(
            "+", ROWS, _two, lambda d: lambda: d["p"] + d["pb"], lambda d: lambda: d["a"] + d["b"]
        ),
        _case(
            "* element-wise",
            ROWS,
            _two,
            lambda d: lambda: d["p"] * d["pb"],
            lambda d: lambda: d["a"].multiply(d["b"]),
        ),
        _case(
            "* scalar", ROWS, _one, lambda d: lambda: d["p"] * 2.5, lambda d: lambda: d["a"] * 2.5
        ),
        _case("abs", ROWS, _one, lambda d: lambda: abs(d["p"]), lambda d: lambda: abs(d["a"])),
        _case(
            "sqrt of abs",
            ROWS,
            lambda n: (lambda d: {**d, "p": abs(d["p"]), "a": abs(d["a"])})(_one(n)),
            lambda d: lambda: pyst.sqrt(d["p"]),
            lambda d: lambda: d["a"].sqrt(),
        ),
    ]


def _reduction_cases():
    return [
        _case(
            "sum axis 0",
            ROWS,
            _one,
            lambda d: lambda: pyst.sum(d["p"], axis=0),
            lambda d: lambda: d["a"].sum(axis=0),
        ),
        _case(
            "sum axis 1",
            ROWS,
            _one,
            lambda d: lambda: pyst.sum(d["p"], axis=1),
            lambda d: lambda: d["a"].sum(axis=1),
        ),
        _case(
            "max",
            ROWS,
            _one,
            lambda d: lambda: pyst.max(d["p"]),
            lambda d: lambda: d["a"].max(),
        ),
        _case(
            "argmax axis 1",
            ROWS[:3],
            _one,
            lambda d: lambda: pyst.argmax(d["p"], axis=1),
            lambda d: lambda: d["a"].argmax(axis=1),
        ),
        _case(
            "matrix_norm fro",
            ROWS,
            _one,
            lambda d: lambda: pyst.linalg.matrix_norm(d["p"]),
            lambda d: lambda: spl.norm(d["a"]),
        ),
    ]


def _structure_cases():
    return [
        _case(
            "select rows",
            ROWS,
            _two,
            lambda d: lambda: d["p"][d["ppicks"]],
            lambda d: lambda: d["a"][d["picks"]],
        ),
        _case(
            "slice rows",
            ROWS,
            _one,
            lambda d: lambda: d["p"][d["n"] // 4 : d["n"] // 2],
            lambda d: lambda: d["a"][d["n"] // 4 : d["n"] // 2],
        ),
        _case(
            "select columns",
            ROWS,
            _two,
            lambda d: lambda: d["p"][:, d["ppicks"]],
            lambda d: lambda: d["a"][:, d["picks"]],
        ),
        _case(
            "concat rows",
            ROWS,
            _two,
            lambda d: lambda: pyst.concat([d["p"], d["pb"]]),
            lambda d: lambda: sp.vstack([d["a"], d["b"]], format="csr"),
        ),
        _case(
            "kron",
            [10, 30, 100, 300],
            _one,
            lambda d: lambda: pyst.linalg.kron(d["p"], d["p"]),
            lambda d: lambda: sp.kron(d["a"], d["a"], format="csr"),
        ),
        _case(
            "tril",
            ROWS,
            _one,
            lambda d: lambda: pyst.tril(d["p"]),
            lambda d: lambda: sp.tril(d["a"], format="csr"),
        ),
    ]


def _product_cases():
    return [
        _case(
            "matrix vector",
            ROWS,
            _one,
            lambda d: lambda: d["p"] @ d["px"],
            lambda d: lambda: d["a"] @ d["x"],
        ),
        _case(
            "matrix 16 columns",
            ROWS,
            _two,
            lambda d: lambda: d["p"] @ d["pblock"],
            lambda d: lambda: d["a"] @ d["block"],
        ),
        _case(
            "sparse times sparse",
            [100, 10**4, 10**5],
            _two,
            lambda d: lambda: d["p"] @ d["pb"],
            lambda d: lambda: d["a"] @ d["b"],
        ),
    ]


def _system(kind):
    def setup(k):
        if kind == "spd":
            a = _laplacian(k)
        elif kind == "indefinite":
            a = _laplacian(k, shift=-0.5)
        else:
            a = _unsymmetric(k)
        b = np.random.default_rng(41).standard_normal(a.shape[0])
        csc = a.tocsc()
        csc.sort_indices()
        return {"a": a, "csc": csc, "p": _to_pystat(a), "b": b, "pb": own(b)}

    return setup


def _dominant(n):
    # An unsymmetric, diagonally dominant matrix: Krylov methods converge in a few dozen steps.
    a = (_random(n) + 30.0 * sp.eye_array(n)).tocsr()
    a.sort_indices()
    b = np.random.default_rng(43).standard_normal(n)
    return {"a": a, "p": _to_pystat(a), "b": b, "pb": own(b)}


def _factor_setup(kind):
    base = _system(kind)

    def setup(k):
        d = base(k)
        d["factor"] = S.factorize(d["p"], kind="lu" if kind == "general" else "cholesky")
        if kind == "general":
            d["lu"] = spl.splu(d["csc"])
        else:
            d["lu"] = spl.splu(d["csc"], permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0)
        return d

    return setup


def _direct_cases():
    return [
        _case(
            "factorize lu",
            GRID,
            _system("general"),
            lambda d: lambda: S.factorize(d["p"], kind="lu"),
            lambda d: lambda: spl.splu(d["csc"]),
            SUPERLU,
        ),
        _case(
            "factorize cholesky",
            GRID,
            _system("spd"),
            lambda d: lambda: S.factorize(d["p"], kind="cholesky"),
            lambda d: lambda: spl.splu(d["csc"], permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0),
            SUPERLU_SPD,
        ),
        _case(
            "factorize ldlt",
            GRID,
            _system("indefinite"),
            lambda d: lambda: S.factorize(d["p"], kind="ldlt"),
            lambda d: lambda: spl.splu(d["csc"], permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0),
            SUPERLU_SPD,
        ),
        _case(
            "factor_solve lu",
            GRID,
            _factor_setup("general"),
            lambda d: lambda: S.factor_solve(d["factor"], d["pb"]),
            lambda d: lambda: d["lu"].solve(d["b"]),
            SUPERLU,
        ),
        _case(
            "factor_solve cholesky",
            GRID,
            _factor_setup("spd"),
            lambda d: lambda: S.factor_solve(d["factor"], d["pb"]),
            lambda d: lambda: d["lu"].solve(d["b"]),
            SUPERLU_SPD,
        ),
        _case(
            "solve general",
            GRID,
            _system("general"),
            lambda d: lambda: pyst.linalg.solve(d["p"], d["pb"]),
            lambda d: lambda: spl.spsolve(d["csc"], d["b"]),
            "scipy's spsolve (SuperLU), the one-shot sparse solve",
        ),
        _case(
            "factor_solve lu complex conjugate transpose",
            GRID,
            _complex_factor_setup,
            lambda d: lambda: S.factor_solve(d["factor"], d["pb"], transpose=True),
            lambda d: lambda: d["lu"].solve(d["b"], trans="H"),
            "SuperLU through scipy (splu), solving with the conjugate transpose of its factors",
        ),
        _case(
            "solve complex conjugate transpose",
            GRID,
            _complex_system,
            lambda d: lambda: pyst.linalg.solve(d["p"], d["pb"], transpose=True),
            lambda d: lambda: spl.spsolve(d["csc_h"], d["b"]),
            "scipy's spsolve (SuperLU) of the conjugate transpose, which it has no option for",
        ),
    ]


def _complex_system(k):
    a = _unsymmetric(k).astype(np.complex128)
    a = (a + 0.25j * sp.diags_array(np.ones(a.shape[0] - 1), offsets=1)).tocsr()
    a.sort_indices()
    b = np.random.default_rng(47).standard_normal(a.shape[0]) * (1 + 0.5j)
    csc = a.tocsc()
    csc.sort_indices()
    csc_h = a.conj().T.tocsc()
    csc_h.sort_indices()
    return {"a": a, "csc": csc, "csc_h": csc_h, "p": _to_pystat(a), "b": b, "pb": own(b)}


def _complex_factor_setup(k):
    d = _complex_system(k)
    d["factor"] = S.factorize(d["p"], kind="lu")
    d["lu"] = spl.splu(d["csc"])
    return d


def _gradient(k):
    # Forward differences along both grid directions: 2 k (k - 1) rows.
    d = sp.diags_array([-np.ones(k - 1), np.ones(k - 1)], offsets=[0, 1], shape=(k - 1, k))
    eye = sp.eye_array(k)
    return sp.vstack([sp.kron(eye, d), sp.kron(d, eye)])


def _qr_system(tall):
    def setup(k):
        a = _unsymmetric(k)
        if tall:
            # A regularized least-squares problem of about 3 n rows: the grid operator stacked
            # on the discrete gradient.
            a = sp.vstack([a, _gradient(k)])
        csc = a.tocsc()
        csc.sort_indices()
        b = np.random.default_rng(53).standard_normal(a.shape[0])
        d = {"csc": csc, "p": _to_pystat(csc), "b": b, "pb": own(b)}
        d["factor"] = S.factorize(d["p"], kind="qr")
        d["spqr"] = spqr.Factor(csc)
        return d

    return setup


def _qr_case(name, setup, ours, theirs):
    return Case(
        name=name,
        sizes=GRID,
        setup=setup,
        impls={"pystat": ours, "spqr": theirs},
        reasons={"spqr": SPQR},
    )


def _qr_cases():
    if not spqr.available():
        return []
    square, tall = _qr_system(False), _qr_system(True)
    return [
        _qr_case(
            "factorize qr",
            square,
            lambda d: lambda: S.factorize(d["p"], kind="qr"),
            lambda d: lambda: spqr.Factor(d["csc"]),
        ),
        _qr_case(
            "factor_solve qr",
            square,
            lambda d: lambda: S.factor_solve(d["factor"], d["pb"]),
            lambda d: lambda: d["spqr"].solve(d["b"]),
        ),
        _qr_case(
            "factorize qr tall",
            tall,
            lambda d: lambda: S.factorize(d["p"], kind="qr"),
            lambda d: lambda: spqr.Factor(d["csc"]),
        ),
        _qr_case(
            "factor_solve qr tall",
            tall,
            lambda d: lambda: S.factor_solve(d["factor"], d["pb"]),
            lambda d: lambda: d["spqr"].solve(d["b"]),
        ),
        _qr_case(
            "least_squares tall",
            tall,
            lambda d: lambda: pyst.linalg.least_squares(d["p"], d["pb"]),
            lambda d: lambda: spqr.least_squares(d["csc"], d["b"]),
        ),
    ]


def _iterative_cases():
    def operator_setup(k):
        d = _system("spd")(k)
        return d

    return [
        _case(
            "iterative_solve cg",
            [10, 30, 100, 300],
            operator_setup,
            lambda d: lambda: S.iterative_solve(d["p"], d["pb"], method="cg", rtol=1e-8),
            lambda d: lambda: spl.cg(d["a"], d["b"], rtol=1e-8, maxiter=100000),
            ITERATIVE,
        ),
        _case(
            "iterative_solve gmres",
            [100, 10**4, 10**5],
            _dominant,
            lambda d: lambda: S.iterative_solve(d["p"], d["pb"], method="gmres", rtol=1e-8),
            lambda d: lambda: spl.gmres(d["a"], d["b"], rtol=1e-8, restart=50, maxiter=100000),
            ITERATIVE,
        ),
        _case(
            "iterative_solve bicgstab",
            [100, 10**4, 10**5],
            _dominant,
            lambda d: lambda: S.iterative_solve(d["p"], d["pb"], method="bicgstab", rtol=1e-8),
            lambda d: lambda: spl.bicgstab(d["a"], d["b"], rtol=1e-8, maxiter=100000),
            ITERATIVE,
        ),
        _case(
            "expm_multiply",
            [10, 30, 100, 300],
            operator_setup,
            lambda d: lambda: S.expm_multiply(d["p"] * -0.1, d["pb"]),
            lambda d: lambda: spl.expm_multiply(d["a"] * -0.1, d["b"]),
            ITERATIVE,
        ),
        _case(
            "one_norm_estimate",
            [10, 30, 100, 300],
            operator_setup,
            lambda d: lambda: S.one_norm_estimate(d["p"]),
            lambda d: lambda: spl.onenormest(d["a"]),
            ITERATIVE,
        ),
        _case(
            "partial_eig hermitian",
            [30, 100],
            operator_setup,
            lambda d: lambda: pyst.linalg.partial_eig(d["p"], 6, structure="hermitian"),
            lambda d: lambda: spl.eigsh(d["a"], k=6),
            "ARPACK's Lanczos through scipy's eigsh, the standard partial eigensolver",
        ),
        _case(
            "partial_svd",
            [30, 100],
            operator_setup,
            lambda d: lambda: pyst.linalg.partial_svd(d["p"], 6),
            lambda d: lambda: spl.svds(d["a"], k=6),
            "ARPACK through scipy's svds, the standard partial SVD",
        ),
    ]


def cases() -> list[Case]:
    return (
        _construction_cases()
        + _elementwise_cases()
        + _reduction_cases()
        + _structure_cases()
        + _product_cases()
        + _direct_cases()
        + _qr_cases()
        + _iterative_cases()
    )
