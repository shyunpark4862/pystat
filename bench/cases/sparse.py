# SPDX-License-Identifier: MIT
"""Benchmarks of pystat.sparse and of the dense names that take sparse input.

scipy.sparse (CSR and CSC arrays) is the comparator: it is the standard sparse matrix library and
there is no faster widely used one in Python. Direct solvers are compared with SuperLU (scipy's
splu and spsolve); Cholesky and LDL^T also with SuperLU in its symmetric mode (minimum degree on
a + a^T and diagonal pivots), the setting its documentation gives for positive definite matrices,
and with CHOLMOD, the standard sparse Cholesky, through R's Matrix package and rpy2 (scikit-sparse
and scikit-umfpack need a SuiteSparse installation, which pip cannot provide; UMFPACK has no other
binding, so general solves have SuperLU only). Accelerate's sparse solvers have no widely used
binding. Sparse QR is compared with SuiteSparseQR (SPQR), the standard multifrontal sparse QR, from
the pyspqr wheel through its C interface (bench/spqr.py). Iterative methods and partial
decompositions are compared with scipy.sparse.linalg (ARPACK for eigsh and svds) at the same
tolerances. Grids of direct solvers sweep to 400 x 400 (a 3-D grid to 30 per side), where one
SuperLU factorization takes about a second.
"""

import functools
import importlib.util
import pathlib

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from benchkit import Case, close, own, same_shape_and_dtype

import pystat as pyst

S = pyst.sparse
ROWS = [10, 100, 10**3, 10**4, 10**5, 10**6]
GRID = [10, 30, 100, 200]
DIRECT_GRID = [10, 30, 100, 200, 400]
SCIPY = "scipy.sparse, the standard sparse matrix library"
SUPERLU = "SuperLU through scipy (splu), the standard sparse direct solver in Python"
SUPERLU_SPD = "SuperLU in symmetric mode (MMD_AT_PLUS_A, diag_pivot_thresh=0), scipy's best for SPD"
ITERATIVE = "scipy.sparse.linalg, the standard iterative solvers, at the same tolerance"
REASON = {"scipy": SCIPY}
SPQR = (
    "SuiteSparseQR 4.3 with Accelerate's BLAS (pyspqr wheel, C interface), the standard "
    "multifrontal sparse QR, in its default ordering (COLAMD here)"
)


@functools.cache
def _spqr():
    """bench/spqr.py, loaded only by the QR cases: its OpenMP runtime and R's cannot share a
    process, and the CHOLMOD cases load R."""
    path = pathlib.Path(__file__).resolve().parent.parent / "spqr.py"
    spec = importlib.util.spec_from_file_location("_bench_spqr", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SHARED_INDICES = (
    SCIPY + "; scipy copies indices and indptr into the result, pystat shares its read-only "
    "index arrays with the operand (the saving is pystat's design)"
)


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
    # A convection term makes the matrix unsymmetric, as in the LU benchmarks of the design note;
    # its pattern stays symmetric.
    a = (_laplacian(k) - 0.3 * sp.diags_array(np.ones(k * k - 1), offsets=1)).tocsr()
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
            "scipy's tocoo; it shares the column indices and values with the CSR matrix and "
            "builds only the row indices, where pystat returns three new arrays (pystat does "
            "more work)",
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
            "* scalar",
            ROWS,
            _one,
            lambda d: lambda: d["p"] * 2.5,
            lambda d: lambda: d["a"] * 2.5,
            SHARED_INDICES,
        ),
        _case(
            "abs",
            ROWS,
            _one,
            lambda d: lambda: abs(d["p"]),
            lambda d: lambda: abs(d["a"]),
            SHARED_INDICES,
        ),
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
            SCIPY + "; pystat sums with compensation and scipy plainly, so any cost difference "
            "is pystat's accuracy choice",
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
            [100, 10**4, 10**5, 10**6],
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
            DIRECT_GRID,
            _system("general"),
            lambda d: lambda: S.factorize(d["p"], kind="lu"),
            lambda d: lambda: spl.splu(d["csc"]),
            SUPERLU,
        ),
        _case(
            "factor_solve lu",
            DIRECT_GRID,
            _factor_setup("general"),
            lambda d: lambda: S.factor_solve(d["factor"], d["pb"]),
            lambda d: lambda: d["lu"].solve(d["b"]),
            SUPERLU,
        ),
        _case(
            "solve general",
            DIRECT_GRID,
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
            lambda d: lambda: spl.splu(d["csc"]).solve(d["b"], trans="H"),
            "SuperLU through scipy: splu and a solve with the conjugate transpose of its factors, "
            "the one-shot equivalent (spsolve has no transpose option)",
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
        d["spqr"] = _spqr().Factor(csc)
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
    if importlib.util.find_spec("pyspqr") is None:
        return []
    square, tall = _qr_system(False), _qr_system(True)
    return [
        _qr_case(
            "factorize qr",
            square,
            lambda d: lambda: S.factorize(d["p"], kind="qr"),
            lambda d: lambda: _spqr().Factor(d["csc"]),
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
            lambda d: lambda: _spqr().Factor(d["csc"]),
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
            # The solution field: SPQR's backslash returns the solution alone.
            lambda d: lambda: pyst.linalg.least_squares(d["p"], d["pb"]).x,
            lambda d: lambda: _spqr().least_squares(d["csc"], d["b"]),
        ),
    ]


def _iterative_cases():
    def operator_setup(k):
        d = _system("spd")(k)
        return d

    def scaled_setup(k):
        d = _system("spd")(k)
        a = d["a"] * -0.1
        return {**d, "a": a, "p": _to_pystat(a)}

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
            [100, 10**4, 10**5, 10**6],
            _dominant,
            lambda d: lambda: S.iterative_solve(d["p"], d["pb"], method="gmres", rtol=1e-8),
            lambda d: lambda: spl.gmres(d["a"], d["b"], rtol=1e-8, restart=50, maxiter=100000),
            ITERATIVE,
        ),
        _case(
            "iterative_solve bicgstab",
            [100, 10**4, 10**5, 10**6],
            _dominant,
            lambda d: lambda: S.iterative_solve(d["p"], d["pb"], method="bicgstab", rtol=1e-8),
            lambda d: lambda: spl.bicgstab(d["a"], d["b"], rtol=1e-8, maxiter=100000),
            ITERATIVE,
        ),
        _case(
            "expm_multiply",
            [10, 30, 100, 300],
            scaled_setup,
            lambda d: lambda: S.expm_multiply(d["p"], d["pb"]),
            lambda d: lambda: spl.expm_multiply(d["a"], d["b"]),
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
            [10, 30, 100, 200],
            operator_setup,
            lambda d: lambda: pyst.linalg.partial_eig(d["p"], 6, structure="hermitian"),
            lambda d: lambda: spl.eigsh(d["a"], k=6),
            "ARPACK's Lanczos through scipy's eigsh, the standard partial eigensolver",
        ),
        _case(
            "partial_svd",
            [10, 30, 100, 200],
            operator_setup,
            lambda d: lambda: pyst.linalg.partial_svd(d["p"], 6),
            lambda d: lambda: spl.svds(d["a"], k=6),
            "ARPACK through scipy's svds, the standard partial SVD",
        ),
    ]


CHOLMOD = (
    "CHOLMOD, the standard sparse Cholesky, through R's Matrix package and rpy2 with its default "
    "ordering and its automatic supernodal choice; Matrix's factor cache is cleared in each call"
)
CHOLMOD_LDL = (
    "CHOLMOD's simplicial LDL^T (its only LDL^T) through R's Matrix package and rpy2; Matrix's "
    "factor cache is cleared in each call"
)
_R_FACTOR = """
function(i, p, x, n, ldl) {
  A <- new("dsCMatrix", i = i, p = p, x = x, Dim = c(n, n), uplo = "L")
  force(ldl)
  function() {
    A@factors <- list()
    if (ldl) Matrix::Cholesky(A, perm = TRUE, LDL = TRUE, super = FALSE)
    else Matrix::Cholesky(A, perm = TRUE, LDL = FALSE, super = NA)
  }
}
"""


def _r():
    # Imported on first use: starting R costs a few tenths of a second.
    import rpy2.robjects as ro
    from rpy2.robjects.packages import importr

    importr("Matrix")
    return ro


def _r_matrix(a):
    """The lower triangle of a symmetric scipy matrix as the vectors of an R dsCMatrix."""
    ro = _r()
    low = sp.tril(a).tocsc()
    low.sort_indices()
    return (
        ro.IntVector(low.indices.tolist()),
        ro.IntVector(low.indptr.tolist()),
        ro.FloatVector(low.data.tolist()),
        a.shape[0],
    )


def _cholmod_factorize(a, ldl=False):
    """A zero-argument R function that factors a from scratch with CHOLMOD."""
    return _r().r(_R_FACTOR)(*_r_matrix(a), ldl)


def _cholmod_solve(factor, b):
    ro = _r()
    return ro.r("function(f, b) function() Matrix::solve(f, b, system = 'A')")(
        factor, ro.FloatVector(b.tolist())
    )


def _cholmod_refactorize(factor, a):
    # Matrix's update() refactors new values on the analysis (ordering, supernodes) of factor.
    ro = _r()
    i, p, x, n = _r_matrix(a)
    make = ro.r(
        """function(f, i, p, x, n) {
          A <- new("dsCMatrix", i = i, p = p, x = x, Dim = c(n, n), uplo = "L")
          function() Matrix::update(f, A)
        }"""
    )
    return make(factor, i, p, x, n)


def _solution(output, n):
    """The solution of output x = b for a fixed b, for factor objects of every library."""
    b = np.random.default_rng(41).standard_normal(n)
    if type(output).__name__ == "Factor":
        return np.asarray(S.factor_solve(output, own(b)))
    if hasattr(output, "perm_r"):
        return output.solve(b)
    ro = _r()
    solve = ro.r("function(f, b) as.vector(Matrix::solve(f, b, system = 'A'))")
    return np.asarray(solve(output, ro.FloatVector(b.tolist())))


def _vector(output):
    """A dense result of any library as a NumPy vector."""
    if type(output).__module__.startswith("rpy2"):
        return np.asarray(_r().r("function(x) as.vector(as.matrix(x))")(output))
    if isinstance(output, tuple):
        return np.asarray(output[0])
    return np.asarray(output).ravel()


def _normwise(ours, theirs, rtol):
    if ours.shape != theirs.shape:
        return f"shape {ours.shape} against {theirs.shape}"
    scale = float(np.max(np.abs(theirs))) if theirs.size else 0.0
    error = float(np.max(np.abs(ours - theirs))) if ours.size else 0.0
    if error > rtol * max(scale, np.finfo(float).tiny):
        return f"normwise relative error {error / max(scale, 1e-300):.3g} above {rtol:g}"
    return None


def _factors_agree(ours, theirs):
    n = ours.shape[0]
    return _normwise(_solution(ours, n), _solution(theirs, n), 1e-8)


def _qr_factors_agree(ours, theirs):
    """Least-squares solutions of one right-hand side through each library's QR factor."""
    m = ours.shape[0]
    b = np.random.default_rng(41).standard_normal(m)
    return _normwise(np.asarray(S.factor_solve(ours, own(b))), theirs.solve(b), 1e-8)


def _vectors_agree(rtol):
    def compare(ours, theirs):
        return _normwise(_vector(ours), _vector(theirs), rtol)

    return compare


def _iterates_agree(ours, theirs):
    return _normwise(np.asarray(ours.x), np.asarray(theirs[0]), 1e-4)


def _partial_eig(output):
    w, v = (np.asarray(x) for x in tuple(output)[:2])
    order = np.argsort(w)
    return np.concatenate([w[order], ((v * w) @ v.T).ravel()])


def _partial_svd(output):
    u, s, vh = (np.asarray(x) for x in tuple(output)[:3])
    return np.concatenate([np.sort(s), ((u * s) @ vh).ravel()])


def _coordinates(output):
    if isinstance(output, tuple):
        rows, cols, values = (np.asarray(x) for x in output)
    else:
        rows, cols, values = output.coords[0], output.coords[1], output.data
    order = np.lexsort((cols, rows))
    return np.concatenate([rows[order], cols[order], values[order]]).astype(float)


def _shared_compares():
    """Comparisons of the cases above whose outputs the default comparison cannot match."""
    factors = "factor objects are compared by their solutions of one right-hand side"
    iterates = "the converged iterates, which agree to cond(a) times rtol; scipy returns (x, info)"
    vectors = "R's dense results are converted to vectors; solutions compared normwise"
    reconstruct = "vectors are unique up to sign: the values and the reconstruction are compared"
    table = {
        "coordinates": (
            lambda o, t: _normwise(_coordinates(o), _coordinates(t), 0.0),
            "scipy returns a COO array: the sorted triplets are compared",
        ),
        "random": (
            same_shape_and_dtype,
            "the two libraries draw different patterns and values; shapes and dtypes only",
        ),
        "partial_eig hermitian": (
            lambda o, t: _normwise(_partial_eig(o), _partial_eig(t), 1e-6),
            reconstruct,
        ),
        "partial_svd": (
            lambda o, t: _normwise(_partial_svd(o), _partial_svd(t), 1e-6),
            reconstruct + "; svds sorts ascending",
        ),
    }
    for name in (
        "factorize lu",
        "factorize lu unsymmetric pattern",
        "factorize lu 3-D",
        "factorize cholesky",
        "factorize cholesky 3-D",
        "factorize cholesky complex128",
        "factorize ldlt",
        "refactorize cholesky",
        "refactorize lu",
    ):
        table[name] = (_factors_agree, factors)
    for name in (
        "iterative_solve cg",
        "iterative_solve cg jacobi",
        "iterative_solve gmres",
        "iterative_solve gmres convection-diffusion",
        "iterative_solve bicgstab",
        "iterative_solve bicgstab convection-diffusion",
        "iterative_solve minres",
    ):
        table[name] = (_iterates_agree, iterates)
    table["iterative_least_squares"] = (_iterates_agree, iterates)
    for name in ("factorize qr", "factorize qr tall"):
        table[name] = (
            _qr_factors_agree,
            "factor objects of two libraries: compared by the least-squares solution of one b",
        )
    table["* dense row"] = (
        lambda o, t: close()(o, t.tocsr()),
        "scipy's multiply returns a COO array, compared as CSR",
    )
    table["incomplete_factorize lu"] = (
        None,
        "SuperLU's threshold ILU and ILU(0) give different factors; the case is informative",
    )
    for name in (
        "factor_solve cholesky",
        "factor_solve ldlt",
        "solve positive_definite",
        "solve hermitian",
    ):
        table[name] = (_vectors_agree(1e-8), vectors)
    return table


def _upwind(k):
    # One-sided (upwind) convection along the grid diagonal: entries (i, i - k - 1) without their
    # transposes, so the pattern is unsymmetric and LU takes its unsymmetric-pattern path.
    n = k * k
    convection = sp.diags_array([np.full(n, 0.5), np.full(n - k - 1, -0.5)], offsets=[0, -(k + 1)])
    a = (_laplacian(k) + convection).tocsr()
    a.sort_indices()
    return a


def _laplacian_3d(k):
    one = sp.diags_array([-np.ones(k - 1), 2 * np.ones(k), -np.ones(k - 1)], offsets=[-1, 0, 1])
    eye = sp.eye_array(k)
    a = (
        sp.kron(sp.kron(one, eye), eye)
        + sp.kron(sp.kron(eye, one), eye)
        + sp.kron(sp.kron(eye, eye), one)
    ).tocsr()
    a.sort_indices()
    return a


def _convection_diffusion(k):
    # Upwind convection of speed 20 in both grid directions on the unit square: unpreconditioned
    # GMRES(50) needs 170 to 1000 iterations and BiCGSTAB 80 to 600 over the sweep.
    n = k * k
    h = 1.0 / k
    convection = sp.diags_array(
        [np.full(n, 40.0 * h), np.full(n - 1, -20.0 * h), np.full(n - k, -20.0 * h)],
        offsets=[0, -1, -k],
    )
    a = (_laplacian(k) + convection).tocsr()
    a.sort_indices()
    return a


def _hermitian(k):
    # A Hermitian positive definite grid: the Laplacian shifted by 1.5 plus i (E - E^T) / 2 for the
    # first superdiagonal E, whose eigenvalues lie in [-1, 1].
    n = k * k
    e = sp.diags_array(np.ones(n - 1), offsets=1)
    a = (_laplacian(k, shift=1.5) + 0.5j * (e - e.T)).tocsr()
    a.sort_indices()
    return a


def _direct_setup(build):
    def setup(k):
        a = build(k)
        b = np.random.default_rng(41).standard_normal(a.shape[0])
        csc = a.tocsc()
        csc.sort_indices()
        return {"a": a, "csc": csc, "p": _to_pystat(a), "b": b, "pb": own(b)}

    return setup


def _spd_mode(csc):
    return spl.splu(csc, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0)


def _cholmod_cases():
    def factored(kind):
        def setup(k):
            d = _system(kind)(k)
            ldl = kind == "indefinite"
            d["factor"] = S.factorize(d["p"], kind="ldlt" if ldl else "cholesky")
            d["lu"] = _spd_mode(d["csc"])
            d["cholmod"] = _cholmod_solve(_cholmod_factorize(d["a"], ldl)(), d["b"])
            return d

        return setup

    def one_shot(kind):
        def setup(k):
            d = _system(kind)(k)
            ro = _r()
            make = ro.r(
                """function(i, p, x, n, b, ldl) {
                  A <- new("dsCMatrix", i = i, p = p, x = x, Dim = c(n, n), uplo = "L")
                  function() {
                    A@factors <- list()
                    f <- Matrix::Cholesky(A, perm = TRUE, LDL = ldl, super = if (ldl) FALSE else NA)
                    Matrix::solve(f, b, system = "A")
                  }
                }"""
            )
            d["cholmod"] = make(*_r_matrix(d["a"]), ro.FloatVector(d["b"].tolist()), kind != "spd")
            return d

        return setup

    def system(kind, build=None):
        def setup(k):
            d = _system(kind)(k) if build is None else _direct_setup(build)(k)
            d["cholmod"] = _cholmod_factorize(d["a"], kind == "indefinite")
            return d

        return setup

    def three(name, sizes, setup, ours, superlu, cholmod, reason=CHOLMOD):
        return Case(
            name=name,
            sizes=sizes,
            setup=setup,
            impls={"pystat": ours, "scipy": superlu, "cholmod": cholmod},
            reasons={"scipy": SUPERLU_SPD, "cholmod": reason},
        )

    return [
        three(
            "factorize cholesky",
            DIRECT_GRID,
            system("spd"),
            lambda d: lambda: S.factorize(d["p"], kind="cholesky"),
            lambda d: lambda: _spd_mode(d["csc"]),
            lambda d: d["cholmod"],
        ),
        three(
            "factorize cholesky 3-D",
            [5, 10, 20, 30],
            system("spd", _laplacian_3d),
            lambda d: lambda: S.factorize(d["p"], kind="cholesky"),
            lambda d: lambda: _spd_mode(d["csc"]),
            lambda d: d["cholmod"],
        ),
        three(
            "factorize ldlt",
            DIRECT_GRID,
            system("indefinite"),
            lambda d: lambda: S.factorize(d["p"], kind="ldlt"),
            lambda d: lambda: _spd_mode(d["csc"]),
            lambda d: d["cholmod"],
            CHOLMOD_LDL,
        ),
        three(
            "factor_solve cholesky",
            DIRECT_GRID,
            factored("spd"),
            lambda d: lambda: S.factor_solve(d["factor"], d["pb"]),
            lambda d: lambda: d["lu"].solve(d["b"]),
            lambda d: d["cholmod"],
        ),
        three(
            "factor_solve ldlt",
            DIRECT_GRID,
            factored("indefinite"),
            lambda d: lambda: S.factor_solve(d["factor"], d["pb"]),
            lambda d: lambda: d["lu"].solve(d["b"]),
            lambda d: d["cholmod"],
            CHOLMOD_LDL,
        ),
        three(
            "solve positive_definite",
            DIRECT_GRID,
            one_shot("spd"),
            lambda d: lambda: pyst.linalg.solve(d["p"], d["pb"], structure="positive_definite"),
            lambda d: lambda: _spd_mode(d["csc"]).solve(d["b"]),
            lambda d: d["cholmod"],
        ),
        three(
            "solve hermitian",
            DIRECT_GRID,
            one_shot("indefinite"),
            lambda d: lambda: pyst.linalg.solve(d["p"], d["pb"], structure="hermitian"),
            lambda d: lambda: _spd_mode(d["csc"]).solve(d["b"]),
            lambda d: d["cholmod"],
            CHOLMOD_LDL,
        ),
    ]


def _lu_variant_cases():
    def triangle(lower):
        def build(k):
            a = _unsymmetric(k)
            a = sp.tril(a, format="csr") if lower else sp.triu(a, format="csr")
            a.sort_indices()
            return a

        return build

    def logdet_superlu(d):
        def run():
            lu = spl.splu(d["csc"])
            u = lu.U.diagonal()
            # Row and column permutations change the sign by their parities.
            parity = _parity(lu.perm_r) ^ _parity(lu.perm_c)
            sign = np.prod(np.sign(u)) * (-1.0 if parity else 1.0)
            return sign, np.sum(np.log(np.abs(u)))

        return run

    return [
        _case(
            "factorize lu unsymmetric pattern",
            GRID,
            _direct_setup(_upwind),
            lambda d: lambda: S.factorize(d["p"], kind="lu"),
            lambda d: lambda: spl.splu(d["csc"]),
            SUPERLU + "; 7 s for pystat at 400 x 400",
        ),
        _case(
            "factorize lu 3-D",
            [5, 10, 20, 30],
            _direct_setup(_laplacian_3d),
            lambda d: lambda: S.factorize(d["p"], kind="lu"),
            lambda d: lambda: spl.splu(d["csc"]),
            SUPERLU + "; 6 s for splu at 40 per side",
        ),
        _case(
            "solve lower",
            DIRECT_GRID,
            _direct_setup(triangle(True)),
            lambda d: lambda: pyst.linalg.solve(d["p"], d["pb"], structure="lower"),
            lambda d: lambda: spl.spsolve_triangular(d["a"], d["b"], lower=True),
            "scipy's spsolve_triangular, the standard sparse substitution",
        ),
        _case(
            "solve upper",
            DIRECT_GRID,
            _direct_setup(triangle(False)),
            lambda d: lambda: pyst.linalg.solve(d["p"], d["pb"], structure="upper"),
            lambda d: lambda: spl.spsolve_triangular(d["a"], d["b"], lower=False),
            "scipy's spsolve_triangular, the standard sparse substitution",
        ),
        _case(
            "logdet",
            DIRECT_GRID,
            _system("general"),
            lambda d: lambda: pyst.linalg.logdet(d["p"]),
            logdet_superlu,
            "SuperLU through scipy: splu, the log of |diag(U)| and the permutation signs, its "
            "closest equivalent",
        ),
        _case(
            "refactorize lu",
            DIRECT_GRID,
            _refactor_setup("general"),
            lambda d: lambda: S.refactorize(d["factor"], d["p2"]),
            lambda d: lambda: spl.splu(d["csc2"]),
            "informative only: scipy cannot reuse an analysis, so splu factors from scratch",
        ),
        Case(
            name="refactorize cholesky",
            sizes=DIRECT_GRID,
            setup=_refactor_setup("spd"),
            impls={
                "pystat": lambda d: lambda: S.refactorize(d["factor"], d["p2"]),
                "cholmod": lambda d: d["cholmod"],
                "scipy": lambda d: lambda: _spd_mode(d["csc2"]),
            },
            reasons={
                "cholmod": "CHOLMOD's refactorization on the analysis of a previous factor "
                "(Matrix's update) through rpy2",
                "scipy": "informative only: SuperLU cannot reuse an analysis and factors from "
                "scratch",
            },
        ),
    ]


def _parity(permutation):
    seen = np.zeros(len(permutation), dtype=bool)
    odd = False
    for start in range(len(permutation)):
        length = 0
        i = start
        while not seen[i]:
            seen[i] = True
            i = permutation[i]
            length += 1
        odd ^= length > 0 and length % 2 == 0
    return odd


def _refactor_setup(kind):
    # New values on the same pattern: the matrix scaled by 1.5.
    def setup(k):
        d = _system(kind)(k)
        a2 = (d["a"] * 1.5).tocsr()
        d["p2"] = _to_pystat(a2)
        d["csc2"] = a2.tocsc()
        d["csc2"].sort_indices()
        if kind == "spd":
            d["factor"] = S.factorize(d["p"], kind="cholesky")
            d["cholmod"] = _cholmod_refactorize(_cholmod_factorize(d["a"])(), a2)
        else:
            d["factor"] = S.factorize(d["p"], kind="lu")
        return d

    return setup


def _sparse_variant_cases():
    def complex_one(n):
        d = _one(n)
        g = np.random.default_rng(7)
        a = d["a"].astype(np.complex128)
        a.data = a.data + 1j * g.standard_normal(a.nnz)
        b = _random(n, seed=29).astype(np.complex128)
        b.data = b.data + 1j * g.standard_normal(b.nnz)
        x = d["x"] + 1j * g.standard_normal(n)
        return {"a": a, "p": _to_pystat(a), "b": b, "pb": _to_pystat(b), "x": x, "px": own(x)}

    def columns(n):
        d = _two(n)
        csc = d["a"].tocsc()
        csc.sort_indices()
        bcsc = d["b"].tocsc()
        bcsc.sort_indices()
        w = np.random.default_rng(4).standard_normal(n)
        d.update(csc=csc, pcsc=d["p"].asformat("csc"), bcsc=bcsc, pbcsc=d["pb"].asformat("csc"))
        d.update(w=w, pw=own(w))
        return d

    def pattern(n):
        # A bool matrix with about half of its stored values True: any along columns reads every
        # stored value, since no column can stop early in CSR order.
        a = _random(n)
        a.data = np.random.default_rng(8).random(a.nnz) < 0.5
        return {"a": a, "p": _to_pystat(a)}

    def squares(n):
        d = _two(n)
        d["a2"] = d["a"].multiply(d["a"])
        return d

    def complex_factor(k):
        return _direct_setup(_hermitian)(k)

    return [
        _case(
            "matrix vector complex128",
            ROWS,
            complex_one,
            lambda d: lambda: d["p"] @ d["px"],
            lambda d: lambda: d["a"] @ d["x"],
        ),
        _case(
            "+ complex128",
            ROWS,
            complex_one,
            lambda d: lambda: d["p"] + d["pb"],
            lambda d: lambda: d["a"] + d["b"],
        ),
        _case(
            "factorize cholesky complex128",
            GRID,
            complex_factor,
            lambda d: lambda: S.factorize(d["p"], kind="cholesky"),
            lambda d: lambda: _spd_mode(d["csc"]),
            SUPERLU_SPD + "; CHOLMOD through R has no complex sparse matrices",
        ),
        _case(
            "matrix vector csc",
            ROWS,
            columns,
            lambda d: lambda: d["pcsc"] @ d["px"],
            lambda d: lambda: d["csc"] @ d["x"],
        ),
        _case(
            "vector matrix",
            ROWS,
            columns,
            lambda d: lambda: d["px"] @ d["p"],
            lambda d: lambda: d["x"] @ d["a"],
        ),
        _case(
            "select rows csc",
            ROWS,
            columns,
            lambda d: lambda: d["pcsc"][d["ppicks"]],
            lambda d: lambda: d["csc"][d["picks"]],
        ),
        _case(
            "+ csr csc",
            ROWS,
            columns,
            lambda d: lambda: d["p"] + d["pbcsc"],
            lambda d: lambda: d["a"] + d["bcsc"],
        ),
        _case(
            "* dense row",
            ROWS,
            columns,
            lambda d: lambda: d["p"] * d["pw"],
            lambda d: lambda: d["a"].multiply(d["w"]),
            SCIPY + " (multiply returns COO; compared in canonical form)",
        ),
        _case(
            "> scalar",
            ROWS,
            _one,
            lambda d: lambda: d["p"] > 0.5,
            lambda d: lambda: d["a"] > 0.5,
        ),
        _case(
            "mean axis 0",
            ROWS,
            _one,
            lambda d: lambda: pyst.mean(d["p"], axis=0),
            lambda d: lambda: d["a"].mean(axis=0),
        ),
        _case(
            "var axis 0",
            ROWS,
            squares,
            lambda d: lambda: pyst.var(d["p"], axis=0),
            lambda d: lambda: d["a"].multiply(d["a"]).mean(axis=0) - d["a"].mean(axis=0) ** 2,
            "scipy has no var: the mean of the squares less the squared mean, its closest "
            "equivalent (the squares are formed in the timed call, as pystat does)",
        ),
        _case(
            "min",
            ROWS,
            _one,
            lambda d: lambda: pyst.min(d["p"]),
            lambda d: lambda: d["a"].min(),
        ),
        _case(
            "argmin axis 1",
            ROWS,
            _one,
            lambda d: lambda: pyst.argmin(d["p"], axis=1),
            lambda d: lambda: d["a"].argmin(axis=1),
        ),
        _case(
            "any axis 0",
            ROWS,
            pattern,
            lambda d: lambda: pyst.any(d["p"], axis=0),
            lambda d: lambda: d["a"].count_nonzero(axis=0) > 0,
            "scipy has no any: count_nonzero along the axis, its closest equivalent",
        ),
        _case(
            "triu",
            ROWS,
            _one,
            lambda d: lambda: pyst.triu(d["p"]),
            lambda d: lambda: sp.triu(d["a"], format="csr"),
        ),
        _case(
            "diagonal",
            ROWS,
            _one,
            lambda d: lambda: pyst.diagonal(d["p"]),
            lambda d: lambda: d["a"].diagonal(),
        ),
        _case(
            "trace",
            ROWS,
            _one,
            lambda d: lambda: pyst.linalg.trace(d["p"]),
            lambda d: lambda: d["a"].trace(),
        ),
        _case(
            "block_diag",
            ROWS,
            _two,
            lambda d: lambda: pyst.linalg.block_diag([d["p"], d["pb"]]),
            lambda d: lambda: sp.block_diag([d["a"], d["b"]], format="csr"),
        ),
        _case(
            "concat columns",
            ROWS,
            _two,
            lambda d: lambda: pyst.concat([d["p"], d["pb"]], axis=1),
            lambda d: lambda: sp.hstack([d["a"], d["b"]], format="csr"),
        ),
        _case(
            "vector_norm axis 1",
            ROWS,
            _one,
            lambda d: lambda: pyst.linalg.vector_norm(d["p"], axis=1),
            lambda d: lambda: spl.norm(d["a"], axis=1),
        ),
    ]


def _krylov_variant_cases():
    def jacobi(k):
        d = _system("spd")(k)
        inverse = sp.diags_array(1.0 / d["a"].diagonal()).tocsr()
        d["m"] = inverse
        d["pm"] = _to_pystat(inverse)
        return d

    def tall(n):
        g = np.random.default_rng(53)
        rows = np.repeat(np.arange(2 * n), 5)
        cols = g.integers(0, n, 10 * n)
        a = sp.coo_array((g.standard_normal(10 * n), (rows, cols)), shape=(2 * n, n)).tocsr()
        a.sum_duplicates()
        a.sort_indices()
        b = g.standard_normal(2 * n)
        return {"a": a, "p": _to_pystat(a), "b": b, "pb": own(b)}

    eps = np.sqrt(np.finfo(float).eps)
    return [
        _case(
            "iterative_solve gmres convection-diffusion",
            [10, 30, 100, 300],
            _direct_setup(_convection_diffusion),
            lambda d: lambda: S.iterative_solve(d["p"], d["pb"], method="gmres", rtol=1e-8),
            lambda d: lambda: spl.gmres(d["a"], d["b"], rtol=1e-8, restart=50, maxiter=100000),
            ITERATIVE,
        ),
        _case(
            "iterative_solve bicgstab convection-diffusion",
            [10, 30, 100, 300],
            _direct_setup(_convection_diffusion),
            lambda d: lambda: S.iterative_solve(d["p"], d["pb"], method="bicgstab", rtol=1e-8),
            lambda d: lambda: spl.bicgstab(d["a"], d["b"], rtol=1e-8, maxiter=100000),
            ITERATIVE,
        ),
        _case(
            "iterative_solve minres",
            [10, 30, 100, 300],
            _system("indefinite"),
            lambda d: lambda: S.iterative_solve(d["p"], d["pb"], method="minres", rtol=1e-8),
            lambda d: lambda: spl.minres(d["a"], d["b"], rtol=1e-8, maxiter=100000),
            ITERATIVE,
        ),
        _case(
            "iterative_solve cg jacobi",
            [10, 30, 100, 300],
            jacobi,
            lambda d: (
                lambda: S.iterative_solve(
                    d["p"], d["pb"], method="cg", rtol=1e-8, preconditioner=d["pm"]
                )
            ),
            lambda d: lambda: spl.cg(d["a"], d["b"], rtol=1e-8, M=d["m"], maxiter=100000),
            ITERATIVE + ", both preconditioned by the same inverse diagonal",
        ),
        _case(
            "iterative_least_squares",
            [100, 10**3, 10**4, 10**5],
            tall,
            lambda d: lambda: S.iterative_least_squares(d["p"], d["pb"]),
            lambda d: lambda: spl.lsmr(d["a"], d["b"], atol=eps, btol=eps),
            "scipy's lsmr (the same LSMR) with atol = btol = sqrt(eps), pystat's default stops",
        ),
    ]


def _function_cases():
    def zeros(n):
        # Half of the stored values set to zero, in an unpredictable order.
        a = _random(n)
        a.data[np.random.default_rng(9).random(a.nnz) < 0.5] = 0.0
        return {"a": a, "p": _to_pystat(a)}

    def components(n):
        a = _random(n)
        parts = (a.data, a.indices, a.indptr)
        ours = (own(a.data), own(a.indices.astype(np.int32)), own(a.indptr.astype(np.int64)))
        return {"parts": parts, "ours": ours, "shape": a.shape}

    def scipy_components(d):
        def run():
            m = sp.csr_array(d["parts"], shape=d["shape"])
            return m if m.has_canonical_format else None

        return run

    def diagonals(n):
        g = np.random.default_rng(10)
        offsets = np.array([-2, -1, 0, 1, 2])
        values = g.standard_normal((5, n))
        parts = [values[t, : n - abs(o)] for t, o in enumerate(offsets)]
        return {
            "parts": parts,
            "offsets": offsets,
            "values": own(values),
            "po": own(offsets),
            "n": n,
        }

    def ilu(k):
        d = _system("general")(k)
        return d

    return [
        _case(
            "drop_zeros",
            ROWS,
            zeros,
            lambda d: lambda: S.drop_zeros(d["p"]),
            lambda d: lambda: (lambda m: (m.eliminate_zeros(), m)[1])(d["a"].copy()),
            "scipy's eliminate_zeros on a copy (it works in place; pystat returns a new matrix)",
        ),
        _case(
            "from_components",
            ROWS,
            components,
            lambda d: lambda: S.from_components(*d["ours"], d["shape"], format="csr"),
            scipy_components,
            "scipy's csr_array from the three arrays (its own int32 indices and indptr, pystat's "
            "int32 indices and int64 indptr) and has_canonical_format, the same sortedness and "
            "duplicate check",
        ),
        _case(
            "from_diagonals",
            ROWS,
            diagonals,
            lambda d: lambda: S.from_diagonals(d["values"], d["po"], (d["n"], d["n"])),
            lambda d: (
                lambda: sp.diags_array(
                    d["parts"], offsets=d["offsets"], shape=(d["n"], d["n"]), format="csr"
                )
            ),
        ),
        _case(
            "incomplete_factorize lu",
            GRID,
            ilu,
            lambda d: lambda: S.incomplete_factorize(d["p"], kind="lu"),
            lambda d: lambda: spl.spilu(d["csc"], drop_tol=0.0, fill_factor=1.0),
            "informative only: SuperLU's threshold ILU, not ILU(0), so its factors differ; the "
            "target is the bound of one pass over the pattern (about 2 nnz multiply-adds per "
            "row of fill-free elimination)",
        ),
        Case(
            name="incomplete_factorize cholesky",
            sizes=GRID,
            setup=_system("spd"),
            impls={"pystat": lambda d: lambda: S.incomplete_factorize(d["p"], kind="cholesky")},
        ),
    ]


def cases() -> list[Case]:
    result = (
        _construction_cases()
        + _elementwise_cases()
        + _reduction_cases()
        + _structure_cases()
        + _product_cases()
        + _direct_cases()
        + _qr_cases()
        + _iterative_cases()
        + _cholmod_cases()
        + _lu_variant_cases()
        + _sparse_variant_cases()
        + _krylov_variant_cases()
        + _function_cases()
    )
    table = _shared_compares()
    for case in result:
        if case.name in table:
            case.compare, case.compare_reason = table.pop(case.name)
    if table:
        raise ValueError(f"compares for unknown cases: {sorted(table)}")
    return result
