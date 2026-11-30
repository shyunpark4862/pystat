# SPDX-License-Identifier: MIT
"""Golden cases of pystat.sparse: bits of every function on fixed random matrices."""

import pystat as pyst

S = pyst.sparse


def _ints(n, high, seed):
    return pyst.random.integers(0, high, shape=n, rng=pyst.random.Generator(seed))


def cases():
    # Large enough to be split over threads.
    m, n, k = 3000, 2000, 400_000
    rows, cols = _ints(k, m, 1), _ints(k, n, 2)
    values = pyst.random.uniform(shape=k, rng=pyst.random.Generator(3)) - 0.5
    a = S.from_coordinates(rows, cols, values, (m, n))
    yield "from_coordinates", lambda: a
    yield (
        "from_coordinates csc",
        lambda: S.from_coordinates(rows, cols, values, (m, n), format="csc"),
    )
    yield (
        "from_coordinates int32 scalar",
        lambda: S.from_coordinates(rows, cols, 1, (m, n)).astype(pyst.int32),
    )
    yield "asformat", lambda: a.asformat("csc")
    yield "astype float32", lambda: a.astype(pyst.float32)
    yield (
        "to_dense",
        lambda: S.to_dense(
            S.from_coordinates(_ints(5000, 300, 4), _ints(5000, 200, 5), 1.5, (300, 200))
        ),
    )
    yield (
        "from_dense",
        lambda: S.from_dense(
            S.to_dense(S.random((500, 400), 0.05, rng=pyst.random.Generator(6))), format="csc"
        ),
    )
    yield "coordinates", lambda: S.coordinates(a.asformat("csc"))
    yield (
        "from_components",
        lambda: S.from_components(a.data, a.indices, a.indptr, (m, n), format="csr"),
    )
    d = pyst.random.uniform(shape=(3, 1000), rng=pyst.random.Generator(7))
    yield "from_diagonals", lambda: S.from_diagonals(d, pyst.array([-1, 0, 2]), (1000, 1000))
    yield "random", lambda: S.random((4000, 3000), 0.01, rng=pyst.random.Generator(8))
    yield (
        "random complex csc",
        lambda: S.random(
            (300, 200), 0.1, dtype="complex64", format="csc", rng=pyst.random.Generator(9)
        ),
    )
    yield from element_cases()
    yield from reduce_cases()
    yield from structure_cases()
    yield from product_cases()
    yield from factor_cases()
    yield from iterative_cases()


def element_cases():
    a = S.random((3000, 2000), 0.05, rng=pyst.random.Generator(11))
    b = S.random((3000, 2000), 0.05, rng=pyst.random.Generator(12)).asformat("csc")
    w = pyst.random.uniform(shape=(3000, 1), rng=pyst.random.Generator(13)) + 0.5
    yield "add", lambda: a + b
    yield "subtract", lambda: a - b
    yield "multiply", lambda: a * b
    yield "maximum", lambda: pyst.maximum(a, b)
    yield "scale dense", lambda: a * w
    yield "divide dense", lambda: a / w
    yield "power", lambda: a**3
    yield "compare", lambda: a > 0.5
    yield "sqrt", lambda: pyst.sqrt(a)
    yield "round", lambda: round(a, 3)
    yield "and", lambda: (a > 0.2) & (b > 0.2)


def reduce_cases():
    a = S.random((5000, 3000), 0.02, rng=pyst.random.Generator(21))
    c = a.asformat("csc")
    for f in ("sum", "mean", "var", "std", "min", "max", "argmin", "argmax", "any", "all"):
        fn = getattr(pyst, f)
        yield f"{f} rows", lambda fn=fn: fn(a, axis=1)
        yield f"{f} columns", lambda fn=fn: fn(a, axis=0)
        yield f"{f} all", lambda fn=fn: fn(c)
    yield "sum columns csc", lambda: pyst.sum(c, axis=0)
    yield "var rows csc ddof", lambda: pyst.var(c, axis=1, ddof=1)


def structure_cases():
    a = S.random((5000, 3000), 0.02, rng=pyst.random.Generator(31))
    b = S.random((2000, 3000), 0.02, rng=pyst.random.Generator(32)).asformat("csc")
    rows = pyst.random.integers(0, 5000, shape=3000, rng=pyst.random.Generator(33))
    cols = pyst.random.integers(0, 3000, shape=2000, rng=pyst.random.Generator(34))
    yield "select rows", lambda: a[rows]
    yield "select columns", lambda: a[:, cols]
    yield "select slices csc", lambda: b[100:1900:3, ::-2]
    yield "concat", lambda: pyst.concat([a, b])
    yield "concat columns", lambda: pyst.concat([a[:2000], b], axis=1)
    k = S.random((20, 30), 0.3, rng=pyst.random.Generator(35))
    yield "kron", lambda: pyst.linalg.kron(a[:200, :100], k)
    yield "block_diag", lambda: pyst.linalg.block_diag((a, k, b))
    yield "tril", lambda: pyst.tril(a, k=-5)
    yield "triu csc", lambda: pyst.triu(b, k=10)
    yield "diagonal", lambda: pyst.diagonal(a, k=7)
    yield "trace", lambda: pyst.linalg.trace(a)
    yield "drop_zeros", lambda: S.drop_zeros(a, atol=0.5)
    yield "vector_norm rows", lambda: pyst.linalg.vector_norm(a, axis=1)
    yield "vector_norm columns", lambda: pyst.linalg.vector_norm(a, ord=3, axis=0)
    yield "matrix_norm", lambda: pyst.linalg.matrix_norm(a, ord=1)


def product_cases():
    a = S.random((20000, 8000), 0.002, rng=pyst.random.Generator(41))
    b = S.random((8000, 6000), 0.002, rng=pyst.random.Generator(42))
    x = pyst.random.uniform(shape=8000, rng=pyst.random.Generator(43))
    w = pyst.random.uniform(shape=(8000, 8), rng=pyst.random.Generator(44))
    y = pyst.random.uniform(shape=(3, 20000), rng=pyst.random.Generator(45))
    yield "csr times vector", lambda: a @ x
    yield "csc times vector", lambda: a.asformat("csc") @ x
    yield "csr times block", lambda: a @ w
    yield "csc times block", lambda: a.asformat("csc") @ w
    yield "dense times csr", lambda: y @ a
    yield "sparse times sparse", lambda: a @ b
    yield "gram", lambda: a.T @ a
    yield "float32 times vector", lambda: a.astype(pyst.float32) @ x.astype(pyst.float32)


def factor_cases():
    g = 120
    n = g * g
    rows, cols, vals = [], [], []
    # A 2-D Laplacian assembled from coordinates.
    for i in range(g):
        for j in range(g):
            k = i * g + j
            rows.append(k)
            cols.append(k)
            vals.append(4.01)
            for di, dj in ((1, 0), (0, 1)):
                if i + di < g and j + dj < g:
                    q = (i + di) * g + j + dj
                    rows += [k, q]
                    cols += [q, k]
                    vals += [-1.0, -1.0]
    a = S.from_coordinates(
        pyst.array(rows), pyst.array(cols), pyst.array(vals), (n, n), format="csc"
    )
    b = pyst.random.uniform(shape=(n, 3), rng=pyst.random.Generator(51))
    f = S.factorize(a, kind="cholesky")
    yield "cholesky solve", lambda: S.factor_solve(f, b)
    yield "cholesky solve transpose", lambda: S.factor_solve(f, b[:, 0], transpose=True)
    yield "cholesky logdet", lambda: tuple(S.factor_logdet(f))
    yield (
        "cholesky natural",
        lambda: S.factor_solve(S.factorize(a, kind="cholesky", ordering="natural"), b),
    )
    yield "refactorize", lambda: S.factor_solve(S.refactorize(f, a * 2.0), b)
    skew = a + S.from_diagonals(pyst.full((2, n), 0.3), pyst.array([1, -2]), (n, n), format="csc")
    fu = S.factorize(skew, kind="lu")
    yield "lu solve", lambda: S.factor_solve(fu, b)
    yield "lu solve transpose", lambda: S.factor_solve(fu, b, transpose=True)
    yield "lu logdet", lambda: tuple(S.factor_logdet(fu))
    yield "lu amd", lambda: S.factor_solve(S.factorize(skew, kind="lu", ordering="amd"), b)
    yield "linalg solve general", lambda: pyst.linalg.solve(skew, b)
    yield "linalg solve lower", lambda: pyst.linalg.solve(skew, b, structure="lower")
    yield (
        "linalg solve upper transpose",
        lambda: pyst.linalg.solve(skew, b, structure="upper", transpose=True),
    )
    yield "linalg logdet", lambda: tuple(pyst.linalg.logdet(skew))
    tall = pyst.concat([a, S.from_diagonals(pyst.full(n, 0.5), 0, (n, n), format="csc")])
    fq = S.factorize(tall[: n + 3000], kind="qr")
    bq = pyst.random.uniform(shape=(n + 3000, 2), rng=pyst.random.Generator(52))
    yield "qr least squares", lambda: S.factor_solve(fq, bq)
    yield "qr minimum norm", lambda: S.factor_solve(fq, b[:, :2], transpose=True)
    yield "linalg least_squares", lambda: tuple(pyst.linalg.least_squares(tall[: n + 3000], bq))
    shifted = a - S.from_diagonals(pyst.full(n, 4.5), 0, (n, n), format="csc")
    fl = S.factorize(shifted, kind="ldlt")
    yield "ldlt solve", lambda: S.factor_solve(fl, b)
    yield "ldlt solve vector", lambda: S.factor_solve(fl, b[:, 0])
    yield "ldlt logdet", lambda: tuple(S.factor_logdet(fl))
    yield "ldlt refactorize", lambda: S.factor_solve(S.refactorize(fl, shifted * 3.0), b)
    yield (
        "cholesky float32",
        lambda: S.factor_solve(
            S.factorize(a.astype(pyst.float32), kind="cholesky"), b.astype(pyst.float32)
        ),
    )


def _laplacian(g):
    t = S.from_diagonals(
        pyst.array([[-1.0] * g, [2.0] * g, [-1.0] * g]), pyst.array([-1, 0, 1]), (g, g)
    )
    eye = S.from_diagonals(pyst.full(g, 1.0), 0, (g, g))
    return pyst.linalg.kron(eye, t) + pyst.linalg.kron(t, eye)


def iterative_cases():
    a = _laplacian(150)
    n = 150 * 150
    b = pyst.random.uniform(shape=n, rng=pyst.random.Generator(61)) - 0.5
    skew = a + S.from_diagonals(pyst.full(n, 0.3), 1, (n, n))
    yield "cg", lambda: tuple(S.iterative_solve(a, b, method="cg"))
    yield (
        "cg ic0",
        lambda: tuple(
            S.iterative_solve(
                a, b, method="cg", preconditioner=S.incomplete_factorize(a, kind="cholesky")
            )
        ),
    )
    yield "minres", lambda: tuple(S.iterative_solve(a, b, method="minres"))
    yield (
        "gmres ilu0",
        lambda: tuple(
            S.iterative_solve(
                skew, b, method="gmres", restart=20, preconditioner=S.incomplete_factorize(skew)
            )
        ),
    )
    yield "bicgstab", lambda: tuple(S.iterative_solve(skew, b, method="bicgstab"))
    tall = pyst.concat([a, S.from_diagonals(pyst.full(n, 0.5), 0, (n, n))])
    bb = pyst.random.uniform(shape=2 * n, rng=pyst.random.Generator(62))
    yield "lsmr", lambda: tuple(S.iterative_least_squares(tall, bb, damp=0.1))
    yield "one_norm_estimate", lambda: S.one_norm_estimate(skew)
    yield "expm_multiply", lambda: S.expm_multiply(-a, b, t=pyst.array([0.5, 0.1, 1.0]))
