# SPDX-License-Identifier: MIT
"""Golden cases of pystat.linalg: bits of every function on fixed random matrices."""

import pystat as pyst

L = pyst.linalg


def _matrices(shape, seed, dtype=pyst.float64):
    rng = pyst.random.Generator(seed)
    a = pyst.random.uniform(shape=shape, rng=rng) - 0.5
    return a.astype(dtype)


def cases():
    a = _matrices((4, 20, 20), 1)
    b = _matrices((4, 20, 3), 2)
    m = _matrices((20, 20), 3)
    spd = m @ m.T + 20.0 * pyst.eye(20)
    c = (_matrices((20, 20), 4) + 1j * _matrices((20, 20), 5)).astype(pyst.complex128)
    # Batches of small matrices run in parallel blocks: the bits must not depend on the threads.
    small = _matrices((3000, 5, 5), 40) + 3.0 * pyst.eye(5)
    # Diagonally dominant: its lower triangle is a positive definite symmetric matrix.
    yield "solve small batch", lambda: L.solve(small, _matrices((3000, 5), 41))
    yield "inv small batch", lambda: L.inv(small)
    yield "det small batch", lambda: L.det(small)
    yield "cholesky small batch", lambda: L.cholesky(small)
    yield "eig small batch", lambda: L.eig(small, structure="symmetric")
    yield "svd small batch", lambda: L.svd(small)
    yield "schur small batch", lambda: L.schur(small, sort="left_half_plane")
    yield "expm small batch", lambda: L.expm(small * 0.1)
    yield "solve", lambda: L.solve(a, b)
    yield "solve float32", lambda: L.solve(a.astype(pyst.float32), b.astype(pyst.float32))
    yield (
        "solve complex transpose",
        lambda: L.solve(c, b[0].astype(pyst.complex128), transpose=True),
    )
    yield "solve symmetric", lambda: L.solve(spd - 25.0 * pyst.eye(20), b[0], structure="symmetric")
    yield "solve positive definite", lambda: L.solve(spd, b[0], structure="positive_definite")
    yield "solve lower", lambda: L.solve(a, b, structure="lower")
    yield "inv", lambda: L.inv(a)
    yield "inv positive definite", lambda: L.inv(spd, structure="positive_definite")
    yield "det", lambda: L.det(a)
    yield "logdet complex", lambda: L.logdet(c)
    yield "lu", lambda: L.lu(_matrices((30, 20), 6))
    yield "lu_solve", lambda: L.lu_solve(*L.lu(m, packed=True), b[1])
    yield "cholesky", lambda: L.cholesky(spd)
    yield "cholesky pivoted", lambda: L.cholesky(spd, pivoting=True)
    yield "cholesky_solve", lambda: L.cholesky_solve(L.cholesky(spd), b[2])
    # Column-major (F-order) stacks are factored as they lie: their own bits, which must not
    # depend on the threads either.
    af = pyst.transpose(a, axis=(0, 2, 1))
    yield "solve F-order", lambda: L.solve(af, b)
    yield (
        "solve F-order small batch",
        lambda: L.solve(pyst.transpose(small, axis=(0, 2, 1)), _matrices((3000, 5, 1), 41)),
    )
    yield (
        "solve F-order complex transpose",
        lambda: L.solve(c.T, b[0].astype(pyst.complex128), transpose=True),
    )
    yield (
        "solve F-order symmetric",
        lambda: L.solve((spd - 25.0 * pyst.eye(20)).T, b[0], structure="symmetric"),
    )
    yield (
        "solve F-order positive definite",
        lambda: L.solve(spd.T, b[0], structure="positive_definite"),
    )
    yield "solve F-order lower", lambda: L.solve(af, b, structure="lower")
    yield "inv F-order", lambda: L.inv(af)
    yield "inv F-order hermitian", lambda: L.inv((c + pyst.conj(c.T)).T, structure="hermitian")
    yield "det F-order", lambda: L.det(af)
    yield "logdet F-order complex", lambda: L.logdet(c.T)
    yield "cholesky F-order upper", lambda: L.cholesky(spd.T, output="upper")
    yield "trace", lambda: L.trace(a)
    t = _matrices((30, 20), 7)
    yield "qr", lambda: L.qr(t)
    yield "qr pivoted complete", lambda: L.qr(t, mode="complete", pivoting=True)
    yield "svd", lambda: L.svd(t)
    yield "svd wide full", lambda: L.svd(t.T, full=True)
    yield "svd complex", lambda: L.svd(c)
    yield "eig hermitian", lambda: L.eig(spd - 25.0 * pyst.eye(20), structure="hermitian")
    yield "eig hermitian subset", lambda: L.eig(spd, structure="hermitian", index_range=(3, 9))
    yield "eig generalized", lambda: L.eig(spd - 25.0 * pyst.eye(20), b=spd, structure="hermitian")
    yield "eig general", lambda: L.eig(m)
    yield "eig general pencil", lambda: L.eig(m, b=spd)
    yield "least_squares", lambda: L.least_squares(t, _matrices((30, 2), 8))
    yield "least_squares svd", lambda: L.least_squares(t, _matrices((30, 2), 8), method="svd")
    yield "rank", lambda: L.rank(a)
    yield "pinv", lambda: L.pinv(t)
    yield "matrix_norm", lambda: [L.matrix_norm(a, ord=o) for o in ("fro", "nuc", 1, 2, pyst.inf)]
    yield "vector_norm", lambda: [L.vector_norm(a, ord=o, axis=-1) for o in (1, 2, 3.5, pyst.inf)]
    yield "vector_norm large", lambda: L.vector_norm(_matrices((1_000_000,), 9))
    yield "cond", lambda: [L.cond(m, ord=o) for o in (2, 1, pyst.inf, "fro")]
    v = _matrices((20,), 10)
    yield "cross", lambda: L.cross(_matrices((50, 3), 11), _matrices((50, 3), 12))
    yield "kron", lambda: L.kron(_matrices((3, 4), 13), _matrices((5, 2), 14))
    yield "block_diag", lambda: L.block_diag([_matrices((2, 3), 15), _matrices((4, 1), 16)])
    yield "toeplitz", lambda: L.toeplitz(v, r=_matrices((15,), 17))
    yield "circulant", lambda: L.circulant(v)
    yield "hankel", lambda: L.hankel(v, r=_matrices((15,), 17))
    yield "matrix_power", lambda: [L.matrix_power(m * 0.2, k) for k in (0, 3, 10, -2)]
    yield "ldl", lambda: L.ldl(spd - 25.0 * pyst.eye(20))
    yield "cholesky_update", lambda: L.cholesky_update(L.cholesky(spd), v)
    yield "cholesky_downdate", lambda: L.cholesky_update(L.cholesky(spd), v, downdate=True)
    band = _matrices((4, 1000), 18) + pyst.array([[0.0], [0.0], [3.0], [0.0]])
    rhs = _matrices((1000,), 19)
    yield "solve_banded", lambda: L.solve_banded(band, rhs, lower_bandwidth=1, upper_bandwidth=2)
    tri = _matrices((3, 1000), 20) + pyst.array([[0.0], [3.0], [0.0]])
    yield (
        "solve_banded tridiagonal",
        lambda: L.solve_banded(tri, rhs, lower_bandwidth=1, upper_bandwidth=1),
    )
    pdb = _matrices((2, 1000), 21) * 0.5 + pyst.array([[3.0], [0.0]])
    yield (
        "solve_banded positive definite",
        lambda: L.solve_banded(pdb, rhs, lower_bandwidth=1, structure="positive_definite"),
    )
    lag = pyst.array([0.7**i for i in range(200)])
    yield "solve_toeplitz", lambda: L.solve_toeplitz(lag, lag, rhs[:200])
    qc, rc = L.qr(t, mode="complete")
    qt, rt = L.qr(t)
    u30 = _matrices((30,), 22)
    yield "qr_update complete", lambda: L.qr_update(qc, rc, u30, v)
    yield "qr_update thin", lambda: L.qr_update(qt, rt, u30, v)
    yield "qr_insert rows", lambda: L.qr_insert(qt, rt, _matrices((3, 20), 23), 5, axis=0)
    yield "qr_insert columns", lambda: L.qr_insert(qt, rt, _matrices((30, 2), 24), 7, axis=1)
    yield "qr_delete rows", lambda: L.qr_delete(qt, rt, 4, count=3, axis=0)
    yield "qr_delete columns", lambda: L.qr_delete(qc, rc, 2, count=2, axis=1)
    yield "hessenberg", lambda: L.hessenberg(m)
    yield "schur", lambda: L.schur(m)
    yield "schur complex sorted", lambda: L.schur(m, output="complex", sort="left_half_plane")
    yield "qz sorted", lambda: L.qz(m, spd, sort="inside_unit_circle")
    yield "polar", lambda: L.polar(t)
    yield "polar left", lambda: L.polar(t, side="left")
    low = _matrices((30, 3), 25) @ _matrices((3, 20), 26)
    yield "null_space", lambda: L.null_space(low)
    yield "column_space", lambda: L.column_space(low)
    yield "subspace_angles", lambda: L.subspace_angles(t[:, :5], low[:, :4])
    yield "eig_tridiagonal", lambda: L.eig_tridiagonal(v, v[:19])
    yield "eig_tridiagonal subset", lambda: L.eig_tridiagonal(v, v[:19], index_range=(4, 9))
    yield "expm", lambda: L.expm(m)
    yield "expm scaled", lambda: L.expm(m * 8.0)
    yield "expm hermitian", lambda: L.expm(spd * 0.01, structure="hermitian")
    yield "sqrtm", lambda: L.sqrtm(spd)
    yield "sqrtm complex", lambda: L.sqrtm(c @ pyst.conj(c).T + 20.0 * pyst.eye(20))
    yield "logm", lambda: L.logm(spd)
    stable = m - 3.0 * pyst.eye(20)
    yield "solve_sylvester", lambda: L.solve_sylvester(stable, m + 3.0 * pyst.eye(20), t[:20])
    yield "solve_lyapunov", lambda: L.solve_lyapunov(stable, spd)
    yield "solve_lyapunov discrete", lambda: L.solve_lyapunov(m * 0.1, spd, discrete=True)
    gain = _matrices((20, 3), 27)
    yield "solve_riccati", lambda: L.solve_riccati(m, gain, pyst.eye(20), pyst.eye(3))
    yield (
        "solve_riccati discrete",
        lambda: L.solve_riccati(m, gain, pyst.eye(20), pyst.eye(3), discrete=True),
    )
    # Partial decompositions: a fresh generator per run, so the start vectors are fixed.
    sym = pyst.sparse.random((3000, 3000), 0.002, rng=pyst.random.Generator(20))
    sym = sym + sym.T + pyst.sparse.from_diagonals(pyst.full(3000, 4.0), 0, (3000, 3000))
    gen = pyst.sparse.random((2000, 2000), 0.003, rng=pyst.random.Generator(21))
    rect = pyst.sparse.random((3000, 1500), 0.003, rng=pyst.random.Generator(22))

    def g(seed):
        return pyst.random.Generator(seed)

    yield "partial_eig hermitian", lambda: L.partial_eig(sym, 6, structure="hermitian", rng=g(23))
    yield (
        "partial_eig hermitian smallest",
        lambda: L.partial_eig(sym, 4, structure="hermitian", which="smallest", rng=g(24)),
    )
    yield (
        "partial_eig hermitian sigma",
        lambda: L.partial_eig(sym, 4, structure="hermitian", sigma=1.0, rng=g(25)),
    )
    yield (
        "partial_eig hermitian dense batch",
        lambda: L.partial_eig(spd[None] * 1.0, 3, structure="hermitian", rng=g(26)),
    )
    yield "partial_eig", lambda: L.partial_eig(gen, 5, rng=g(27))
    yield "partial_eig sigma", lambda: L.partial_eig(gen, 3, sigma=0.1, rng=g(28))
    yield "partial_svd", lambda: L.partial_svd(rect, 5, rng=g(29))
    yield "partial_svd randomized", lambda: L.partial_svd(rect, 5, method="randomized", rng=g(30))
