# SPDX-License-Identifier: MIT
"""Golden cases of pystat.linalg: bits of every function on fixed random matrices."""

import pystat as pyst

L = pyst.linalg


def _matrices(shape, seed, dtype=pyst.float64):
    rng = pyst.random.Generator(seed)
    a = pyst.random.uniform(shape, rng=rng) - 0.5
    return a.astype(dtype)


def cases():
    a = _matrices((4, 20, 20), 1)
    b = _matrices((4, 20, 3), 2)
    m = _matrices((20, 20), 3)
    spd = m @ m.T + 20.0 * pyst.eye(20)
    c = (_matrices((20, 20), 4) + 1j * _matrices((20, 20), 5)).astype(pyst.complex128)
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
    yield "trace", lambda: L.trace(a)
