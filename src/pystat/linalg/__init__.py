# SPDX-License-Identifier: MIT
"""Dense linear algebra.

Every function works on the last two axes and broadcasts over the leading ones, so a stack of
matrices (..., M, N) is handled in one call. float32, float64, complex64 and complex128 are
computed in their own precision; bool and integer input is widened to float64. Exactly singular
input raises LinAlgError (naming the matrix of a batch); nearly singular input gives the result
and a ConditioningWarning. Multi-part results are named tuples from pystat.linalg.results.
"""

from pystat import _core
from pystat.linalg import results

_impl = _core.linalg

block_diag = _impl.block_diag
cholesky = _impl.cholesky
cholesky_solve = _impl.cholesky_solve
cholesky_update = _impl.cholesky_update
circulant = _impl.circulant
column_space = _impl.column_space
cond = _impl.cond
cross = _impl.cross
det = _impl.det
eig = _impl.eig
eig_tridiagonal = _impl.eig_tridiagonal
expm = _impl.expm
hankel = _impl.hankel
hessenberg = _impl.hessenberg
inv = _impl.inv
kron = _impl.kron
ldl = _impl.ldl
least_squares = _impl.least_squares
logdet = _impl.logdet
logm = _impl.logm
lu = _impl.lu
lu_solve = _impl.lu_solve
matrix_norm = _impl.matrix_norm
matrix_power = _impl.matrix_power
null_space = _impl.null_space
partial_eig = _impl.partial_eig
partial_eigh = _impl.partial_eigh
partial_svd = _impl.partial_svd
pinv = _impl.pinv
polar = _impl.polar
qr = _impl.qr
qr_delete = _impl.qr_delete
qr_insert = _impl.qr_insert
qr_update = _impl.qr_update
qz = _impl.qz
rank = _impl.rank
schur = _impl.schur
solve = _impl.solve
solve_banded = _impl.solve_banded
solve_lyapunov = _impl.solve_lyapunov
solve_riccati = _impl.solve_riccati
solve_sylvester = _impl.solve_sylvester
solve_toeplitz = _impl.solve_toeplitz
sqrtm = _impl.sqrtm
subspace_angles = _impl.subspace_angles
svd = _impl.svd
toeplitz = _impl.toeplitz
trace = _impl.trace
vector_norm = _impl.vector_norm

__all__ = [
    "block_diag",
    "cholesky",
    "cholesky_solve",
    "cholesky_update",
    "circulant",
    "column_space",
    "cond",
    "cross",
    "det",
    "eig",
    "eig_tridiagonal",
    "expm",
    "hankel",
    "hessenberg",
    "inv",
    "kron",
    "ldl",
    "least_squares",
    "logdet",
    "logm",
    "lu",
    "lu_solve",
    "matrix_norm",
    "matrix_power",
    "null_space",
    "partial_eig",
    "partial_eigh",
    "partial_svd",
    "pinv",
    "polar",
    "qr",
    "qr_delete",
    "qr_insert",
    "qr_update",
    "qz",
    "rank",
    "results",
    "schur",
    "solve",
    "solve_banded",
    "solve_lyapunov",
    "solve_riccati",
    "solve_sylvester",
    "solve_toeplitz",
    "sqrtm",
    "subspace_angles",
    "svd",
    "toeplitz",
    "trace",
    "vector_norm",
]
