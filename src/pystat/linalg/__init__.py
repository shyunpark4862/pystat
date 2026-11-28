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
cond = _impl.cond
cross = _impl.cross
det = _impl.det
eig = _impl.eig
hankel = _impl.hankel
inv = _impl.inv
kron = _impl.kron
ldl = _impl.ldl
least_squares = _impl.least_squares
logdet = _impl.logdet
lu = _impl.lu
lu_solve = _impl.lu_solve
matrix_norm = _impl.matrix_norm
matrix_power = _impl.matrix_power
pinv = _impl.pinv
qr = _impl.qr
qr_delete = _impl.qr_delete
qr_insert = _impl.qr_insert
qr_update = _impl.qr_update
rank = _impl.rank
solve = _impl.solve
solve_banded = _impl.solve_banded
solve_toeplitz = _impl.solve_toeplitz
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
    "cond",
    "cross",
    "det",
    "eig",
    "hankel",
    "inv",
    "kron",
    "ldl",
    "least_squares",
    "logdet",
    "lu",
    "lu_solve",
    "matrix_norm",
    "matrix_power",
    "pinv",
    "qr",
    "qr_delete",
    "qr_insert",
    "qr_update",
    "rank",
    "results",
    "solve",
    "solve_banded",
    "solve_toeplitz",
    "svd",
    "toeplitz",
    "trace",
    "vector_norm",
]
