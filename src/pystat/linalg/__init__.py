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

cholesky = _impl.cholesky
cholesky_solve = _impl.cholesky_solve
cond = _impl.cond
det = _impl.det
eig = _impl.eig
inv = _impl.inv
least_squares = _impl.least_squares
logdet = _impl.logdet
lu = _impl.lu
lu_solve = _impl.lu_solve
matrix_norm = _impl.matrix_norm
pinv = _impl.pinv
qr = _impl.qr
rank = _impl.rank
solve = _impl.solve
svd = _impl.svd
trace = _impl.trace
vector_norm = _impl.vector_norm

__all__ = [
    "cholesky",
    "cholesky_solve",
    "cond",
    "det",
    "eig",
    "inv",
    "least_squares",
    "logdet",
    "lu",
    "lu_solve",
    "matrix_norm",
    "pinv",
    "qr",
    "rank",
    "results",
    "solve",
    "svd",
    "trace",
    "vector_norm",
]
