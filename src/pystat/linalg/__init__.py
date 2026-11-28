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
det = _impl.det
inv = _impl.inv
logdet = _impl.logdet
lu = _impl.lu
lu_solve = _impl.lu_solve
solve = _impl.solve
trace = _impl.trace

__all__ = [
    "cholesky",
    "cholesky_solve",
    "det",
    "inv",
    "logdet",
    "lu",
    "lu_solve",
    "results",
    "solve",
    "trace",
]
