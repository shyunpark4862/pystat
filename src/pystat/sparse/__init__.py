# SPDX-License-Identifier: MIT
"""Sparse matrices: construction, conversion, arithmetic and sparse linear algebra.

`SparseMatrix` stores a two-dimensional matrix in CSR or CSC form (its `format`) and is never
converted to or from a dense array implicitly: use `from_dense` and `to_dense`. Results do not
depend on the thread count.
"""

from pystat import _core
from pystat.sparse import results
from pystat.sparse._expm import expm_multiply, one_norm_estimate
from pystat.sparse._operator import LinearOperator

_impl = _core.sparse

SparseMatrix = _impl.SparseMatrix
from_coordinates = _impl.from_coordinates
from_components = _impl.from_components
from_dense = _impl.from_dense
to_dense = _impl.to_dense
coordinates = _impl.coordinates
from_diagonals = _impl.from_diagonals
random = _impl.random
drop_zeros = _impl.drop_zeros
Factor = _impl.Factor
factorize = _impl.factorize
incomplete_factorize = _impl.incomplete_factorize
refactorize = _impl.refactorize
factor_solve = _impl.factor_solve
factor_logdet = _impl.factor_logdet
iterative_solve = _impl.iterative_solve
iterative_least_squares = _impl.iterative_least_squares

__all__ = [
    "Factor",
    "LinearOperator",
    "SparseMatrix",
    "coordinates",
    "drop_zeros",
    "expm_multiply",
    "factor_logdet",
    "factor_solve",
    "factorize",
    "from_components",
    "from_coordinates",
    "from_dense",
    "from_diagonals",
    "incomplete_factorize",
    "iterative_least_squares",
    "iterative_solve",
    "one_norm_estimate",
    "random",
    "refactorize",
    "results",
    "to_dense",
]
