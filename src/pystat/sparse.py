# SPDX-License-Identifier: MIT
"""Sparse matrices: construction, conversion, arithmetic and sparse linear algebra.

`SparseMatrix` stores a two-dimensional matrix in CSR or CSC form (its `format`) and is never
converted to or from a dense array implicitly: use `from_dense` and `to_dense`. Results do not
depend on the thread count.
"""

from pystat import _core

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

__all__ = [
    "SparseMatrix",
    "coordinates",
    "drop_zeros",
    "from_components",
    "from_coordinates",
    "from_dense",
    "from_diagonals",
    "random",
    "to_dense",
]
