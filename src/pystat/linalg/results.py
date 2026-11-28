# SPDX-License-Identifier: MIT
"""Named-tuple results of pystat.linalg; fields unpack in the documented order."""

from typing import NamedTuple

from pystat import _core


class LU(NamedTuple):
    """a[perm] = l @ u: l unit lower trapezoidal, u upper trapezoidal, perm an int64 array."""

    l: _core.ndarray  # noqa: E741
    u: _core.ndarray
    perm: _core.ndarray


class LUPacked(NamedTuple):
    """Both LU factors in one array (l below the diagonal, unit diagonal implied), for lu_solve."""

    lu: _core.ndarray
    perm: _core.ndarray


class LogDet(NamedTuple):
    """det(a) = sign * exp(logabsdet); sign is 0 and logabsdet -inf for a singular matrix."""

    sign: object
    logabsdet: object


class CholeskyPivoted(NamedTuple):
    """a[perm][:, perm] = c @ c^H, with the columns of c from `rank` on zero."""

    c: _core.ndarray
    perm: _core.ndarray
    rank: object


__all__ = ["LU", "CholeskyPivoted", "LUPacked", "LogDet"]
