# SPDX-License-Identifier: MIT
"""Named-tuple results of pystat.linalg; fields unpack in the documented order."""

from typing import NamedTuple

from pystat import _core


class LU(NamedTuple):
    """a[permutation] = l @ u: l unit lower trapezoidal, u upper trapezoidal, permutation an
    int64 array."""

    l: _core.ndarray  # noqa: E741
    u: _core.ndarray
    permutation: _core.ndarray


class LUPacked(NamedTuple):
    """Both LU factors in one array (l below the diagonal, unit diagonal implied), for lu_solve."""

    lu: _core.ndarray
    permutation: _core.ndarray


class LogDet(NamedTuple):
    """det(a) = sign * exp(log_abs_det); sign is 0 and log_abs_det -inf for a singular matrix."""

    sign: object
    log_abs_det: object


class CholeskyPivoted(NamedTuple):
    """a[permutation][:, permutation] = c @ c^H, with the columns of c from `rank` on zero."""

    c: _core.ndarray
    permutation: _core.ndarray
    rank: object


class QR(NamedTuple):
    """a = q @ r: q with orthonormal columns, r upper trapezoidal."""

    q: _core.ndarray
    r: _core.ndarray


class QRPivoted(NamedTuple):
    """a[:, permutation] = q @ r, with |r[i, i]| non-increasing (rank-revealing)."""

    q: _core.ndarray
    r: _core.ndarray
    permutation: _core.ndarray


class RPivoted(NamedTuple):
    """The r factor and the column permutation of a pivoted QR (mode="r")."""

    r: _core.ndarray
    permutation: _core.ndarray


class SVD(NamedTuple):
    """a = u @ diag(s) @ vh, s descending; each column of u has its largest entry real positive."""

    u: _core.ndarray
    s: _core.ndarray
    vh: _core.ndarray


class Eig(NamedTuple):
    """a @ v[:, j] = w[j] * v[:, j]; the largest entry of each column of v is real positive."""

    w: _core.ndarray
    v: _core.ndarray


class Hessenberg(NamedTuple):
    """a = q @ h @ q^H with h upper Hessenberg."""

    h: _core.ndarray
    q: _core.ndarray


class Schur(NamedTuple):
    """a = z @ t @ z^H; the first `count` eigenvalues are the selected ones."""

    t: _core.ndarray
    z: _core.ndarray
    count: object


class QZ(NamedTuple):
    """a = q @ aa @ z^H and b = q @ bb @ z^H; the first `count` eigenvalues are selected."""

    aa: _core.ndarray
    bb: _core.ndarray
    q: _core.ndarray
    z: _core.ndarray
    count: object


class Polar(NamedTuple):
    """a = u @ p (right) or p @ u (left), u with orthonormal columns or rows, p semidefinite."""

    u: _core.ndarray
    p: _core.ndarray


class LDL(NamedTuple):
    """a[permutation][:, permutation] = l @ d @ l^H: l unit lower triangular, d with 1 x 1 and
    2 x 2 blocks."""

    l: _core.ndarray  # noqa: E741
    d: _core.ndarray
    permutation: _core.ndarray


class LeastSquares(NamedTuple):
    """The minimum-norm least-squares solution and the effective rank of a."""

    x: _core.ndarray
    rank: object


class PartialEig(NamedTuple):
    """k eigenvalues w and eigenvectors (columns of v), and whether all of them converged."""

    w: _core.ndarray
    v: _core.ndarray
    converged: object


class PartialSVD(NamedTuple):
    """The k largest singular triplets, a ~ u @ diag(s) @ vh, and whether they converged."""

    u: _core.ndarray
    s: _core.ndarray
    vh: _core.ndarray
    converged: object


__all__ = [
    "QZ",
    "LU",
    "QR",
    "SVD",
    "CholeskyPivoted",
    "Eig",
    "Hessenberg",
    "LDL",
    "LUPacked",
    "LeastSquares",
    "PartialEig",
    "PartialSVD",
    "LogDet",
    "Polar",
    "QRPivoted",
    "RPivoted",
    "Schur",
]
