# SPDX-License-Identifier: MIT
"""Result types of pystat.sparse."""

from typing import NamedTuple

from pystat import _core


class Coordinates(NamedTuple):
    """The stored entries in storage order: entry k is values[k] at (rows[k], cols[k])."""

    rows: _core.ndarray
    cols: _core.ndarray
    values: _core.ndarray


class IterativeResult(NamedTuple):
    """The last iterate of an iterative method and how it ended."""

    x: _core.ndarray
    converged: bool
    iterations: int
    residual_norm: float


# The reusable state of a factorization (conventions section 7): read-only attributes, no
# methods; returned by factorize and incomplete_factorize.
Factor = _core.sparse.Factor

__all__ = ["Coordinates", "Factor", "IterativeResult"]
