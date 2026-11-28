# SPDX-License-Identifier: MIT
"""Result types of pystat.sparse."""

from typing import NamedTuple

from pystat import _core


class IterativeResult(NamedTuple):
    """The last iterate of an iterative method and how it ended."""

    x: _core.ndarray
    converged: bool
    iterations: int
    residual_norm: float


__all__ = ["IterativeResult"]
