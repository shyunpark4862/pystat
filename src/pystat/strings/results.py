# SPDX-License-Identifier: MIT
"""Named-tuple results of pystat.strings; fields unpack in the documented order."""

from typing import NamedTuple

from pystat import _core


class Split(NamedTuple):
    """The parts of every string: the parts of string i are values[offsets[i]:offsets[i + 1]]."""

    values: _core.ndarray
    offsets: _core.ndarray


__all__ = ["Split"]
