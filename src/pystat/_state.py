# SPDX-License-Identifier: MIT
"""Reconstructors of the state protocol, importable by name so that pickle can refer to them."""

from pystat import _core


def array_from_bytes(payload, dtype, shape):
    return _core._array_from_bytes(payload, dtype, shape)


def array_from_strings(items, shape):
    return _core._array_from_strings(items, shape)
