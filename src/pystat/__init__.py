# SPDX-License-Identifier: MIT
"""Numerical computing and statistics, implemented in C++."""

from pystat._loader import load_core as _load_core

_core = _load_core()

__version__ = "0.0.1"

__all__: list[str] = []
