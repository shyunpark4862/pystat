# SPDX-License-Identifier: MIT
"""Numerical computing and statistics, implemented in C++."""

from pystat._loader import load_core as _load_core

_core = _load_core()

from pystat import tqdm, warnings  # noqa: E402  (submodules after the core is loaded)

__version__ = "0.0.1"

__all__ = ["tqdm", "warnings"]
