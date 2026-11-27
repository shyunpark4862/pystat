# SPDX-License-Identifier: MIT
"""Numerical computing and statistics, implemented in C++."""

from pystat._loader import load_core as _load_core

_core = _load_core()

import math as _math  # noqa: E402

from pystat import tqdm, warnings  # noqa: E402  (submodules after the core is loaded)

DType = _core.DType
ndarray = _core.ndarray
array = _core.array
asarray = _core.asarray
zeros = _core.zeros
full = _core.full
arange = _core.arange
linspace = _core.linspace
eye = _core.eye
set_print_options = _core.set_print_options
pi = _math.pi
e = _math.e
inf = _math.inf
nan = _math.nan
LinAlgError = _core.LinAlgError
set_num_threads = _core.set_num_threads
get_num_threads = _core.get_num_threads
# The dtype objects. `bool` shadows the built-in inside this module only.
bool = _core.bool  # noqa: A001
uint8 = _core.uint8
int32 = _core.int32
int64 = _core.int64
float32 = _core.float32
float64 = _core.float64
complex64 = _core.complex64
complex128 = _core.complex128
string = _core.string

__version__ = "0.0.1"

__all__ = [
    "DType",
    "arange",
    "array",
    "asarray",
    "e",
    "eye",
    "full",
    "inf",
    "linspace",
    "nan",
    "ndarray",
    "pi",
    "set_print_options",
    "zeros",
    "LinAlgError",
    "bool",
    "complex128",
    "complex64",
    "float32",
    "float64",
    "get_num_threads",
    "int32",
    "int64",
    "set_num_threads",
    "string",
    "tqdm",
    "uint8",
    "warnings",
]
