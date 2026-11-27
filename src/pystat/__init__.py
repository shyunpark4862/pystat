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
exp = _core.exp
expm1 = _core.expm1
log = _core.log
log1p = _core.log1p
log2 = _core.log2
log10 = _core.log10
sqrt = _core.sqrt
cbrt = _core.cbrt
sin = _core.sin
cos = _core.cos
tan = _core.tan
asin = _core.asin
acos = _core.acos
atan = _core.atan
sinh = _core.sinh
cosh = _core.cosh
tanh = _core.tanh
asinh = _core.asinh
acosh = _core.acosh
atanh = _core.atanh
floor = _core.floor
ceil = _core.ceil
trunc = _core.trunc
rint = _core.rint
sign = _core.sign
isnan = _core.isnan
isinf = _core.isinf
isfinite = _core.isfinite
real = _core.real
imag = _core.imag
conj = _core.conj
angle = _core.angle
bit_count = _core.bit_count
atan2 = _core.atan2
hypot = _core.hypot
copysign = _core.copysign
nextafter = _core.nextafter
maximum = _core.maximum
minimum = _core.minimum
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
    "LinAlgError",
    "acos",
    "acosh",
    "angle",
    "arange",
    "array",
    "asarray",
    "asin",
    "asinh",
    "atan",
    "atan2",
    "atanh",
    "bit_count",
    "bool",
    "cbrt",
    "ceil",
    "complex128",
    "complex64",
    "conj",
    "copysign",
    "cos",
    "cosh",
    "e",
    "exp",
    "expm1",
    "eye",
    "float32",
    "float64",
    "floor",
    "full",
    "get_num_threads",
    "hypot",
    "imag",
    "inf",
    "int32",
    "int64",
    "isfinite",
    "isinf",
    "isnan",
    "linspace",
    "log",
    "log10",
    "log1p",
    "log2",
    "maximum",
    "minimum",
    "nan",
    "ndarray",
    "nextafter",
    "pi",
    "real",
    "rint",
    "set_num_threads",
    "set_print_options",
    "sign",
    "sin",
    "sinh",
    "sqrt",
    "string",
    "tan",
    "tanh",
    "tqdm",
    "trunc",
    "uint8",
    "warnings",
    "zeros",
]
