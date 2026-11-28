# SPDX-License-Identifier: MIT
"""Numerical computing and statistics, implemented in C++."""

from pystat._loader import load_core as _load_core

_core = _load_core()

import math as _math  # noqa: E402

from pystat import (  # noqa: E402  (submodules after the core is loaded)
    fft,
    linalg,
    random,
    sparse,
    special,
    strings,
    tqdm,
    warnings,
)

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
einsum = _core.einsum
sort = _core.sort
argsort = _core.argsort
lexical_argsort = _core.lexical_argsort
partition = _core.partition
argpartition = _core.argpartition
searchsorted = _core.searchsorted
unique = _core.unique
isin = _core.isin
set_union = _core.set_union
set_intersection = _core.set_intersection
set_difference = _core.set_difference
hash_values = _core.hash_values
bincount = _core.bincount
histogram = _core.histogram
quantile = _core.quantile
median = _core.median
isclose = _core.isclose
allclose = _core.allclose
stack = _core.stack
split = _core.split
flip = _core.flip
roll = _core.roll
tile = _core.tile
repeat = _core.repeat
pad = _core.pad
where = _core.where
clip = _core.clip
nonzero = _core.nonzero
take_along_axis = _core.take_along_axis
transpose = _core.transpose
move_axis = _core.move_axis
broadcast_to = _core.broadcast_to
broadcast_shapes = _core.broadcast_shapes
diag = _core.diag
diagonal = _core.diagonal
tril = _core.tril
triu = _core.triu
triu_indices = _core.triu_indices
meshgrid = _core.meshgrid
unravel_index = _core.unravel_index
ravel_index = _core.ravel_index
shares_memory = _core.shares_memory
result_dtype = _core.result_dtype
sum = _core.sum  # noqa: A001
prod = _core.prod
min = _core.min  # noqa: A001
max = _core.max  # noqa: A001
argmin = _core.argmin
argmax = _core.argmax
any = _core.any  # noqa: A001
all = _core.all  # noqa: A001
mean = _core.mean
var = _core.var
std = _core.std
log_sum_exp = _core.log_sum_exp
cumsum = _core.cumsum
cumprod = _core.cumprod
cummax = _core.cummax
cummin = _core.cummin
softmax = _core.softmax
log_softmax = _core.log_softmax
concat = _core.concat
diff = _core.diff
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
    "all",
    "allclose",
    "angle",
    "any",
    "arange",
    "argmax",
    "argmin",
    "argpartition",
    "argsort",
    "array",
    "asarray",
    "asin",
    "asinh",
    "atan",
    "atan2",
    "atanh",
    "bincount",
    "bit_count",
    "bool",
    "broadcast_shapes",
    "broadcast_to",
    "cbrt",
    "ceil",
    "clip",
    "complex128",
    "complex64",
    "concat",
    "conj",
    "copysign",
    "cos",
    "cosh",
    "cummax",
    "cummin",
    "cumprod",
    "cumsum",
    "diag",
    "diagonal",
    "diff",
    "e",
    "einsum",
    "exp",
    "expm1",
    "eye",
    "fft",
    "flip",
    "float32",
    "float64",
    "floor",
    "full",
    "get_num_threads",
    "hash_values",
    "histogram",
    "hypot",
    "imag",
    "inf",
    "int32",
    "int64",
    "isclose",
    "isfinite",
    "isin",
    "isinf",
    "isnan",
    "linalg",
    "linspace",
    "log",
    "log10",
    "log1p",
    "log2",
    "lexical_argsort",
    "log_softmax",
    "log_sum_exp",
    "max",
    "maximum",
    "mean",
    "median",
    "meshgrid",
    "min",
    "minimum",
    "move_axis",
    "nan",
    "ndarray",
    "nextafter",
    "nonzero",
    "pad",
    "partition",
    "pi",
    "prod",
    "quantile",
    "ravel_index",
    "real",
    "repeat",
    "result_dtype",
    "rint",
    "roll",
    "searchsorted",
    "set_difference",
    "set_intersection",
    "set_num_threads",
    "set_print_options",
    "set_union",
    "shares_memory",
    "sign",
    "sin",
    "sinh",
    "softmax",
    "sort",
    "split",
    "sqrt",
    "stack",
    "std",
    "string",
    "random",
    "sparse",
    "special",
    "strings",
    "sum",
    "take_along_axis",
    "tan",
    "tanh",
    "tile",
    "tqdm",
    "transpose",
    "tril",
    "triu",
    "triu_indices",
    "trunc",
    "uint8",
    "unique",
    "unravel_index",
    "var",
    "warnings",
    "where",
    "zeros",
]
