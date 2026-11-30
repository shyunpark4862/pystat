# SPDX-License-Identifier: MIT
"""Benchmarks of the array core: creation, casts, element-wise functions and operators,
reductions, cumulative operations, sorting and sets, indexing, copies, products, quantiles and
histograms.

NumPy is the comparator throughout: it is the standard array library and, without numexpr, the
fastest widely used implementation of these operations. Sorting and distinct values add Polars,
whose multithreaded sort is faster than NumPy's at large sizes.
"""

import cmath
import math

import numpy as np
from benchkit import Case, own

import pystat as pyst

# Call overhead, in-cache throughput, and memory bandwidth (parallel above 2^17 elements).
SWEEP = [10, 10**4, 10**7]
SORT_SWEEP = [10, 10**4, 10**6]
NUMPY = "the standard array library; its loops are the fastest widely used ones without numexpr"
POLARS = "multithreaded sort and hashing of columns, faster than NumPy for large inputs"


def _scipy_special():
    # Imported on first use: most cases do not need it, and each case runs in a new process.
    import scipy.special

    return scipy.special


def _bind(function, *args, **kwargs):
    return lambda: function(*args, **kwargs)


def _rng():
    return np.random.default_rng(20261129)


def _numpy_case(name, sizes, setup, ours, theirs, reason=NUMPY):
    return Case(
        name=name,
        sizes=sizes,
        setup=setup,
        impls={"pystat": ours, "numpy": theirs},
        reasons={"numpy": reason},
    )


class _DLPackOnly:
    """A producer that offers only DLPack, so that importers cannot take the buffer protocol."""

    def __init__(self, array):
        self._array = array

    def __dlpack__(self, **kwargs):
        return self._array.__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return self._array.__dlpack_device__()


# Element-wise functions -------------------------------------------------------------------------

# Inputs inside each function's real domain, so that no lane takes a nan path.
_DOMAINS = {
    "exp": (-5.0, 5.0),
    "expm1": (-1.0, 1.0),
    "log": (0.01, 100.0),
    "log1p": (-0.5, 10.0),
    "log2": (0.01, 100.0),
    "sqrt": (0.0, 100.0),
    "cbrt": (-100.0, 100.0),
    "sin": (-10.0, 10.0),
    "cos": (-10.0, 10.0),
    "tan": (-1.5, 1.5),
    "asin": (-1.0, 1.0),
    "acos": (-1.0, 1.0),
    "atan": (-10.0, 10.0),
    "sinh": (-5.0, 5.0),
    "tanh": (-5.0, 5.0),
    "asinh": (-10.0, 10.0),
    "acosh": (1.0, 10.0),
    "atanh": (-0.99, 0.99),
    "floor": (-100.0, 100.0),
    "isnan": (-1.0, 1.0),
    "abs": (-1.0, 1.0),
}
_NUMPY_NAMES = {
    "asin": "arcsin",
    "acos": "arccos",
    "atan": "arctan",
    "asinh": "arcsinh",
    "acosh": "arccosh",
    "atanh": "arctanh",
    "atan2": "arctan2",
}
_FLOAT64_UNARY = list(_DOMAINS)
_FLOAT32_UNARY = ["exp", "log", "sqrt", "sin", "cos", "tanh", "atan", "abs"]
_COMPLEX_UNARY = [
    "exp",
    "log",
    "sqrt",
    "sin",
    "cos",
    "tanh",
    "asin",
    "acos",
    "atan",
    "asinh",
    "acosh",
    "atanh",
    "abs",
    "angle",
]
_COMPLEX64_UNARY = ["exp", "log", "sqrt", "sin", "asin", "acos", "acosh", "abs"]


def _functions(name):
    if name == "abs":
        return abs, np.abs
    return getattr(pyst, name), getattr(np, _NUMPY_NAMES.get(name, name))


def _real_input(name, dtype):
    low, high = _DOMAINS.get(name, (-1.0, 1.0))

    def setup(n):
        a = _rng().uniform(low, high, n).astype(dtype)
        return a, own(a)

    return setup


def _complex_input(dtype):
    def setup(n):
        g = _rng()
        a = (g.uniform(-2.0, 2.0, n) + 1j * g.uniform(-2.0, 2.0, n)).astype(dtype)
        return a, own(a)

    return setup


def _unary_case(name, dtype, setup):
    ours, theirs = _functions(name)
    return _numpy_case(
        f"{name} {dtype}",
        SWEEP,
        setup,
        lambda d: lambda: ours(d[1]),
        lambda d: lambda: theirs(d[0]),
    )


_BINARY = {
    "+": lambda x, y: x + y,
    "-": lambda x, y: x - y,
    "*": lambda x, y: x * y,
    "/": lambda x, y: x / y,
    "**": lambda x, y: x**y,
    "//": lambda x, y: x // y,
    "%": lambda x, y: x % y,
    "<": lambda x, y: x < y,
    "==": lambda x, y: x == y,
    "&": lambda x, y: x & y,
}
_BINARY_FUNCTIONS = ["maximum", "minimum", "atan2", "hypot", "copysign"]


def _binary_input(dtype, other=None, positive=False):
    def setup(n):
        g = _rng()
        if np.dtype(dtype).kind == "c":
            a = (g.uniform(0.5, 2.0, n) + 1j * g.uniform(-1.0, 1.0, n)).astype(dtype)
            b = (g.uniform(0.5, 2.0, n) + 1j * g.uniform(-1.0, 1.0, n)).astype(dtype)
        elif np.dtype(dtype).kind == "b":
            a = g.random(n) < 0.5
            b = g.random(n) < 0.5
        elif np.dtype(dtype).kind in "iu":
            a = g.integers(1, 100, n).astype(dtype)
            b = g.integers(1, 100, n).astype(other or dtype)
        else:
            low = 0.5 if positive else -2.0
            a = g.uniform(low, 2.0, n).astype(dtype)
            b = g.uniform(0.5, 2.0, n).astype(other or dtype)
        return a, b, own(a), own(b)

    return setup


def _binary_case(label, ours, theirs, setup):
    return _numpy_case(
        label,
        SWEEP,
        setup,
        lambda d: lambda: ours(d[2], d[3]),
        lambda d: lambda: theirs(d[0], d[1]),
    )


def _elementwise_cases():
    result = []
    for name in _FLOAT64_UNARY:
        result.append(_unary_case(name, "float64", _real_input(name, "float64")))
    for name in _FLOAT32_UNARY:
        result.append(_unary_case(name, "float32", _real_input(name, "float32")))
    for name in _COMPLEX_UNARY:
        result.append(_unary_case(name, "complex128", _complex_input("complex128")))
    for name in _COMPLEX64_UNARY:
        result.append(_unary_case(name, "complex64", _complex_input("complex64")))

    plan = [
        ("float64", ["+", "*", "/", "**", "//", "%", "<", "=="], True),
        ("float32", ["+", "*", "/", "<"], True),
        ("int32", ["+", "*", "//", "%", "<"], False),
        ("int64", ["+", "//"], False),
        ("uint8", ["+"], False),
        ("complex128", ["+", "*", "/", "**", "=="], False),
        ("complex64", ["+", "*"], False),
        ("bool", ["&"], False),
    ]
    for dtype, operators, positive in plan:
        for op in operators:
            f = _BINARY[op]
            result.append(_binary_case(f"{op} {dtype}", f, f, _binary_input(dtype, None, positive)))
    for name in _BINARY_FUNCTIONS:
        ours = getattr(pyst, name)
        theirs = getattr(np, _NUMPY_NAMES.get(name, name))
        result.append(_binary_case(f"{name} float64", ours, theirs, _binary_input("float64")))
    add = _BINARY["+"]
    result.append(_binary_case("+ float64 int32", add, add, _binary_input("float64", "int32")))
    result.append(_binary_case("+ float32 float64", add, add, _binary_input("float32", "float64")))

    def scalar_setup(n):
        a = _rng().uniform(-2.0, 2.0, n)
        return a, own(a)

    result.append(
        _numpy_case(
            "* float64 by scalar",
            SWEEP,
            scalar_setup,
            lambda d: lambda: d[1] * 1.5,
            lambda d: lambda: d[0] * 1.5,
        )
    )
    result.append(
        _numpy_case(
            "+= float64",
            SWEEP,
            _binary_input("float64"),
            lambda d: lambda: d[2].__iadd__(d[3]),
            lambda d: lambda: d[0].__iadd__(d[1]),
        )
    )
    result.append(
        _numpy_case(
            "where float64",
            SWEEP,
            _binary_input("float64"),
            lambda d: lambda: pyst.where(d[2] < d[3], d[2], d[3]),
            lambda d: lambda: np.where(d[0] < d[1], d[0], d[1]),
        )
    )
    result.append(
        _numpy_case(
            "clip float64",
            SWEEP,
            scalar_setup,
            lambda d: lambda: pyst.clip(d[1], low=-1.0, high=1.0),
            lambda d: lambda: np.clip(d[0], -1.0, 1.0),
        )
    )

    def close(n):
        g = _rng()
        a = g.uniform(0.0, 1.0, n)
        # Close under both libraries' default tolerances, so that allclose scans every pair.
        b = a * (1.0 + g.uniform(-1e-12, 1e-12, n))
        return a, b, own(a), own(b), np.empty(n, dtype=bool), pyst.zeros((n,), dtype=pyst.bool)

    result.append(
        _numpy_case(
            "isclose float64",
            SWEEP,
            close,
            lambda d: lambda: pyst.isclose(d[2], d[3]),
            lambda d: lambda: np.isclose(d[0], d[1]),
        )
    )
    result.append(
        _numpy_case(
            "isclose float64 out",
            SWEEP,
            close,
            lambda d: lambda: pyst.isclose(d[2], d[3], out=d[5]),
            lambda d: (
                lambda: np.less_equal(np.abs(d[0] - d[1]), 1e-8 + 1e-5 * np.abs(d[1]), out=d[4])
            ),
            "NumPy's isclose has no out=; its formula written with out= on the last step",
        )
    )
    result.append(
        _numpy_case(
            "allclose float64",
            SWEEP,
            close,
            lambda d: lambda: pyst.allclose(d[2], d[3]),
            lambda d: lambda: np.allclose(d[0], d[1]),
        )
    )

    def where_out(n):
        d = _binary_input("float64")(n)
        return (*d, np.empty(n), pyst.zeros((n,)))

    result.append(
        _numpy_case(
            "where float64 out",
            SWEEP,
            where_out,
            lambda d: lambda: pyst.where(d[2] < d[3], d[2], d[3], out=d[-1]),
            lambda d: lambda: np.copyto(d[-2], np.where(d[0] < d[1], d[0], d[1])),
            "NumPy's where has no out=; its result copied into the given array",
        )
    )
    return result


def _scalar_cases():
    pairs = [
        ("sqrt", lambda: pyst.sqrt(2.0), lambda: math.sqrt(2.0), "math"),
        ("exp", lambda: pyst.exp(0.5), lambda: math.exp(0.5), "math"),
        ("sin", lambda: pyst.sin(0.5), lambda: math.sin(0.5), "math"),
        ("atan2", lambda: pyst.atan2(0.5, 2.0), lambda: math.atan2(0.5, 2.0), "math"),
        ("exp complex", lambda: pyst.exp(0.5 + 1j), lambda: cmath.exp(0.5 + 1j), "cmath"),
    ]
    result = []
    for name, ours, theirs, module in pairs:
        result.append(
            Case(
                name=f"scalar {name}",
                sizes=[1],
                setup=lambda n: None,
                impls={"pystat": lambda d, f=ours: f, module: lambda d, f=theirs: f},
                reasons={module: "the interpreter's built-in scalar function, the overhead target"},
            )
        )
    return result


# Creation and casts ------------------------------------------------------------------------------


def _creation_cases():
    def side(n):
        return max(2, round(math.sqrt(n)))

    def floats(n):
        return _rng().uniform(-1.0, 1.0, n).tolist()

    def foreign(n):
        a = np.ones(n)
        return a, own(a)

    return [
        _numpy_case(
            "zeros",
            SWEEP,
            lambda n: n,
            lambda n: lambda: pyst.zeros(n),
            lambda n: lambda: np.zeros(n),
        ),
        _numpy_case(
            "full",
            SWEEP,
            lambda n: n,
            lambda n: lambda: pyst.full(n, 1.5),
            lambda n: lambda: np.full(n, 1.5),
        ),
        _numpy_case(
            "arange",
            SWEEP,
            lambda n: n,
            lambda n: lambda: pyst.arange(0, n),
            lambda n: lambda: np.arange(n),
        ),
        _numpy_case(
            "linspace",
            SWEEP,
            lambda n: n,
            lambda n: lambda: pyst.linspace(0.0, 1.0, n),
            lambda n: lambda: np.linspace(0.0, 1.0, n),
        ),
        _numpy_case(
            "eye",
            SWEEP,
            side,
            lambda n: lambda: pyst.eye(n),
            lambda n: lambda: np.eye(n),
        ),
        _numpy_case(
            "array from list",
            [10, 10**3, 10**5, 10**6],
            floats,
            lambda d: lambda: pyst.array(d),
            lambda d: lambda: np.array(d),
        ),
        _numpy_case(
            "asarray foreign buffer",
            [10, 10**7],
            foreign,
            lambda d: lambda: pyst.asarray(d[0]),
            lambda d: lambda: np.asarray(d[1]),
            "NumPy wrapping a foreign (pystat) buffer without a copy, the same operation",
        ),
        _numpy_case(
            "asarray from DLPack",
            [10, 10**7],
            lambda n: _DLPackOnly(np.ones(n)),
            lambda d: lambda: pyst.asarray(d),
            lambda d: lambda: np.from_dlpack(d),
            "NumPy importing the same DLPack producer without a copy",
        ),
        _numpy_case(
            "to_numpy",
            [10, 10**7],
            lambda n: own(np.ones(n)),
            lambda d: lambda: d.to_numpy(),
            lambda d: lambda: np.asarray(d),
            "the zero-copy export path NumPy itself offers through the buffer protocol",
        ),
    ]


def _cast_cases():
    plan = [
        ("float64", "float32"),
        ("float64", "int32"),
        ("float64", "int64"),
        ("float64", "complex128"),
        ("float32", "float64"),
        ("int32", "float64"),
        ("int64", "int32"),
        ("uint8", "float32"),
        ("bool", "float64"),
    ]
    result = []
    for source, target in plan:

        def setup(n, source=source):
            g = _rng()
            if source == "bool":
                a = g.random(n) < 0.5
            elif source in ("uint8", "int32", "int64"):
                a = g.integers(0, 100, n).astype(source)
            else:
                a = g.uniform(-1000.0, 1000.0, n).astype(source)
            return a, own(a)

        result.append(
            _numpy_case(
                f"astype {source} to {target}",
                SWEEP,
                setup,
                lambda d, t=target: lambda: d[1].astype(t),
                lambda d, t=target: lambda: d[0].astype(t),
            )
        )
    return result


# Reductions and cumulative operations ----------------------------------------------------------


def _matrix(dtype="float64"):
    def setup(n):
        r = max(2, round(math.sqrt(n)))
        g = _rng()
        if dtype == "bool":
            a = g.random((r, r)) < 0.001
        elif dtype in ("int32", "int64"):
            a = g.integers(0, 100, (r, r)).astype(dtype)
        else:
            a = g.uniform(-1.0, 1.0, (r, r)).astype(dtype)
        return a, own(a)

    return setup


def _vector(dtype="float64"):
    def setup(n):
        g = _rng()
        if dtype in ("int32", "int64"):
            a = g.integers(0, 100, n).astype(dtype)
        else:
            a = g.uniform(-1.0, 1.0, n).astype(dtype)
        return a, own(a)

    return setup


def _reduction_cases():
    result = []
    plan = [
        ("sum", "sum", "float64", [None, 0, 1]),
        ("mean", "mean", "float64", [None, 0, 1]),
        ("var", "var", "float64", [None, 0, 1]),
        ("std", "std", "float64", [None]),
        ("max", "max", "float64", [None, 0, 1]),
        ("min", "min", "float64", [None]),
        ("argmax", "argmax", "float64", [None, 0, 1]),
        ("prod", "prod", "float64", [None]),
        ("sum", "sum", "float32", [None, 0]),
        ("sum", "sum", "int32", [None, 0]),
        ("max", "max", "int64", [None]),
        ("any", "any", "bool", [None, 0]),
        ("all", "all", "bool", [None]),
    ]
    for ours_name, theirs_name, dtype, axes in plan:
        ours = getattr(pyst, ours_name)
        theirs = getattr(np, theirs_name)
        for axis in axes:
            if axis is None:
                setup = _vector(dtype) if dtype != "bool" else _matrix(dtype)
                label = f"{ours_name} {dtype}"
            else:
                setup = _matrix(dtype)
                label = f"{ours_name} {dtype} axis {axis}"
            result.append(
                _numpy_case(
                    label,
                    SWEEP,
                    setup,
                    lambda d, f=ours, a=axis: lambda: f(d[1], axis=a),
                    lambda d, f=theirs, a=axis: lambda: f(d[0], axis=a),
                )
            )
    for axis in (None, 1):
        result.append(
            Case(
                name="log_sum_exp float64" + ("" if axis is None else f" axis {axis}"),
                sizes=SWEEP,
                setup=_vector() if axis is None else _matrix(),
                impls={
                    "pystat": lambda d, a=axis: lambda: pyst.log_sum_exp(d[1], axis=a),
                    "scipy": lambda d, a=axis: _bind(_scipy_special().logsumexp, d[0], axis=a),
                },
                reasons={"scipy": "scipy.special.logsumexp is the standard implementation"},
            )
        )
    result.append(
        Case(
            name="softmax float64 axis 1",
            sizes=SWEEP,
            setup=_matrix(),
            impls={
                "pystat": lambda d: lambda: pyst.softmax(d[1], axis=1),
                "scipy": lambda d: _bind(_scipy_special().softmax, d[0], axis=1),
            },
            reasons={"scipy": "scipy.special.softmax is the standard implementation"},
        )
    )
    return result


def _cumulative_cases():
    plan = [
        ("cumsum", np.cumsum, "float64", -1),
        ("cumsum", np.cumsum, "float64", 0),
        ("cumsum", np.cumsum, "int64", -1),
        ("cumprod", np.cumprod, "float64", -1),
        ("cummax", np.maximum.accumulate, "float64", -1),
        ("cummin", np.minimum.accumulate, "float64", 0),
    ]
    result = []
    for name, theirs, dtype, axis in plan:
        ours = getattr(pyst, name)
        setup = _vector(dtype) if axis == -1 else _matrix(dtype)
        label = f"{name} {dtype}" + ("" if axis == -1 else f" axis {axis}")
        result.append(
            _numpy_case(
                label,
                SWEEP,
                setup,
                lambda d, f=ours, a=axis: lambda: f(d[1], axis=a),
                lambda d, f=theirs, a=axis: lambda: f(d[0], axis=a),
            )
        )
    result.append(
        _numpy_case(
            "diff float64",
            SWEEP,
            _vector(),
            lambda d: lambda: pyst.diff(d[1]),
            lambda d: lambda: np.diff(d[0]),
        )
    )
    return result


# Sorting, searching and sets --------------------------------------------------------------------


def _with_polars(setup):
    def wrapped(n):
        import polars

        data = setup(n)
        return (*data, polars.Series(data[0]))

    return wrapped


def _sorting_cases():
    result = []
    for dtype, sizes in [
        ("float64", SWEEP),
        ("float32", SORT_SWEEP),
        ("int32", SORT_SWEEP),
        ("int64", SORT_SWEEP),
    ]:
        result.append(
            Case(
                name=f"sort {dtype}",
                sizes=sizes,
                setup=_with_polars(_vector(dtype) if "int" not in dtype else _wide_ints(dtype)),
                impls={
                    "pystat": lambda d: lambda: pyst.sort(d[1]),
                    "numpy": lambda d: lambda: np.sort(d[0]),
                    "polars": lambda d: lambda: d[2].sort(),
                },
                reasons={"numpy": NUMPY, "polars": POLARS},
            )
        )
    result.append(
        _numpy_case(
            "sort float64 axis 0",
            SORT_SWEEP,
            _matrix(),
            lambda d: lambda: pyst.sort(d[1], axis=0),
            lambda d: lambda: np.sort(d[0], axis=0),
        )
    )
    result.append(
        _numpy_case(
            "sort float64 rows",
            SORT_SWEEP,
            _matrix(),
            lambda d: lambda: pyst.sort(d[1], axis=1),
            lambda d: lambda: np.sort(d[0], axis=1),
        )
    )
    result.append(
        Case(
            name="argsort float64 stable",
            sizes=SORT_SWEEP,
            setup=_with_polars(_vector()),
            impls={
                "pystat": lambda d: lambda: pyst.argsort(d[1]),
                "numpy": lambda d: lambda: np.argsort(d[0], kind="stable"),
                "polars": lambda d: lambda: d[2].arg_sort(),
            },
            reasons={
                "numpy": "NumPy's stable argsort, the same ordering guarantee",
                "polars": POLARS,
            },
        )
    )
    result.append(
        _numpy_case(
            "argsort float64 unstable",
            SORT_SWEEP,
            _vector(),
            lambda d: lambda: pyst.argsort(d[1], stable=False),
            lambda d: lambda: np.argsort(d[0]),
            "NumPy's default (introsort) argsort, the unstable counterpart",
        )
    )
    result.append(
        _numpy_case(
            "partition float64",
            SORT_SWEEP,
            _vector(),
            lambda d: lambda: pyst.partition(d[1], d[1].size // 2),
            lambda d: lambda: np.partition(d[0], d[0].size // 2),
        )
    )
    result.append(
        _numpy_case(
            "argpartition float64",
            SORT_SWEEP,
            _vector(),
            lambda d: lambda: pyst.argpartition(d[1], d[1].size // 2),
            lambda d: lambda: np.argpartition(d[0], d[0].size // 2),
        )
    )
    result.append(
        Case(
            name="unique int64",
            sizes=SORT_SWEEP,
            setup=_with_polars(_few_ints),
            impls={
                "pystat": lambda d: lambda: pyst.unique(d[1]),
                "numpy": lambda d: lambda: np.unique(d[0]),
                "polars": lambda d: lambda: d[2].unique().sort(),
            },
            reasons={"numpy": NUMPY, "polars": POLARS},
        )
    )
    result.append(
        _numpy_case(
            "unique float64",
            SORT_SWEEP,
            _vector(),
            lambda d: lambda: pyst.unique(d[1]),
            lambda d: lambda: np.unique(d[0]),
        )
    )
    result.append(
        _numpy_case(
            "unique int64 counts",
            SORT_SWEEP,
            _few_ints,
            lambda d: lambda: pyst.unique(d[1], return_counts=True),
            lambda d: lambda: np.unique(d[0], return_counts=True),
        )
    )

    def rows(n):
        # n rows of 3 small integers: about 10^3 distinct rows, so that ties decide the cost.
        a = _rng().integers(0, 10, (n, 3))
        return a, own(a)

    result.append(
        _numpy_case(
            "unique int64 axis 0",
            SORT_SWEEP,
            rows,
            lambda d: lambda: pyst.unique(d[1], axis=0, return_counts=True),
            lambda d: lambda: np.unique(d[0], axis=0, return_counts=True),
            "the standard implementation of distinct rows (a sort of the rows viewed as records)",
        )
    )

    def float_rows(n):
        a = _rng().integers(0, 10, (n, 3)).astype(np.float64) / 4.0
        return a, own(a)

    def string_rows(n):
        a = _rng().integers(0, 10, (n, 2)).astype(str).astype(object)
        return a.astype(str), pyst.array(a.tolist())

    result.append(
        _numpy_case(
            "unique float64 axis 0",
            SORT_SWEEP,
            float_rows,
            lambda d: lambda: pyst.unique(d[1], axis=0),
            lambda d: lambda: np.unique(d[0], axis=0),
            "the standard implementation of distinct rows (a sort of the rows viewed as records)",
        )
    )
    result.append(
        _numpy_case(
            "unique int64 axis 0 inverse",
            SORT_SWEEP,
            rows,
            lambda d: lambda: pyst.unique(d[1], axis=0, return_inverse=True),
            lambda d: lambda: np.unique(d[0], axis=0, return_inverse=True),
            "the standard implementation of distinct rows (a sort of the rows viewed as records)",
        )
    )
    result.append(
        _numpy_case(
            "unique string axis 0",
            SORT_SWEEP,
            string_rows,
            lambda d: lambda: pyst.unique(d[1], axis=0),
            lambda d: lambda: np.unique(d[0], axis=0),
            "the standard implementation of distinct rows, on fixed-width string records",
        )
    )
    result.append(
        Case(
            name="unique int64 first appearance",
            sizes=SORT_SWEEP,
            setup=_with_polars(_few_ints),
            impls={
                "pystat": lambda d: lambda: pyst.unique(d[1], order="first"),
                "polars": lambda d: lambda: d[2].unique(maintain_order=True),
            },
            reasons={"polars": "hash-based distinct values in order of appearance"},
        )
    )

    def sorted_values(n):
        g = _rng()
        a = np.sort(g.uniform(0.0, 1.0, n))
        v = g.uniform(0.0, 1.0, n)
        return a, v, own(a), own(v)

    result.append(
        _numpy_case(
            "searchsorted float64",
            SORT_SWEEP,
            sorted_values,
            lambda d: lambda: pyst.searchsorted(d[2], d[3]),
            lambda d: lambda: np.searchsorted(d[0], d[1]),
        )
    )

    def keys(n):
        g = _rng()
        a = g.integers(0, 100, n)
        b = g.uniform(0.0, 1.0, n)
        return a, b, own(a), own(b)

    result.append(
        _numpy_case(
            "lexical_argsort two keys",
            SORT_SWEEP,
            keys,
            lambda d: lambda: pyst.lexical_argsort((d[2], d[3])),
            lambda d: lambda: np.lexsort((d[1], d[0])),
        )
    )

    def two_sets(n):
        g = _rng()
        a = g.integers(0, 2 * n, n)
        b = g.integers(0, 2 * n, n)
        return a, b, own(a), own(b)

    result.append(
        _numpy_case(
            "isin int64",
            SORT_SWEEP,
            two_sets,
            lambda d: lambda: pyst.isin(d[2], d[3]),
            lambda d: lambda: np.isin(d[0], d[1]),
        )
    )
    result.append(
        _numpy_case(
            "set_intersection int64",
            SORT_SWEEP,
            two_sets,
            lambda d: lambda: pyst.set_intersection(d[2], d[3]),
            lambda d: lambda: np.intersect1d(d[0], d[1]),
        )
    )
    result.append(
        _numpy_case(
            "bincount",
            SWEEP,
            _few_ints,
            lambda d: lambda: pyst.bincount(d[1]),
            lambda d: lambda: np.bincount(d[0]),
        )
    )
    return result


def _wide_ints(dtype):
    def setup(n):
        info = np.iinfo(dtype)
        a = _rng().integers(info.min, info.max, n, dtype=dtype)
        return a, own(a)

    return setup


def _few_ints(n):
    a = _rng().integers(0, max(1, n // 10), n)
    return a, own(a)


# Indexing ---------------------------------------------------------------------------------------


def _indexing_cases():
    def gather(n):
        g = _rng()
        a = g.uniform(0.0, 1.0, n)
        i = g.integers(0, n, n)
        m = g.random(n) < 0.5
        return a, i, m, own(a), own(i), own(m)

    def rows(n):
        r = max(2, round(math.sqrt(n)))
        g = _rng()
        a = g.uniform(0.0, 1.0, (r, r))
        i = g.integers(0, r, r)
        return a, i, None, own(a), own(i), None

    return [
        _numpy_case(
            "element read",
            [10],
            gather,
            lambda d: lambda: d[3][3],
            lambda d: lambda: d[0][3],
        ),
        _numpy_case(
            "element write",
            [10],
            gather,
            lambda d: lambda: d[3].__setitem__(3, 0.5),
            lambda d: lambda: d[0].__setitem__(3, 0.5),
        ),
        _numpy_case(
            "slice view",
            [10],
            gather,
            lambda d: lambda: d[3][1:-1:2],
            lambda d: lambda: d[0][1:-1:2],
        ),
        _numpy_case(
            "gather int64 indices",
            SWEEP,
            gather,
            lambda d: lambda: d[3][d[4]],
            lambda d: lambda: d[0][d[1]],
        ),
        _numpy_case(
            "scatter int64 indices",
            SWEEP,
            gather,
            lambda d: lambda: d[3].__setitem__(d[4], 0.5),
            lambda d: lambda: d[0].__setitem__(d[1], 0.5),
        ),
        _numpy_case(
            "mask select",
            SWEEP,
            gather,
            lambda d: lambda: d[3][d[5]],
            lambda d: lambda: d[0][d[2]],
        ),
        _numpy_case(
            "mask assign",
            SWEEP,
            gather,
            lambda d: lambda: d[3].__setitem__(d[5], 0.5),
            lambda d: lambda: d[0].__setitem__(d[2], 0.5),
        ),
        _numpy_case(
            "gather rows",
            SWEEP,
            rows,
            lambda d: lambda: d[3][d[4]],
            lambda d: lambda: d[0][d[1]],
        ),
        _numpy_case(
            "take_along_axis rows",
            SWEEP,
            lambda n: _take_setup(n),
            lambda d: lambda: pyst.take_along_axis(d[2], d[3], axis=1),
            lambda d: lambda: np.take_along_axis(d[0], d[1], axis=1),
        ),
        _numpy_case(
            "nonzero",
            SWEEP,
            gather,
            lambda d: lambda: pyst.nonzero(d[5]),
            lambda d: lambda: np.nonzero(d[2]),
        ),
    ]


def _take_setup(n):
    r = max(2, round(math.sqrt(n)))
    g = _rng()
    a = g.uniform(0.0, 1.0, (r, r))
    i = np.argsort(a, axis=1)
    return a, i, own(a), own(i)


# Copies -----------------------------------------------------------------------------------------


def _copy_cases():
    def pair(n):
        g = _rng()
        h = max(1, n // 2)
        a = g.uniform(0.0, 1.0, h)
        b = g.uniform(0.0, 1.0, h)
        return a, b, own(a), own(b)

    def pieces(n):
        g = _rng()
        parts = [g.uniform(0.0, 1.0, max(1, n // 8)) for _ in range(8)]
        return parts, [own(p) for p in parts]

    def cube(n):
        r = max(2, round(n ** (1 / 3)))
        a = _rng().uniform(0.0, 1.0, (r, r, r))
        return a, own(a)

    def matrices(n):
        data = _matrix()(n)
        return data[0], data[0].copy(), data[1], own(data[0])

    return [
        _numpy_case(
            "concat two vectors",
            SWEEP,
            pair,
            lambda d: lambda: pyst.concat([d[2], d[3]]),
            lambda d: lambda: np.concatenate([d[0], d[1]]),
        ),
        _numpy_case(
            "concat matrices axis 1",
            SWEEP,
            matrices,
            lambda d: lambda: pyst.concat([d[2], d[3]], axis=1),
            lambda d: lambda: np.concatenate([d[0], d[1]], axis=1),
        ),
        _numpy_case(
            "stack eight vectors",
            SWEEP,
            pieces,
            lambda d: lambda: pyst.stack(d[1]),
            lambda d: lambda: np.stack(d[0]),
        ),
        _numpy_case(
            "transpose copy 2-D",
            SWEEP,
            _matrix(),
            lambda d: lambda: pyst.transpose(d[1], axis=(1, 0)).copy(),
            lambda d: lambda: d[0].T.copy(),
        ),
        _numpy_case(
            "transpose copy 3-D",
            SWEEP,
            cube,
            lambda d: lambda: pyst.transpose(d[1], axis=(2, 0, 1)).copy(),
            lambda d: lambda: d[0].transpose(2, 0, 1).copy(),
        ),
        _numpy_case(
            "move_axis copy 3-D",
            SWEEP,
            cube,
            lambda d: lambda: pyst.move_axis(d[1], axis=0, destination=-1).copy(),
            lambda d: lambda: np.moveaxis(d[0], 0, -1).copy(),
        ),
        _numpy_case(
            "move_axis two axes copy 3-D",
            SWEEP,
            cube,
            lambda d: lambda: pyst.move_axis(d[1], axis=(0, 1), destination=(-1, -2)).copy(),
            lambda d: lambda: np.moveaxis(d[0], (0, 1), (-1, -2)).copy(),
        ),
        _numpy_case(
            "copy strided",
            SWEEP,
            _vector(),
            lambda d: lambda: d[1][::2].copy(),
            lambda d: lambda: d[0][::2].copy(),
        ),
    ]


# Products --------------------------------------------------------------------------------------

MATMUL_SIDES = [8, 64, 256, 1024]
ACCELERATE = "NumPy's matmul calls Accelerate's BLAS, the fastest widely used one on this machine"


def _square(dtype):
    def setup(n):
        g = _rng()
        if np.dtype(dtype).kind == "c":
            a = (g.standard_normal((n, n)) + 1j * g.standard_normal((n, n))).astype(dtype)
            b = (g.standard_normal((n, n)) + 1j * g.standard_normal((n, n))).astype(dtype)
        else:
            a = g.standard_normal((n, n)).astype(dtype)
            b = g.standard_normal((n, n)).astype(dtype)
        return a, b, own(a), own(b)

    return setup


def _product_cases():
    result = []
    for dtype in ("float64", "float32", "complex128"):
        result.append(
            _numpy_case(
                f"matmul {dtype}",
                MATMUL_SIDES,
                _square(dtype),
                lambda d: lambda: d[2] @ d[3],
                lambda d: lambda: d[0] @ d[1],
                ACCELERATE,
            )
        )

    def matvec(n):
        r = max(2, round(math.sqrt(n)))
        g = _rng()
        a = g.standard_normal((r, r))
        v = g.standard_normal(r)
        return a, v, own(a), own(v)

    result.append(
        _numpy_case(
            "matmul matrix vector",
            SWEEP,
            matvec,
            lambda d: lambda: d[2] @ d[3],
            lambda d: lambda: d[0] @ d[1],
            ACCELERATE,
        )
    )

    def batch(n):
        g = _rng()
        a = g.standard_normal((n, 4, 4))
        b = g.standard_normal((n, 4, 4))
        return a, b, own(a), own(b)

    result.append(
        _numpy_case(
            "matmul batch 4x4",
            [10, 10**3, 10**5],
            batch,
            lambda d: lambda: d[2] @ d[3],
            lambda d: lambda: d[0] @ d[1],
        )
    )
    result.append(
        _numpy_case(
            "matmul int64",
            [8, 64, 256],
            lambda n: _int_square(n),
            lambda d: lambda: d[2] @ d[3],
            lambda d: lambda: d[0] @ d[1],
        )
    )

    def matrices_vector(n):
        g = _rng()
        a = g.standard_normal((n, n))
        b = g.standard_normal((n, n))
        v = g.standard_normal(n)
        return a, b, v, own(a), own(b), own(v)

    def chain(n):
        # Eight factors whose best order differs from left to right: the wide ones come last.
        g = _rng()
        sides = [n, 4, n, 4, n, 4, n, 4, n]
        arrays = [g.standard_normal((sides[t], sides[t + 1])) for t in range(8)]
        return (*arrays, *[own(a) for a in arrays])

    einsums = [
        ("ij,jk->ik", _square("float64"), MATMUL_SIDES[:3], True),
        ("ij,ij->i", _square("float64"), MATMUL_SIDES, False),
        ("ij->j", _square("float64"), MATMUL_SIDES, False),
        ("bij,bjk->bik", batch, [10, 10**3, 10**5], True),
        ("ij,jk,k->i", matrices_vector, MATMUL_SIDES[:3], True),
        ("ab,bc,cd,de,ef,fg,gh,hi->ai", chain, [8, 64, 256], True),
    ]
    for subscripts, setup, sizes, optimize in einsums:
        count = subscripts.split("->")[0].count(",") + 1
        result.append(
            _numpy_case(
                f"einsum {subscripts}",
                sizes,
                setup,
                lambda d, s=subscripts, c=count: (
                    lambda: pyst.einsum(s, tuple(d[len(d) // 2 :][:c]))
                ),
                lambda d, s=subscripts, c=count, o=optimize: (
                    lambda: np.einsum(s, *d[:c], optimize=o)
                ),
                (
                    "np.einsum with optimize=True, which searches the contraction order "
                    "(opt_einsum, the dedicated order search, is not installed here)"
                    if count > 2
                    else "np.einsum with optimize="
                    + str(optimize)
                    + ", its faster setting for this form"
                ),
            )
        )
    return result


def _int_square(n):
    g = _rng()
    a = g.integers(-100, 100, (n, n))
    b = g.integers(-100, 100, (n, n))
    return a, b, own(a), own(b)


# Statistics -------------------------------------------------------------------------------------


def _statistics_cases():
    def three(n):
        data = _vector()(n)
        q = np.array([0.1, 0.5, 0.9])
        return (*data, q, own(q))

    return [
        _numpy_case(
            "quantile float64",
            SWEEP,
            _vector(),
            lambda d: lambda: pyst.quantile(d[1], 0.3),
            lambda d: lambda: np.quantile(d[0], 0.3),
        ),
        _numpy_case(
            "quantile float64 three",
            SWEEP,
            three,
            lambda d: lambda: pyst.quantile(d[1], d[3]),
            lambda d: lambda: np.quantile(d[0], d[2]),
        ),
        _numpy_case(
            "quantile float64 axis 1",
            SWEEP,
            _matrix(),
            lambda d: lambda: pyst.quantile(d[1], 0.3, axis=1),
            lambda d: lambda: np.quantile(d[0], 0.3, axis=1),
        ),
        _numpy_case(
            "median float64",
            SWEEP,
            _vector(),
            lambda d: lambda: pyst.median(d[1]),
            lambda d: lambda: np.median(d[0]),
        ),
        _numpy_case(
            "histogram 100 bins",
            SWEEP,
            _vector(),
            lambda d: lambda: pyst.histogram(d[1], bins=100),
            lambda d: lambda: np.histogram(d[0], bins=100),
        ),
        _numpy_case(
            "histogram fd",
            SWEEP,
            _vector(),
            lambda d: lambda: pyst.histogram(d[1], bins="fd"),
            lambda d: lambda: np.histogram(d[0], bins="fd"),
        ),
        _numpy_case(
            "histogram 100 bins range",
            SWEEP,
            _vector(),
            lambda d: lambda: pyst.histogram(d[1], bins=100, range=(-1.0, 1.0)),
            lambda d: lambda: np.histogram(d[0], bins=100, range=(-1.0, 1.0)),
        ),
    ]


def cases() -> list[Case]:
    return (
        _creation_cases()
        + _cast_cases()
        + _elementwise_cases()
        + _scalar_cases()
        + _reduction_cases()
        + _cumulative_cases()
        + _sorting_cases()
        + _indexing_cases()
        + _copy_cases()
        + _product_cases()
        + _statistics_cases()
    )
