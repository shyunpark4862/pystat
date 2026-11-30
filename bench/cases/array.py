# SPDX-License-Identifier: MIT
"""Benchmarks of the array core: creation, casts, element-wise functions and operators,
reductions, cumulative operations, sorting and sets, indexing, shape functions, copies, products,
quantiles and histograms.

NumPy is the comparator throughout: it is the standard array library. Element-wise arithmetic and
mathematical functions, `where`, and sums and products add numexpr, whose virtual machine runs
them blocked and multithreaded. Sorting, distinct values, quantiles, medians and histograms add
Polars, whose multithreaded column kernels are faster than NumPy's at large sizes.
"""

import cmath
import math

import numpy as np
from benchkit import Case, close, own, threads

import pystat as pyst

# Call overhead, in-cache throughput, and memory bandwidth (parallel above 2^17 elements).
SWEEP = [10, 10**3, 10**4, 10**5, 10**6, 10**7]
# For functions where a comparator's call at 10^7 takes several seconds.
HEAVY_SWEEP = SWEEP[:-1]
HEAVY = "; stops at 10^6, since NumPy's call at 10^7 takes several seconds"
NUMPY = "the standard array library"
NUMEXPR = (
    "numexpr's blocked, multithreaded virtual machine in its loop mode (validate once, "
    "re_evaluate per call), threads matched to the condition"
)
POLARS = "multithreaded sort and hashing of columns, faster than NumPy for large inputs"
POLARS_STATS = "Polars' column aggregations (quantile with linear interpolation, median)"


def _scipy_special():
    # Imported on first use: most cases do not need it, and each case runs in a new process.
    import scipy.special

    return scipy.special


def _bind(function, *args, **kwargs):
    return lambda: function(*args, **kwargs)


def _rng():
    return np.random.default_rng(20261129)


def _side(n):
    return max(2, round(math.sqrt(n)))


def _numexpr(expression, out=None, **arrays):
    """A callable that evaluates `expression` on `arrays` with numexpr at the condition's threads.

    Each case uses one expression, so the expression validated last is the one re-evaluated.
    """
    import numexpr

    numexpr.set_num_threads(threads())
    error = numexpr.validate(expression, local_dict=arrays, out=out)
    if error is not None:
        raise error
    return lambda: numexpr.re_evaluate(local_dict=arrays)


def _numpy_case(name, sizes, setup, ours, theirs, reason=NUMPY, extra=None, compare=None):
    """A case against NumPy; `extra` maps further comparators to (factory, reason), `compare` is
    a (function, reason) pair for outputs that differ in form."""
    impls = {"pystat": ours, "numpy": theirs}
    reasons = {"numpy": reason}
    for key, (factory, why) in (extra or {}).items():
        impls[key] = factory
        reasons[key] = why
    checks = {} if compare is None else {"compare": compare[0], "compare_reason": compare[1]}
    return Case(name=name, sizes=sizes, setup=setup, impls=impls, reasons=reasons, **checks)


# Comparisons of outputs that differ in form -----------------------------------------------------


def _float64_values(rtol):
    """Values within `rtol` (absolute near zero) after both are converted to float64."""
    check = close(rtol=rtol, atol=rtol)

    def compare(ours, theirs):
        return check(np.asarray(ours, dtype=np.float64), np.asarray(theirs, dtype=np.float64))

    return compare


def _flat(ours, theirs):
    """The default comparison of both outputs flattened to one dimension."""
    return close()(np.asarray(ours).ravel(), np.asarray(theirs).ravel())


def _partition(position):
    """Both outputs are partitions at k: equal at k and equal as sets before k."""

    def compare(ours, theirs):
        ours, theirs = np.asarray(ours), np.asarray(theirs)
        if ours.shape != theirs.shape:
            return f"shape {ours.shape} against {theirs.shape}"
        k = position(ours.size)
        if ours[k] != theirs[k]:
            return f"element {k} differs: {ours[k]} against {theirs[k]}"
        if not np.array_equal(np.sort(ours[:k]), np.sort(theirs[:k])):
            return f"the elements before {k} differ"
        return None

    return compare


def _polars_histogram(ours, theirs):
    """pystat's (counts, edges) against NumPy's pair, or Polars' frame of right edges and counts."""
    if isinstance(theirs, tuple):
        return close(atol=1e-15)(ours, theirs)
    counts, edges = (np.asarray(x) for x in ours)
    return close(atol=1e-15)(
        (counts, edges[1:]), (theirs["count"].to_numpy(), theirs["breakpoint"].to_numpy())
    )


def _joint_histogram(ours, theirs):
    """Counts and per-coordinate edges; np.histogramdd gives float64 counts."""
    counts, edges = ours
    return close()(
        (np.asarray(counts, dtype=np.float64), tuple(edges)), (theirs[0], tuple(theirs[1]))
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
    "log10": (0.01, 100.0),
    "sqrt": (0.0, 100.0),
    "cbrt": (-100.0, 100.0),
    "sin": (-10.0, 10.0),
    "cos": (-10.0, 10.0),
    "tan": (-1.5, 1.5),
    "asin": (-1.0, 1.0),
    "acos": (-1.0, 1.0),
    "atan": (-10.0, 10.0),
    "sinh": (-5.0, 5.0),
    "cosh": (-5.0, 5.0),
    "tanh": (-5.0, 5.0),
    "asinh": (-10.0, 10.0),
    "acosh": (1.0, 10.0),
    "atanh": (-0.99, 0.99),
    "floor": (-100.0, 100.0),
    "ceil": (-100.0, 100.0),
    "trunc": (-100.0, 100.0),
    "rint": (-100.0, 100.0),
    "sign": (-1.0, 1.0),
    "isnan": (-1.0, 1.0),
    "isinf": (-1.0, 1.0),
    "isfinite": (-1.0, 1.0),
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
# The functions numexpr has, under their numexpr names (cbrt, rint and angle it lacks).
_NUMEXPR_UNARY = {
    name: _NUMPY_NAMES.get(name, name) for name in _DOMAINS if name not in ("cbrt", "rint")
}
_FLOAT64_UNARY = list(_DOMAINS)
_FLOAT32_UNARY = ["exp", "log", "sqrt", "sin", "cos", "tanh", "atan", "abs"]
_COMPLEX_UNARY = [
    "exp",
    "log",
    "log10",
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


def _real_input(name, dtype, step=1):
    low, high = _DOMAINS.get(name, (-1.0, 1.0))

    def setup(n):
        # With a step, the arrays hold step * n elements and the cases time every step-th.
        a = _rng().uniform(low, high, n * step).astype(dtype)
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
    extra = {}
    # numexpr has no complex64 and gives abs of complex input as complex.
    if name in _NUMEXPR_UNARY and dtype != "complex64" and not (name == "abs" and dtype[0] == "c"):
        expression = f"{_NUMEXPR_UNARY[name]}(a)"
        extra["numexpr"] = (lambda d, e=expression: _numexpr(e, a=d[0]), NUMEXPR)
    return _numpy_case(
        f"{name} {dtype}",
        SWEEP,
        setup,
        lambda d: lambda: ours(d[1]),
        lambda d: lambda: theirs(d[0]),
        extra=extra,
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
_BINARY_FUNCTIONS = ["maximum", "minimum", "atan2", "hypot", "copysign", "nextafter"]
# numexpr's types: no complex64, no unsigned or 8-bit integers.
_NUMEXPR_DTYPES = ("float64", "float32", "int32", "int64", "complex128", "bool")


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


def _binary_case(label, ours, theirs, setup, expression=None):
    extra = {}
    if expression is not None:
        extra["numexpr"] = (lambda d: _numexpr(expression, a=d[0], b=d[1]), NUMEXPR)
    return _numpy_case(
        label,
        SWEEP,
        setup,
        lambda d: lambda: ours(d[2], d[3]),
        lambda d: lambda: theirs(d[0], d[1]),
        extra=extra,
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

    def wide_ints(n):
        a = _rng().integers(0, 2**63 - 1, n, dtype=np.int64)
        return a, own(a)

    result.append(
        _numpy_case(
            "bit_count int64",
            SWEEP,
            wide_ints,
            lambda d: lambda: pyst.bit_count(d[1]),
            lambda d: lambda: np.bitwise_count(d[0]),
            "np.bitwise_count; non-negative data, since NumPy counts the bits of |x| for signed "
            "integers",
        )
    )
    for name, numpy_function in (("conj", np.conj), ("real", np.real), ("imag", np.imag)):
        ours = getattr(pyst, name)
        copy = name != "conj"
        result.append(
            _numpy_case(
                f"{name} complex128",
                SWEEP,
                _complex_input("complex128"),
                lambda d, f=ours: lambda: f(d[1]),
                lambda d, f=numpy_function, c=copy: (
                    (lambda: f(d[0]).copy()) if c else (lambda: f(d[0]))
                ),
                (
                    f"np.{name} gives a view; .copy() makes it allocate the result as pystat does"
                    if copy
                    else NUMPY
                ),
                extra={"numexpr": (lambda d, e=f"{name}(a)": _numexpr(e, a=d[0]), NUMEXPR)},
            )
        )

    def strided(n):
        a = _rng().uniform(-5.0, 5.0, 2 * n)
        return a[::2], own(a)[::2]

    result.append(
        _numpy_case(
            "exp float64 strided",
            SWEEP,
            strided,
            lambda d: lambda: pyst.exp(d[1]),
            lambda d: lambda: np.exp(d[0]),
            extra={"numexpr": (lambda d: _numexpr("exp(a)", a=d[0]), NUMEXPR)},
        )
    )

    def exp_out(n):
        a = _rng().uniform(-5.0, 5.0, n)
        return a, own(a), np.empty(n), pyst.zeros((n,))

    result.append(
        _numpy_case(
            "exp float64 out",
            SWEEP,
            exp_out,
            lambda d: lambda: pyst.exp(d[1], out=d[3]),
            lambda d: lambda: np.exp(d[0], out=d[2]),
            "np.exp with out=, the same given output",
            extra={"numexpr": (lambda d: _numexpr("exp(a)", out=d[2], a=d[0]), NUMEXPR)},
        )
    )

    plan = [
        ("float64", ["+", "-", "*", "/", "**", "//", "%", "<", "=="], True),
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
            # numexpr's // and % are not Python's: floor(a / b) and a - floor(a / b) * b, so
            # 1.0 // 0.1 is 10 and remainders can take the wrong sign.
            numexpr_ok = dtype in _NUMEXPR_DTYPES and op not in ("//", "%")
            expression = f"a {op} b" if numexpr_ok else None
            result.append(
                _binary_case(
                    f"{op} {dtype}", f, f, _binary_input(dtype, None, positive), expression
                )
            )
    for name in _BINARY_FUNCTIONS:
        ours = getattr(pyst, name)
        theirs = getattr(np, _NUMPY_NAMES.get(name, name))
        expression = f"{_NUMPY_NAMES.get(name, name)}(a, b)"
        result.append(
            _binary_case(f"{name} float64", ours, theirs, _binary_input("float64"), expression)
        )
    add = _BINARY["+"]
    result.append(
        _binary_case("+ float64 int32", add, add, _binary_input("float64", "int32"), "a + b")
    )
    result.append(
        _binary_case("+ float32 float64", add, add, _binary_input("float32", "float64"), "a + b")
    )

    def matrix_row(n):
        r = _side(n)
        g = _rng()
        a = g.uniform(-2.0, 2.0, (r, r))
        b = g.uniform(-2.0, 2.0, r)
        return a, b, own(a), own(b)

    def transposed(n):
        r = _side(n)
        g = _rng()
        a = g.uniform(-2.0, 2.0, (r, r))
        b = g.uniform(-2.0, 2.0, (r, r))
        return a.T, b, pyst.transpose(own(a), axis=(1, 0)), own(b)

    result.append(_binary_case("+ float64 matrix and row", add, add, matrix_row, "a + b"))
    result.append(_binary_case("+ float64 transposed", add, add, transposed, "a + b"))

    def maximum_out(n):
        return (*_binary_input("float64")(n), np.empty(n), pyst.zeros((n,)))

    result.append(
        _numpy_case(
            "maximum float64 out",
            SWEEP,
            maximum_out,
            lambda d: lambda: pyst.maximum(d[2], d[3], out=d[5]),
            lambda d: lambda: np.maximum(d[0], d[1], out=d[4]),
            "np.maximum with out=, the same given output",
            extra={
                "numexpr": (
                    lambda d: _numexpr("maximum(a, b)", out=d[4], a=d[0], b=d[1]),
                    NUMEXPR,
                )
            },
        )
    )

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
            extra={"numexpr": (lambda d: _numexpr("a * 1.5", a=d[0]), NUMEXPR)},
        )
    )
    result.append(
        _numpy_case(
            "+= float64",
            SWEEP,
            _binary_input("float64"),
            lambda d: lambda: d[2].__iadd__(d[3]),
            lambda d: lambda: d[0].__iadd__(d[1]),
            extra={
                "numexpr": (
                    lambda d: _numexpr("a + b", out=d[0], a=d[0], b=d[1]),
                    "numexpr writing a + b into a, its in-place form; " + NUMEXPR,
                )
            },
        )
    )
    result.append(
        _numpy_case(
            "where float64",
            SWEEP,
            _binary_input("float64"),
            lambda d: lambda: pyst.where(d[2] < d[3], d[2], d[3]),
            lambda d: lambda: np.where(d[0] < d[1], d[0], d[1]),
            extra={"numexpr": (lambda d: _numexpr("where(a < b, a, b)", a=d[0], b=d[1]), NUMEXPR)},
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
            _where_copied,
            "NumPy's where has no out=; its result copied into the given array",
            extra={
                "numexpr": (
                    lambda d: _numexpr("where(a < b, a, b)", out=d[-2], a=d[0], b=d[1]),
                    NUMEXPR,
                )
            },
        )
    )
    return result


def _where_copied(d):
    def run():
        np.copyto(d[-2], np.where(d[0] < d[1], d[0], d[1]))
        return d[-2]

    return run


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
                reasons={
                    module: "the interpreter's built-in scalar function, the overhead target "
                    "(a call-overhead case: one scalar per call)"
                },
            )
        )
    return result


# Creation and casts ------------------------------------------------------------------------------


def _creation_cases():
    def floats(n):
        return _rng().uniform(-1.0, 1.0, n).tolist()

    def zeros_written(module):
        def run(n):
            z = module.zeros(n)
            z[:] = 1.0
            return z

        return run

    return [
        _numpy_case(
            "zeros then write",
            SWEEP,
            lambda n: n,
            lambda n: _bind(zeros_written(pyst), n),
            lambda n: _bind(zeros_written(np), n),
            "np.zeros followed by a full write, so that lazily zeroed pages are touched on both "
            "sides",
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
            _side,
            lambda n: lambda: pyst.eye(n),
            lambda n: lambda: np.eye(n),
        ),
        _numpy_case(
            "array from list",
            SWEEP,
            floats,
            lambda d: lambda: pyst.array(d),
            lambda d: lambda: np.array(d),
        ),
        _numpy_case(
            "asarray foreign buffer",
            SWEEP,
            lambda n: memoryview(np.ones(n)),
            lambda d: lambda: pyst.asarray(d),
            lambda d: lambda: np.asarray(d),
            "NumPy wrapping the same memoryview through the buffer protocol without a copy",
        ),
        _numpy_case(
            "asarray from DLPack",
            SWEEP,
            lambda n: _DLPackOnly(np.ones(n)),
            lambda d: lambda: pyst.asarray(d),
            lambda d: lambda: np.from_dlpack(d),
            "NumPy importing the same DLPack producer without a copy",
        ),
        _numpy_case(
            "to_numpy",
            SWEEP,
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
        ("float64", "uint8"),
        ("float64", "bool"),
        ("float64", "complex128"),
        ("float32", "float64"),
        ("int32", "float64"),
        ("int64", "float64"),
        ("int64", "int32"),
        ("uint8", "float32"),
        ("bool", "float64"),
    ]
    result = []
    for source, target in plan:

        def setup(n, source=source, target=target):
            g = _rng()
            if source == "bool":
                a = g.random(n) < 0.5
            elif source in ("uint8", "int32", "int64"):
                a = g.integers(0, 100, n).astype(source)
            elif target == "uint8":
                # Inside the target's range, so that both sides convert every element.
                a = g.uniform(0.0, 255.0, n).astype(source)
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


def _values(g, shape, dtype):
    if dtype in ("int32", "int64"):
        return g.integers(0, 100, shape).astype(dtype)
    if np.dtype(dtype).kind == "c":
        return (g.uniform(-1.0, 1.0, shape) + 1j * g.uniform(-1.0, 1.0, shape)).astype(dtype)
    return g.uniform(-1.0, 1.0, shape).astype(dtype)


def _matrix(dtype="float64"):
    def setup(n):
        r = _side(n)
        a = _values(_rng(), (r, r), dtype)
        return a, own(a)

    return setup


def _vector(dtype="float64"):
    def setup(n):
        a = _values(_rng(), n, dtype)
        return a, own(a)

    return setup


def _bools(value, early=False):
    def setup(n):
        r = _side(n)
        if early:
            # About one True per thousand: any() stops within the first few thousand elements.
            a = _rng().random((r, r)) < 0.001
        else:
            a = np.full((r, r), value)
        return a, own(a)

    return setup


def _sum_numexpr(expression):
    return {"numexpr": (lambda d: _numexpr(expression, a=d[0]), NUMEXPR)}


def _reduction_cases():
    result = []
    plan = [
        ("sum", "float64", [None, 0, 1]),
        ("sum", "float32", [None, 0]),
        ("sum", "int32", [None, 0]),
        ("sum", "int64", [None]),
        ("sum", "complex128", [None]),
        ("mean", "float64", [None, 0, 1]),
        ("mean", "float32", [None]),
        ("var", "float64", [None, 0, 1]),
        ("var", "float32", [None]),
        ("std", "float64", [None]),
        ("max", "float64", [None, 0, 1]),
        ("max", "int64", [None]),
        ("min", "float64", [None]),
        ("argmax", "float64", [None, 0, 1]),
        ("argmin", "float64", [None]),
        ("prod", "float64", [None]),
    ]
    for name, dtype, axes in plan:
        ours = getattr(pyst, name)
        theirs = getattr(np, name)
        for axis in axes:
            if axis is None:
                setup = _vector(dtype)
                label = f"{name} {dtype}"
            else:
                setup = _matrix(dtype)
                label = f"{name} {dtype} axis {axis}"
            extra = {}
            compare = None
            if dtype == "float32":
                compare = (
                    _float64_values(1e-4),
                    "float32 reductions agree to float32 rounding; NumPy accumulates in float32 "
                    "(naively along axis 0), and pystat returns full reductions as float64",
                )
            # numexpr's sum and prod; float32 left out, since numexpr accumulates it in float32.
            if name in ("sum", "prod") and dtype in ("float64", "int64", "complex128"):
                extra = _sum_numexpr(f"{name}(a)" if axis is None else f"{name}(a, axis={axis})")
            result.append(
                _numpy_case(
                    label,
                    SWEEP,
                    setup,
                    lambda d, f=ours, a=axis: lambda: f(d[1], axis=a),
                    lambda d, f=theirs, a=axis: lambda: f(d[0], axis=a),
                    extra=extra,
                    compare=compare,
                )
            )

    def cube(n):
        r = max(2, round(n ** (1 / 3)))
        a = _rng().uniform(-1.0, 1.0, (r, r, r))
        return a, own(a)

    def transposed(n):
        a, ours = _matrix()(n)
        return a.T, pyst.transpose(ours, axis=(1, 0))

    def strided(n):
        a = _rng().uniform(-1.0, 1.0, 2 * n)
        return a[::2], own(a)[::2]

    result.append(
        _numpy_case(
            "sum float64 axis 1 keepdims",
            SWEEP,
            _matrix(),
            lambda d: lambda: pyst.sum(d[1], axis=1, keepdims=True),
            lambda d: lambda: np.sum(d[0], axis=1, keepdims=True),
        )
    )
    result.append(
        _numpy_case(
            "sum float64 3-D axis 1",
            SWEEP,
            cube,
            lambda d: lambda: pyst.sum(d[1], axis=1),
            lambda d: lambda: np.sum(d[0], axis=1),
            extra=_sum_numexpr("sum(a, axis=1)"),
        )
    )
    result.append(
        _numpy_case(
            "sum float64 transposed axis 0",
            SWEEP,
            transposed,
            lambda d: lambda: pyst.sum(d[1], axis=0),
            lambda d: lambda: np.sum(d[0], axis=0),
            extra=_sum_numexpr("sum(a, axis=0)"),
        )
    )
    result.append(
        _numpy_case(
            "sum float64 strided",
            SWEEP,
            strided,
            lambda d: lambda: pyst.sum(d[1]),
            lambda d: lambda: np.sum(d[0]),
            extra=_sum_numexpr("sum(a)"),
        )
    )
    result.append(
        _numpy_case(
            "var float64 transposed axis 0",
            SWEEP,
            transposed,
            lambda d: lambda: pyst.var(d[1], axis=0),
            lambda d: lambda: np.var(d[0], axis=0),
        )
    )
    # Data that makes both sides scan every element: all False for any, all True for all.
    for name, value, axis in (("any", False, None), ("any", False, 0), ("all", True, None)):
        theirs_function = getattr(np, name)
        ours = getattr(pyst, name)
        result.append(
            _numpy_case(
                f"{name} bool" + ("" if axis is None else f" axis {axis}"),
                SWEEP,
                _bools(value),
                lambda d, f=ours, a=axis: lambda: f(d[1], axis=a),
                lambda d, f=theirs_function, a=axis: lambda: f(d[0], axis=a),
            )
        )
    result.append(
        _numpy_case(
            "any bool early exit",
            SWEEP,
            _bools(False, early=True),
            lambda d: lambda: pyst.any(d[1]),
            lambda d: lambda: np.any(d[0]),
            "NumPy's any, which also stops at the first True block",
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
    for name in ("softmax", "log_softmax"):
        ours = getattr(pyst, name)
        result.append(
            Case(
                name=f"{name} float64 axis 1",
                sizes=SWEEP,
                setup=_matrix(),
                impls={
                    "pystat": lambda d, f=ours: lambda: f(d[1], axis=1),
                    "scipy": lambda d, s=name: _bind(getattr(_scipy_special(), s), d[0], axis=1),
                },
                reasons={"scipy": f"scipy.special.{name} is the standard implementation"},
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
        data = setup(n)
        return (*data, _polars().Series(data[0]))

    return wrapped


def _sort_data(kind):
    def setup(n):
        g = _rng()
        if kind == "few distinct":
            a = g.integers(0, 10, n).astype(np.float64)
        elif kind == "sorted":
            a = np.sort(g.uniform(-1.0, 1.0, n))
        elif kind == "reversed":
            a = np.sort(g.uniform(-1.0, 1.0, n))[::-1].copy()
        else:
            a = g.uniform(-1.0, 1.0, n)
            a[g.random(n) < 0.01] = np.nan
        return a, own(a)

    return setup


def _polars_case(name, sizes, setup, ours, numpy, polars, numpy_reason=NUMPY, polars_reason=POLARS):
    return Case(
        name=name,
        sizes=sizes,
        setup=_with_polars(setup),
        impls={"pystat": ours, "numpy": numpy, "polars": polars},
        reasons={"numpy": numpy_reason, "polars": polars_reason},
    )


def _sorting_cases():
    result = []
    for dtype in ("float64", "float32", "int32", "int64"):
        result.append(
            _polars_case(
                f"sort {dtype}",
                SWEEP,
                _vector(dtype) if "int" not in dtype else _wide_ints(dtype),
                lambda d: lambda: pyst.sort(d[1]),
                lambda d: lambda: np.sort(d[0]),
                lambda d: lambda: d[2].sort(),
            )
        )
    for kind in ("few distinct", "sorted", "reversed", "with nan"):
        result.append(
            _polars_case(
                f"sort float64 {kind}",
                SWEEP,
                _sort_data(kind),
                lambda d: lambda: pyst.sort(d[1]),
                lambda d: lambda: np.sort(d[0]),
                lambda d: lambda: d[2].sort(),
                polars_reason=POLARS + "; it also orders nan last",
            )
        )
    result.append(
        _numpy_case(
            "sort float64 axis 0",
            SWEEP,
            _matrix(),
            lambda d: lambda: pyst.sort(d[1], axis=0),
            lambda d: lambda: np.sort(d[0], axis=0),
        )
    )
    result.append(
        _numpy_case(
            "sort float64 rows",
            SWEEP,
            _matrix(),
            lambda d: lambda: pyst.sort(d[1], axis=1),
            lambda d: lambda: np.sort(d[0], axis=1),
        )
    )
    result.append(
        _polars_case(
            "argsort float64 stable",
            SWEEP,
            _vector(),
            lambda d: lambda: pyst.argsort(d[1]),
            lambda d: lambda: np.argsort(d[0], kind="stable"),
            lambda d: lambda: d[2].arg_sort(),
            numpy_reason="NumPy's stable argsort, the same ordering guarantee",
        )
    )
    result.append(
        _numpy_case(
            "argsort float64 unstable",
            SWEEP,
            _vector(),
            lambda d: lambda: pyst.argsort(d[1], stable=False),
            lambda d: lambda: np.argsort(d[0]),
            "NumPy's default (introsort) argsort, the unstable counterpart",
        )
    )
    for label, position in (
        ("", lambda n: n // 2),
        (" near the start", lambda n: min(3, n - 1)),
        (" near the end", lambda n: max(0, n - 4)),
    ):
        for name in ("partition", "argpartition"):
            theirs_function = getattr(np, name)
            ours = getattr(pyst, name)
            if name == "argpartition" and label:
                continue
            result.append(
                _numpy_case(
                    f"{name} float64{label}",
                    SWEEP,
                    _vector(),
                    lambda d, f=ours, k=position: lambda: f(d[1], k(d[1].size)),
                    lambda d, f=theirs_function, k=position: lambda: f(d[0], k(d[0].size)),
                    compare=(
                        _partition(position),
                        "any partition at k is valid: the outputs agree at k and as sets before k",
                    ),
                )
            )
    result.append(
        _polars_case(
            "unique int64",
            SWEEP,
            _few_ints,
            lambda d: lambda: pyst.unique(d[1]),
            lambda d: lambda: np.unique(d[0]),
            lambda d: lambda: d[2].unique().sort(),
        )
    )

    def rounded(n):
        # About a thousand distinct values: the hash and sort paths for repeated floats.
        a = np.round(_rng().uniform(0.0, 1.0, n), 3)
        return a, own(a)

    result.append(
        _polars_case(
            "unique float64",
            SWEEP,
            _vector(),
            lambda d: lambda: pyst.unique(d[1]),
            lambda d: lambda: np.unique(d[0]),
            lambda d: lambda: d[2].unique().sort(),
        )
    )
    result.append(
        _polars_case(
            "unique float64 few distinct",
            SWEEP,
            rounded,
            lambda d: lambda: pyst.unique(d[1]),
            lambda d: lambda: np.unique(d[0]),
            lambda d: lambda: d[2].unique().sort(),
        )
    )
    result.append(
        _numpy_case(
            "unique int64 counts",
            SWEEP,
            _few_ints,
            lambda d: lambda: pyst.unique(d[1], return_counts=True),
            lambda d: lambda: np.unique(d[0], return_counts=True),
        )
    )

    def rows(n):
        # n rows of 3 small integers: about 10^3 distinct rows, so that ties decide the cost.
        a = _rng().integers(0, 10, (n, 3))
        return a, own(a)

    def float_rows(n):
        a = _rng().integers(0, 10, (n, 3)).astype(np.float64) / 4.0
        return a, own(a)

    def string_rows(n):
        a = _rng().integers(0, 10, (n, 2)).astype(str)
        return a, pyst.array(a.tolist())

    rows_reason = (
        "the standard implementation of distinct rows (a sort of the rows viewed as records)"
    )
    for label, setup, kwargs, reason in (
        ("unique int64 axis 0", rows, {"return_counts": True}, rows_reason),
        ("unique float64 axis 0", float_rows, {}, rows_reason),
        ("unique int64 axis 0 inverse", rows, {"return_inverse": True}, rows_reason),
        (
            "unique string axis 0",
            string_rows,
            {},
            "the standard implementation of distinct rows, on fixed-width string records",
        ),
    ):
        result.append(
            _numpy_case(
                label,
                HEAVY_SWEEP,
                setup,
                lambda d, k=kwargs: lambda: pyst.unique(d[1], axis=0, **k),
                lambda d, k=kwargs: lambda: np.unique(d[0], axis=0, **k),
                reason + HEAVY,
            )
        )
    result.append(
        Case(
            name="unique int64 first appearance",
            sizes=SWEEP,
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
        # Values on a grid of the sorted array's own values, so that ties decide the side.
        a = np.sort(np.round(g.uniform(0.0, 1.0, n), 4))
        v = np.round(g.uniform(0.0, 1.0, n), 4)
        return a, v, own(a), own(v)

    for side in ("left", "right"):
        result.append(
            _numpy_case(
                "searchsorted float64" + ("" if side == "left" else " right"),
                SWEEP,
                sorted_values,
                lambda d, s=side: lambda: pyst.searchsorted(d[2], d[3], side=s),
                lambda d, s=side: lambda: np.searchsorted(d[0], d[1], side=s),
            )
        )

    def keys(n):
        g = _rng()
        a = g.integers(0, 100, n)
        b = g.uniform(0.0, 1.0, n)
        return a, b, own(a), own(b), _polars().DataFrame({"a": a, "b": b})

    result.append(
        Case(
            name="lexical_argsort two keys",
            sizes=HEAVY_SWEEP,
            setup=keys,
            impls={
                "pystat": lambda d: lambda: pyst.lexical_argsort((d[2], d[3])),
                "numpy": lambda d: lambda: np.lexsort((d[1], d[0])),
                "polars": lambda d: (
                    lambda: (
                        d[4]
                        .select(_polars().arg_sort_by("a", "b", maintain_order=True))
                        .to_series()
                    )
                ),
            },
            reasons={
                "numpy": NUMPY + HEAVY,
                "polars": "pl.arg_sort_by with maintain_order=True, Polars' stable multi-key sort",
            },
        )
    )

    def two_sets(n):
        g = _rng()
        a = g.integers(0, 2 * n, n)
        b = g.integers(0, 2 * n, n)
        return a, b, own(a), own(b)

    def small_values(dtype, count):
        def setup(n):
            g = _rng()
            # About half of x is found among the values.
            values = np.arange(count, dtype=np.float64)
            x = g.integers(0, 2 * count, n).astype(np.float64)
            if dtype == "float64":
                values, x = values / 4.0, x / 4.0
            else:
                values, x = values.astype(dtype), x.astype(dtype)
            return x, values, own(x), own(values)

        return setup

    result.append(
        _numpy_case(
            "isin int64",
            SWEEP,
            two_sets,
            lambda d: lambda: pyst.isin(d[2], d[3]),
            lambda d: lambda: np.isin(d[0], d[1]),
        )
    )
    for dtype, count in (("int64", 10), ("float64", 100)):
        result.append(
            _numpy_case(
                f"isin {dtype} {count} values",
                SWEEP,
                small_values(dtype, count),
                lambda d: lambda: pyst.isin(d[2], d[3]),
                lambda d: lambda: np.isin(d[0], d[1]),
            )
        )
    for name, theirs in (
        ("set_intersection", np.intersect1d),
        ("set_union", np.union1d),
        ("set_difference", np.setdiff1d),
    ):
        ours = getattr(pyst, name)
        result.append(
            _numpy_case(
                f"{name} int64",
                HEAVY_SWEEP,
                two_sets,
                lambda d, f=ours: lambda: f(d[2], d[3]),
                lambda d, f=theirs: lambda: f(d[0], d[1]),
                NUMPY + HEAVY,
            )
        )

    def weighted(n):
        a, ours = _few_ints(n)
        w = _rng().uniform(0.0, 1.0, n)
        return a, ours, w, own(w)

    result.append(
        _numpy_case(
            "bincount",
            SWEEP,
            _few_ints,
            lambda d: lambda: pyst.bincount(d[1]),
            lambda d: lambda: np.bincount(d[0]),
        )
    )
    result.append(
        _numpy_case(
            "bincount weights",
            SWEEP,
            weighted,
            lambda d: lambda: pyst.bincount(d[1], weights=d[3]),
            lambda d: lambda: np.bincount(d[0], weights=d[2]),
        )
    )
    return result


def _polars():
    import polars

    return polars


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
    def gather(n, index_dtype=np.int64, density=0.5):
        g = _rng()
        a = g.uniform(0.0, 1.0, n)
        i = g.integers(0, n, n).astype(index_dtype)
        m = g.random(n) < density
        return a, i, m, own(a), own(i), own(m)

    def small(n):
        # A call-overhead case: one element or one view per call, whatever the array size.
        return gather(10)

    def rows(n):
        r = _side(n)
        g = _rng()
        a = g.uniform(0.0, 1.0, (r, r))
        i = g.integers(0, r, r)
        return a, i, None, own(a), own(i), None

    def points(n):
        r = _side(n)
        g = _rng()
        a = g.uniform(0.0, 1.0, (r, r))
        i = g.integers(0, r, n)
        j = g.integers(0, r, n)
        return a, i, j, own(a), own(i), own(j)

    overhead = "the same single-element call (a call-overhead case at size 1)"
    return [
        _numpy_case(
            "element read",
            [1],
            small,
            lambda d: lambda: d[3][3],
            lambda d: lambda: d[0][3],
            overhead,
        ),
        _numpy_case(
            "element write",
            [1],
            small,
            lambda d: lambda: d[3].__setitem__(3, 0.5),
            lambda d: lambda: d[0].__setitem__(3, 0.5),
            overhead,
        ),
        _numpy_case(
            "slice view",
            [1],
            small,
            lambda d: lambda: d[3][1:-1:2],
            lambda d: lambda: d[0][1:-1:2],
            "the same view creation (a call-overhead case at size 1)",
        ),
        _numpy_case(
            "gather int64 indices",
            SWEEP,
            gather,
            lambda d: lambda: d[3][d[4]],
            lambda d: lambda: d[0][d[1]],
        ),
        _numpy_case(
            "gather int32 indices",
            SWEEP,
            lambda n: gather(n, np.int32),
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
            "mask select 1%",
            SWEEP,
            lambda n: gather(n, density=0.01),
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
            "mask assign 1%",
            SWEEP,
            lambda n: gather(n, density=0.01),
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
            "gather points 2-D",
            SWEEP,
            points,
            lambda d: lambda: d[3][d[4], d[5]],
            lambda d: lambda: d[0][d[1], d[2]],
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
    r = _side(n)
    g = _rng()
    a = g.uniform(0.0, 1.0, (r, r))
    i = np.argsort(a, axis=1)
    return a, i, own(a), own(i)


# Shape functions --------------------------------------------------------------------------------


def _shape_cases():
    def counts(n):
        a, ours = _vector()(n)
        c = _rng().integers(0, 4, n)
        return a, ours, c, own(c)

    def side_vector(n):
        a = _rng().uniform(-1.0, 1.0, _side(n))
        return a, own(a)

    def flat_indices(n):
        r = _side(n)
        g = _rng()
        i = g.integers(0, r, n)
        j = g.integers(0, r, n)
        flat = g.integers(0, r * r, n)
        return (r, r), i, j, flat, own(i), own(j), own(flat)

    return [
        _numpy_case(
            "pad float64 constant",
            SWEEP,
            _vector(),
            lambda d: lambda: pyst.pad(d[1], 3),
            lambda d: lambda: np.pad(d[0], 3),
        ),
        _numpy_case(
            "pad float64 reflect",
            SWEEP,
            _vector(),
            lambda d: lambda: pyst.pad(d[1], 3, mode="reflect"),
            lambda d: lambda: np.pad(d[0], 3, mode="reflect"),
        ),
        _numpy_case(
            "repeat float64 scalar",
            SWEEP,
            _vector(),
            lambda d: lambda: pyst.repeat(d[1], 3),
            lambda d: lambda: np.repeat(d[0], 3),
        ),
        _numpy_case(
            "repeat float64 counts",
            SWEEP,
            counts,
            lambda d: lambda: pyst.repeat(d[1], d[3]),
            lambda d: lambda: np.repeat(d[0], d[2]),
        ),
        _numpy_case(
            "split float64 ten views",
            SWEEP,
            _vector(),
            lambda d: lambda: pyst.split(d[1], sections=10),
            lambda d: lambda: np.split(d[0], 10),
            "np.split into ten equal views; the cost is per view, not per element",
        ),
        _numpy_case(
            "tile float64",
            SWEEP,
            _vector(),
            lambda d: lambda: pyst.tile(d[1], 3),
            lambda d: lambda: np.tile(d[0], 3),
        ),
        _numpy_case(
            "roll float64",
            SWEEP,
            _vector(),
            lambda d: lambda: pyst.roll(d[1], 7),
            lambda d: lambda: np.roll(d[0], 7),
        ),
        _numpy_case(
            "roll float64 matrix axis 1",
            SWEEP,
            _matrix(),
            lambda d: lambda: pyst.roll(d[1], 1, axis=1),
            lambda d: lambda: np.roll(d[0], 1, axis=1),
        ),
        _numpy_case(
            "triu float64",
            SWEEP,
            _matrix(),
            lambda d: lambda: pyst.triu(d[1]),
            lambda d: lambda: np.triu(d[0]),
        ),
        _numpy_case(
            "triu_indices",
            SWEEP,
            _side,
            lambda r: lambda: pyst.triu_indices(r),
            lambda r: lambda: np.triu_indices(r),
        ),
        _numpy_case(
            "diag vector to matrix",
            SWEEP,
            side_vector,
            lambda d: lambda: pyst.diag(d[1]),
            lambda d: lambda: np.diag(d[0]),
        ),
        _numpy_case(
            "meshgrid two vectors",
            SWEEP,
            side_vector,
            lambda d: lambda: pyst.meshgrid([d[1], d[1]]),
            lambda d: lambda: np.meshgrid(d[0], d[0], indexing="ij", copy=True),
            "np.meshgrid with indexing='ij' and copy=True: pystat's order, and both allocate",
        ),
        _numpy_case(
            "ravel_index 2-D",
            SWEEP,
            flat_indices,
            lambda d: lambda: pyst.ravel_index((d[4], d[5]), d[0]),
            lambda d: lambda: np.ravel_multi_index((d[1], d[2]), d[0]),
            "np.ravel_multi_index, the same conversion",
        ),
        _numpy_case(
            "unravel_index 2-D",
            SWEEP,
            flat_indices,
            lambda d: lambda: pyst.unravel_index(d[6], d[0]),
            lambda d: lambda: np.unravel_index(d[3], d[0]),
        ),
        _numpy_case(
            "reshape transposed",
            SWEEP,
            _matrix(),
            lambda d: lambda: pyst.transpose(d[1], axis=(1, 0)).reshape((d[1].size,)),
            lambda d: lambda: d[0].T.reshape(-1),
            "reshape of a transposed array, a copy on both sides",
        ),
    ]


# Copies -----------------------------------------------------------------------------------------


def _copy_cases():
    def split(n, count):
        g = _rng()
        parts = [g.uniform(0.0, 1.0, max(1, n // count)) for _ in range(count)]
        return parts, [own(p) for p in parts]

    def cube(n):
        r = max(2, round(n ** (1 / 3)))
        a = _rng().uniform(0.0, 1.0, (r, r, r))
        return a, own(a)

    def matrices(n):
        data = _matrix()(n)
        return [data[0], data[0].copy()], [data[1], own(data[0])]

    def concat(axis):
        return (
            lambda d: lambda: pyst.concat(d[1], axis=axis),
            lambda d: lambda: np.concatenate(d[0], axis=axis),
        )

    return [
        _numpy_case("concat two vectors", SWEEP, lambda n: split(n, 2), *concat(0)),
        _numpy_case("concat 100 pieces", SWEEP, lambda n: split(n, 100), *concat(0)),
        _numpy_case("concat matrices axis 0", SWEEP, matrices, *concat(0)),
        _numpy_case("concat matrices axis 1", SWEEP, matrices, *concat(1)),
        _numpy_case(
            "stack eight vectors",
            SWEEP,
            lambda n: split(n, 8),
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

# Square sides up to about a second per call at one thread.
MATMUL_SIDES = [8, 64, 256, 1024, 2048, 4096]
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
    matmul = (lambda d: lambda: d[2] @ d[3], lambda d: lambda: d[0] @ d[1])
    for dtype in ("float64", "float32", "complex128", "complex64"):
        result.append(
            _numpy_case(f"matmul {dtype}", MATMUL_SIDES, _square(dtype), *matmul, ACCELERATE)
        )

    def transposed(n):
        a, b, ours_a, ours_b = _square("float64")(n)
        return a.T, b, pyst.transpose(ours_a, axis=(1, 0)), ours_b

    def tall(n):
        # n rows of 32 columns times a 32 x 32 matrix.
        g = _rng()
        a = g.standard_normal((n, 32))
        b = g.standard_normal((32, 32))
        return a, b, own(a), own(b)

    result.append(
        _numpy_case("matmul float64 transposed", MATMUL_SIDES, transposed, *matmul, ACCELERATE)
    )
    result.append(_numpy_case("matmul float64 tall-skinny", SWEEP[:-1], tall, *matmul, ACCELERATE))

    def matvec(dtype):
        def setup(n):
            r = _side(n)
            g = _rng()
            a = g.standard_normal((r, r)).astype(dtype)
            v = g.standard_normal(r).astype(dtype)
            return a, v, own(a), own(v)

        return setup

    result.append(
        _numpy_case("matmul matrix vector", SWEEP, matvec("float64"), *matmul, ACCELERATE)
    )
    result.append(
        _numpy_case("matmul float32 matrix vector", SWEEP, matvec("float32"), *matmul, ACCELERATE)
    )

    def batch(n):
        g = _rng()
        a = g.standard_normal((n, 4, 4))
        b = g.standard_normal((n, 4, 4))
        return a, b, own(a), own(b)

    result.append(_numpy_case("matmul batch 4x4", [10, 10**3, 10**5, 10**6], batch, *matmul))
    result.append(_numpy_case("matmul int64", [8, 64, 256, 512], _int_square, *matmul))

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
        ("ij,jk->ik", _square("float64"), MATMUL_SIDES[:4], True),
        ("ij,ij->i", _square("float64"), MATMUL_SIDES, False),
        ("ij->j", _square("float64"), MATMUL_SIDES, False),
        ("bij,bjk->bik", batch, [10, 10**3, 10**5, 10**6], True),
        ("ij,jk,k->i", matrices_vector, MATMUL_SIDES[:4], True),
        ("ab,bc,cd,de,ef,fg,gh,hi->ai", chain, [8, 64, 256, 1024], True),
    ]
    for subscripts, setup, sizes, optimize in einsums:
        count = subscripts.split("->")[0].count(",") + 1
        if count > 2:
            # pystat plans the contraction order on every call; NumPy gets its precomputed path,
            # its fastest mode.
            theirs = _einsum_with_path(subscripts, count)
            reason = "np.einsum with a precomputed np.einsum_path (optimal), its fastest mode"
        else:
            theirs = _einsum(subscripts, count, optimize)
            reason = f"np.einsum with optimize={optimize}, its faster setting for this form"
        result.append(
            _numpy_case(
                f"einsum {subscripts}",
                sizes,
                setup,
                lambda d, s=subscripts, c=count: (
                    lambda: pyst.einsum(s, tuple(d[len(d) // 2 :][:c]))
                ),
                theirs,
                reason,
            )
        )
    return result


def _einsum_with_path(subscripts, count):
    def factory(d):
        path = np.einsum_path(subscripts, *d[:count], optimize="optimal")[0]
        return _bind(np.einsum, subscripts, *d[:count], optimize=path)

    return factory


def _einsum(subscripts, count, optimize):
    return lambda d: _bind(np.einsum, subscripts, *d[:count], optimize=optimize)


def _int_square(n):
    g = _rng()
    a = g.integers(-100, 100, (n, n))
    b = g.integers(-100, 100, (n, n))
    return a, b, own(a), own(b)


# Statistics -------------------------------------------------------------------------------------


def _statistics_cases():
    def series(n):
        a, ours = _vector()(n)
        return a, ours, _polars().Series(a)

    def three(n):
        a, ours, s = series(n)
        q = np.array([0.1, 0.5, 0.9])
        return a, ours, s, q, own(q)

    def rows(n):
        a, ours = _matrix()(n)
        # One column per row of a: Polars' per-column quantile computes the rows' quantiles.
        return a, ours, _polars().DataFrame(a.T)

    def points(n):
        a = _rng().uniform(-1.0, 1.0, (max(1, n // 2), 2))
        return a, own(a)

    def edges(n):
        a, ours, s = series(n)
        e = np.linspace(-1.0, 1.0, 101)
        return a, ours, s, e, own(e)

    closed = (
        "Polars' Series.hist with include_category=False; its bins are (a, b] with the first "
        "closed, pystat's [a, b) with the last closed: counts differ only for values on an "
        "inner edge, which continuous data does not hit"
    )
    return [
        _numpy_case(
            "quantile float64",
            SWEEP,
            series,
            lambda d: lambda: pyst.quantile(d[1], 0.3),
            lambda d: lambda: np.quantile(d[0], 0.3),
            extra={
                "polars": (
                    lambda d: lambda: d[2].quantile(0.3, interpolation="linear"),
                    POLARS_STATS,
                )
            },
        ),
        _numpy_case(
            "quantile float64 three",
            SWEEP,
            three,
            lambda d: lambda: pyst.quantile(d[1], d[4]),
            lambda d: lambda: np.quantile(d[0], d[3]),
            extra={
                "polars": (
                    lambda d: lambda: d[2].quantile([0.1, 0.5, 0.9], interpolation="linear"),
                    POLARS_STATS,
                )
            },
        ),
        _numpy_case(
            "quantile float64 axis 1",
            SWEEP,
            rows,
            lambda d: lambda: pyst.quantile(d[1], 0.3, axis=1),
            lambda d: lambda: np.quantile(d[0], 0.3, axis=1),
            extra={
                "polars": (
                    lambda d: lambda: d[2].quantile(0.3, interpolation="linear"),
                    "Polars' DataFrame.quantile over one column per row; " + POLARS_STATS,
                )
            },
            compare=(_flat, "Polars gives the quantiles as a frame of one row"),
        ),
        # Polars has no median-unbiased definition, so this case is against NumPy only.
        _numpy_case(
            "quantile float64 median_unbiased",
            SWEEP,
            series,
            lambda d: lambda: pyst.quantile(d[1], 0.3, method="median_unbiased"),
            lambda d: lambda: np.quantile(d[0], 0.3, method="median_unbiased"),
        ),
        _numpy_case(
            "median float64",
            SWEEP,
            series,
            lambda d: lambda: pyst.median(d[1]),
            lambda d: lambda: np.median(d[0]),
            extra={"polars": (lambda d: lambda: d[2].median(), POLARS_STATS)},
        ),
        _numpy_case(
            "histogram 100 bins",
            SWEEP,
            series,
            lambda d: lambda: pyst.histogram(d[1], bins=100),
            lambda d: lambda: np.histogram(d[0], bins=100),
            extra={
                "polars": (
                    lambda d: lambda: d[2].hist(bin_count=100, include_category=False),
                    closed,
                )
            },
            compare=(
                _polars_histogram,
                "Polars' frame holds the right edges and the counts; edges within 1e-15 absolute, "
                "where pystat's linspace gives -2e-17 for NumPy's 0",
            ),
        ),
        _numpy_case(
            "histogram 100 bins range",
            SWEEP,
            edges,
            lambda d: lambda: pyst.histogram(d[1], bins=100, range=(-1.0, 1.0)),
            lambda d: lambda: np.histogram(d[0], bins=100, range=(-1.0, 1.0)),
            extra={
                "polars": (
                    lambda d: lambda: d[2].hist(bins=d[3].tolist(), include_category=False),
                    closed + "; the range given as its 101 edges",
                )
            },
            compare=(
                _polars_histogram,
                "Polars' frame holds the right edges and the counts; edges within 1e-15 absolute, "
                "where pystat's linspace gives -2e-17 for NumPy's 0",
            ),
        ),
        _numpy_case(
            "histogram explicit edges",
            SWEEP,
            edges,
            lambda d: lambda: pyst.histogram(d[1], bins=d[4]),
            lambda d: lambda: np.histogram(d[0], bins=d[3]),
            extra={
                "polars": (
                    lambda d: lambda: d[2].hist(bins=d[3].tolist(), include_category=False),
                    closed,
                )
            },
            compare=(
                _polars_histogram,
                "Polars' frame holds the right edges and the counts; edges within 1e-15 absolute, "
                "where pystat's linspace gives -2e-17 for NumPy's 0",
            ),
        ),
        _numpy_case(
            "histogram fd",
            SWEEP,
            series,
            lambda d: lambda: pyst.histogram(d[1], bins="fd"),
            lambda d: lambda: np.histogram(d[0], bins="fd"),
        ),
        _numpy_case(
            "histogram sturges",
            SWEEP,
            series,
            lambda d: lambda: pyst.histogram(d[1], bins="sturges"),
            lambda d: lambda: np.histogram(d[0], bins="sturges"),
        ),
        _numpy_case(
            "histogram scott",
            SWEEP,
            series,
            lambda d: lambda: pyst.histogram(d[1], bins="scott"),
            lambda d: lambda: np.histogram(d[0], bins="scott"),
        ),
        _numpy_case(
            "histogram 2-D joint",
            SWEEP,
            points,
            lambda d: lambda: pyst.histogram(d[1], bins=10),
            lambda d: lambda: np.histogramdd(d[0], bins=10),
            "np.histogramdd, NumPy's joint histogram of points in d coordinates",
            compare=(_joint_histogram, "np.histogramdd gives its counts as float64"),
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
        + _shape_cases()
        + _copy_cases()
        + _product_cases()
        + _statistics_cases()
    )
