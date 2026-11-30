# SPDX-License-Identifier: MIT
"""pystat.special over every function of the contract: dtypes, out=, and AccuracyWarning at the
edges of the guaranteed domain."""

import math
import warnings

import accuracy
import numpy as np
import pytest

import pystat as pyst
import refs
from pystat.warnings import AccuracyWarning

# Narrowing the sample points to float32, and float32 results that overflow, are intended here.
pytestmark = pytest.mark.filterwarnings(
    "ignore::pystat.warnings.CastWarning", "ignore:overflow encountered in cast:RuntimeWarning"
)

ENTRIES = refs.load_contracts(["special"])
TABLES = {e.name: e.table for e in ENTRIES}
REFERENCE_KINDS = (*refs.REFERENCE_KINDS, "exact")


def _base(name):
    return TABLES[name].get("extends", name)


def _key(table):
    """The call a contract entry describes: function, options, complex argument, and the inputs
    passed by keyword (as pairs of position and name)."""
    options = tuple(sorted(table.get("options", {}).items()))
    keywords = table.get("keyword_inputs", [])
    by_keyword = tuple((i, n) for i, n in enumerate(table["inputs"]) if n in keywords)
    return table["function"], options, table.get("argument"), by_keyword


def _output_index(table):
    output = table.get("output")
    return output if isinstance(output, int) else None


def _measured(entry):
    """True for an entry with a domain of its own: not a float32 variant, which shares the domain
    of its entry."""
    return entry.table.get("reference") in REFERENCE_KINDS and not refs.is_narrow(entry.table)


def _groups():
    """Per call: the boxes of the domain of each result (one domain per output index)."""
    groups = {}
    for e in ENTRIES:
        if not _measured(e):
            continue
        key = _key(e.table)
        domains = groups.setdefault(key, {})
        domains.setdefault(_output_index(e.table), {}).setdefault(_base(e.name), [])
    for e in ENTRIES:
        if not _measured(e):
            continue
        base = _base(e.name)
        boxes = [[d[i] for i in e.table["inputs"]] for d in e.table["domain"]]
        for domains in groups.values():
            for per_output in domains.values():
                if base in per_output:
                    per_output[base].extend(boxes)
    for key, domains in groups.items():
        for output, per_output in domains.items():
            # The kernels check one domain per result.
            assert len(per_output) == 1, (key, output, sorted(per_output))
    return {
        key: [next(iter(per_output.values())) for per_output in domains.values()]
        for key, domains in groups.items()
    }


GROUPS = _groups()
IDS = [
    f"{k[0].rsplit('.', 1)[1]}{dict(k[1]) or ''}{''.join(f'-{n}' for _, n in k[3])}"
    f"{'-complex' if k[2] else ''}"
    for k in GROUPS
]


def _inside(domains, point):
    return all(
        any(all(lo <= v <= hi for v, (lo, hi) in zip(point, box, strict=True)) for box in boxes)
        for boxes in domains
    )


def _middle(lo, hi):
    if lo == hi:
        return lo
    if lo > 0 and hi > 0:
        return math.sqrt(lo) * math.sqrt(hi)
    if lo < 0 and hi < 0:
        return -math.sqrt(-lo) * math.sqrt(-hi)
    return lo / 2 + hi / 2


def _split(key, values):
    """Positional and keyword arguments of the call `key` from one value per input."""
    by_keyword = dict(key[3])
    args = [v for i, v in enumerate(values) if i not in by_keyword]
    return args, {name: values[i] for i, name in by_keyword.items()}


def _call(key, point):
    function, options, argument, _ = key
    f = accuracy.resolve(function)
    args, kwargs = _split(key, list(point))
    if argument == "complex":
        args = [complex(args[0], args[1]), *args[2:]]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = f(*args, **kwargs, **dict(options))
    warned = any(issubclass(w.category, AccuracyWarning) for w in caught)
    parts = []
    for v in value if isinstance(value, tuple) else (value,):
        parts += [v.real, v.imag] if isinstance(v, complex) else [v]
    return parts, warned


@pytest.mark.parametrize("key", GROUPS, ids=IDS)
def test_silent_inside_the_guaranteed_domain(key):
    domains = GROUPS[key]
    checked = 0
    for boxes in domains:
        for box in boxes:
            point = [_middle(lo, hi) for lo, hi in box]
            if not _inside(domains, point):
                continue
            _, warned = _call(key, point)
            assert not warned, (key, point)
            checked += 1
    assert checked > 0


def _outside_candidates(domains):
    for boxes in domains:
        for box in boxes:
            middle = [_middle(lo, hi) for lo, hi in box]
            for i, (lo, hi) in enumerate(box):
                for bound in (lo, hi):
                    step = max(abs(bound) * 2.0**-20, 2.0**-20)
                    for v in (bound - step, bound + step, bound / 2, bound * 2):
                        point = list(middle)
                        point[i] = v
                        if all(math.isfinite(p) for p in point) and not _inside(domains, point):
                            yield point


# Functions whose guaranteed domain is their whole mathematical domain.
COMPLETE = {
    f"pystat.special.{name}"
    for name in (
        "erf",
        "erf_inv",
        "erfc_inv",
        "logit",
        "log_add_exp",
        "log_sub_exp",
        "si",
        "ci",
        "fresnel",
        "lambert_w",
        "elliptic_k",
        "elliptic_e",
    )
}


@pytest.mark.parametrize("key", GROUPS, ids=IDS)
def test_warns_just_outside_the_guaranteed_domain(key):
    found = 0
    for point in _outside_candidates(GROUPS[key]):
        parts, warned = _call(key, point)
        if any(math.isnan(p) for p in parts):
            continue  # outside the mathematical domain: nan without a warning
        assert warned, (key, point, parts)
        found += 1
    assert found > 0 or key[0] in COMPLETE, f"no point just outside the domain of {key}"


EXACT = [e for e in ENTRIES if e.table.get("reference") == "exact"]


@pytest.mark.parametrize("entry", EXACT, ids=[e.name for e in EXACT])
def test_exact_limits_are_infinite_and_silent(entry):
    key = _key(entry.table)
    for box in ([d[i] for i in entry.table["inputs"]] for d in entry.table["domain"]):
        for point in (
            [lo for lo, _ in box],
            [hi for _, hi in box],
            [_middle(lo, hi) for lo, hi in box],
        ):
            parts, warned = _call(key, point)
            # 0 where another rule of the function applies (x_log_y(0, 0) = 0).
            assert all(math.isinf(p) or p == 0 for p in parts), (entry.name, point, parts)
            assert not warned, (entry.name, point)


# --- dtypes and out= ------------------------------------------------------------------------------

REAL_KEYS = [k for k in GROUPS if k[2] is None and not k[0].endswith(("gcd", "lcm"))]
REAL_IDS = [i for k, i in zip(GROUPS, IDS, strict=True) if k in REAL_KEYS]


def _points(key, count=6):
    """`count` points inside the first box of the call's domain, per argument."""
    box = GROUPS[key][0][0]
    columns = []
    for lo, hi in box:
        if lo == hi:
            columns.append([lo] * count)
        elif lo > 0:
            columns.append([lo * (hi / lo) ** ((j + 0.5) / count) for j in range(count)])
        else:
            columns.append([lo + (hi - lo) * (j + 0.5) / count for j in range(count)])
    return columns


def _function(key):
    """The function of the call `key`, applied to one value per input."""
    f, options = accuracy.resolve(key[0]), dict(key[1])

    def call(*values, **extra):
        args, kwargs = _split(key, list(values))
        return f(*args, **kwargs, **options, **extra)

    return call


def _results(value):
    return list(value) if isinstance(value, tuple) else [value]


def _same(a, b):
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


def _float32_tolerance(key):
    """The float32 tolerance of the call's float32 kernel, or None where float32 results are the
    float64 results rounded once."""
    for e in ENTRIES:
        if refs.is_narrow(e.table) and _key(e.table) == key:
            return float(e.table["tolerance_ulp"])
    return None


@pytest.mark.parametrize("key", REAL_KEYS, ids=REAL_IDS)
def test_float32_is_the_float64_result_rounded_once_or_its_own_kernel(key):
    f = _function(key)
    single = [pyst.array(c).astype(pyst.float32) for c in _points(key)]
    with pyst.warnings.ignore(AccuracyWarning):
        narrow = _results(f(*single))
        wide = _results(f(*(a.astype(pyst.float64) for a in single)))
    tolerance = _float32_tolerance(key)
    for r, w in zip(narrow, wide, strict=True):
        assert r.dtype == pyst.float32
        rounded = np.asarray(w).astype(np.float32)
        if tolerance is None:
            assert _same(r, rounded)
        else:
            # Within the kernel's tolerance of the exact value, so within one more float32 ULP
            # of the float64 result rounded once.
            got = np.asarray(r)
            finite = np.isfinite(rounded)
            assert _same(got[~finite], rounded[~finite])
            gap = np.abs(got[finite].astype(np.float64) - rounded[finite].astype(np.float64))
            assert np.all(gap <= (tolerance + 1) * np.spacing(np.abs(rounded[finite])))


@pytest.mark.parametrize("key", REAL_KEYS, ids=REAL_IDS)
@pytest.mark.parametrize("dtype", [pyst.bool, pyst.uint8, pyst.int32, pyst.int64])
def test_integer_and_bool_input_gives_float64(key, dtype):
    f = _function(key)
    values = [1, 2, 3] if dtype != pyst.bool else [0, 1, 1]
    n = len(GROUPS[key][0][0])
    with pyst.warnings.ignore(AccuracyWarning):
        exact = _results(f(*(pyst.array(values, dtype=dtype),) * n))
        wide = _results(f(*(pyst.array([float(v) for v in values]),) * n))
    for r, w in zip(exact, wide, strict=True):
        assert r.dtype == pyst.float64
        assert _same(r, w)


@pytest.mark.parametrize("key", REAL_KEYS, ids=REAL_IDS)
def test_out_receives_the_result(key):
    f = _function(key)
    args = [pyst.array(c) for c in _points(key)]
    with pyst.warnings.ignore(AccuracyWarning):
        expected = _results(f(*args))
        outs = [pyst.zeros(r.shape) for r in expected]
        out = tuple(outs) if len(outs) > 1 else outs[0]
        returned = f(*args, out=out)
        assert returned is out
        for o, e in zip(outs, expected, strict=True):
            assert _same(o, e)
        # A float32 out takes the float32 result.
        single = [a.astype(pyst.float32) for a in args]
        outs32 = [pyst.zeros(r.shape).astype(pyst.float32) for r in expected]
        f(*single, out=tuple(outs32) if len(outs32) > 1 else outs32[0])
        for o, e in zip(outs32, _results(f(*single)), strict=True):
            assert _same(o, e)


def test_out_may_be_an_argument_or_overlap_one():
    S = pyst.special
    x = pyst.linspace(-3.0, 3.0, 100_001)
    expected = np.asarray(S.erf(x))
    y = x.copy()
    assert S.erf(y, out=y) is y
    assert _same(y, expected)
    # Shifted views of one buffer give the same result as separate arrays.
    z = x.copy()
    S.erf(z[:-1], out=z[1:])
    assert _same(np.asarray(z)[1:], expected[:-1])
    w = x.copy()
    with pyst.warnings.ignore(AccuracyWarning):
        S.log_add_exp(w[1:], w[:-1], out=w[:-1])
        assert _same(np.asarray(w)[:-1], np.asarray(S.log_add_exp(x[1:], x[:-1])))


def test_out_errors():
    S = pyst.special
    x = pyst.array([0.5, 1.5])
    with pytest.raises(
        ValueError, match=r"^erf: out must have the result's shape and dtype float64"
    ):
        S.erf(x, out=pyst.zeros(3))
    with pytest.raises(ValueError, match="out must have the result's shape and dtype float64"):
        S.erf(x, out=pyst.zeros(2).astype(pyst.float32))
    with pytest.raises(TypeError, match="out must be a tuple of 2 arrays"):
        S.fresnel(x, out=pyst.zeros(2))
    with pytest.raises(TypeError, match="out must be a tuple of 3 arrays"):
        S.jacobi_elliptic(x, 0.5, out=(pyst.zeros(2), pyst.zeros(2)))
    shared = pyst.zeros(2)
    with pytest.raises(ValueError, match="share memory"):
        S.fresnel(x, out=(shared, shared))
    with pytest.raises(TypeError, match="out must be a pystat.ndarray"):
        S.erf(x, out=[0.0, 0.0])


COMPLEX_KEYS = sorted({k for k in GROUPS if k[2] == "complex"})


@pytest.mark.parametrize("key", COMPLEX_KEYS, ids=[str(k) for k in COMPLEX_KEYS])
def test_complex64_is_the_complex128_result_rounded_once(key):
    f = _function(key)
    re, im = _points(key)[:2]
    z = pyst.array([complex(a, b) for a, b in zip(re, im, strict=True)])
    with pyst.warnings.ignore(pyst.warnings.CastWarning):
        single = z.astype(pyst.complex64)
    narrow = f(single)
    wide = f(single.astype(pyst.complex128))
    assert narrow.dtype == pyst.complex64
    with np.errstate(over="ignore"):
        assert _same(narrow, np.asarray(wide).astype(np.complex64))
    out = pyst.zeros(z.shape).astype(pyst.complex128)
    assert f(z, out=out) is out and _same(out, f(z))


def test_every_public_function_is_covered():
    S = pyst.special
    called = {k[0].rsplit(".", 1)[1] for k in GROUPS if k[0].startswith("pystat.special.")}
    assert set(S.__all__) - called == {"gcd", "lcm", "results"}
