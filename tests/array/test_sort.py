# SPDX-License-Identifier: MIT
"""Sorting, searching, unique values, sets, hashing, counting, histograms, quantiles, closeness."""

import math
import statistics

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import pystat as pyst

METHODS = [
    "inverted_cdf",
    "averaged_inverted_cdf",
    "closest_observation",
    "interpolated_inverted_cdf",
    "hazen",
    "weibull",
    "linear",
    "median_unbiased",
    "normal_unbiased",
]


def values(x):
    return x.to_numpy().tolist()


def test_sort_places_nan_last_in_both_orders():
    x = pyst.array([3.0, math.nan, 1.0])
    assert values(pyst.sort(x))[:2] == [1.0, 3.0] and math.isnan(values(pyst.sort(x))[2])
    assert values(pyst.sort(x, descending=True))[:2] == [3.0, 1.0]
    assert values(pyst.sort(pyst.array([1 + 2j, 1 + 1j, 0 + 5j]))) == [5j, 1 + 1j, 1 + 2j]


@given(st.lists(st.integers(min_value=-5, max_value=5), max_size=60))
def test_argsort_is_stable(data):
    if not data:
        return
    idx = values(pyst.argsort(pyst.array(data)))
    assert idx == sorted(range(len(data)), key=lambda i: data[i])


def test_argsort_with_several_keys():
    primary, secondary = pyst.array([1, 0, 1, 0]), pyst.array([9, 8, 7, 6])
    assert values(pyst.lexical_argsort((primary, secondary))) == [3, 1, 2, 0]
    assert values(pyst.argsort(primary, descending=True)) == [0, 2, 1, 3]


def test_partition_and_searchsorted():
    part = values(pyst.partition(pyst.array([5, 1, 4, 2, 3]), 2))
    assert part[2] == 3 and set(part[:2]) == {1, 2}
    assert values(pyst.searchsorted(pyst.arange(0, 5), pyst.array([2, 2]), side="left")) == [2, 2]
    assert values(pyst.searchsorted(pyst.arange(0, 5), pyst.array([2, 2]), side="right")) == [3, 3]


def test_unique_options():
    x = pyst.array([3, 1, 3, 2, 1])
    assert values(pyst.unique(x)) == [1, 2, 3]
    u, first, inverse, counts = pyst.unique(
        x, order="first", return_indices=True, return_inverse=True, return_counts=True
    )
    assert values(u) == [3, 1, 2] and values(first) == [0, 1, 3]
    assert values(inverse) == [0, 1, 0, 2, 1] and values(counts) == [2, 2, 1]
    assert len(values(pyst.unique(pyst.array([math.nan, math.nan, 0.0, -0.0])))) == 2


def test_set_operations():
    assert values(pyst.isin(pyst.arange(0, 4), pyst.array([1, 3]))) == [False, True, False, True]
    assert values(pyst.set_union(pyst.array([3, 1]), pyst.array([2, 3]))) == [1, 2, 3]
    common, ia, ib = pyst.set_intersection(
        pyst.array([5, 3, 1]), pyst.array([1, 5]), return_indices=True
    )
    assert values(common) == [1, 5] and values(ia) == [2, 0] and values(ib) == [0, 1]
    assert values(pyst.set_difference(pyst.arange(0, 5), pyst.array([1, 4]))) == [0, 2, 3]


def test_hash_values_treats_signed_zero_and_nans_as_equal():
    h = values(pyst.hash_values((pyst.array([0.0, -0.0, math.nan, -math.nan]),)))
    assert h[0] == h[1] and h[2] == h[3] and h[0] != h[2]
    assert values(pyst.hash_values((pyst.arange(0, 3),), seed=1)) != values(
        pyst.hash_values((pyst.arange(0, 3),))
    )


def test_bincount():
    assert values(pyst.bincount(pyst.array([0, 2, 2]))) == [1, 0, 2]
    assert values(pyst.bincount(pyst.array([1]), length=3)) == [0, 1, 0]
    w = pyst.array([[1.0, 2.0], [3.0, 4.0]])
    assert values(pyst.bincount(pyst.array([1, 1]), weights=w)) == [[0.0, 0.0], [4.0, 6.0]]
    with pytest.raises(ValueError, match="non-negative"):
        pyst.bincount(pyst.array([-1]))


def test_histogram():
    counts, edges = pyst.histogram(pyst.array([0.0, 0.5, 1.0, 1.0, 2.0]), bins=2)
    assert values(counts) == [2, 3] and values(edges) == [0.0, 1.0, 2.0]
    dens, _ = pyst.histogram(pyst.array([0.0, 1.0]), bins=2, density=True)
    assert sum(values(dens)) * 0.5 == pytest.approx(1.0)
    joint, (ex, ey) = pyst.histogram(
        pyst.stack((pyst.array([0.0, 1.0]), pyst.array([1.0, 0.0])), axis=1), bins=2
    )
    assert values(joint) == [[0, 1], [1, 0]]


RULES = ["sturges", "fd", "scott"]


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("bounds", [None, (-1.0, 2.0)])
def test_histogram_bin_rules_match_numpy(rule, bounds):
    g = np.random.default_rng(11)
    samples = [
        g.standard_normal(1000),
        g.exponential(size=37),
        g.standard_cauchy(500),
        g.integers(0, 5, 200) * 1.0,
        np.array([3.0]),
    ]
    for a in samples:
        expected = np.histogram_bin_edges(a, bins=rule, range=bounds)
        counts, edges = pyst.histogram(pyst.asarray(a), bins=rule, range=bounds)
        e = edges.to_numpy()
        assert e.shape == expected.shape
        assert np.allclose(e, expected, rtol=0, atol=1e-14 * (expected[-1] - expected[0]))
        assert values(counts) == np.histogram(a, bins=expected)[0].tolist()


def test_histogram_bin_rule_edges():
    # Sturges: ceil(log2(8) + 1) = 4 bins over the data.
    _, edges = pyst.histogram(pyst.arange(0, 8.0), bins="sturges")
    assert values(edges) == [0.0, 1.75, 3.5, 5.25, 7.0]
    # Constant data and a zero spread give one bin; nan is not part of the sample.
    _, edges = pyst.histogram(pyst.array([2.0, 2.0, math.nan]), bins="scott")
    assert values(edges) == [1.5, 2.5]
    _, edges = pyst.histogram(pyst.array([0.0, 1.0, 1.0, 1.0, 1.0, 2.0]), bins="fd")
    assert values(edges) == [0.0, 2.0]
    # No value inside range: one bin over range.
    counts, edges = pyst.histogram(pyst.array([5.0, 6.0]), bins="fd", range=(0.0, 1.0))
    assert values(edges) == [0.0, 1.0] and values(counts) == [0]
    # A joint histogram applies a rule per coordinate; rules and counts mix.
    g = np.random.default_rng(2)
    a = np.stack((g.standard_normal(400), g.uniform(size=400)), axis=1)
    counts, (ex, ey) = pyst.histogram(pyst.asarray(a), bins=("fd", 3))
    assert ex.shape == np.histogram_bin_edges(a[:, 0], bins="fd").shape and ey.shape == (4,)
    _, (sx, sy) = pyst.histogram(pyst.asarray(a), bins="scott")
    assert sy.shape == np.histogram_bin_edges(a[:, 1], bins="scott").shape
    assert pyst.sum(counts) == 400


def test_histogram_bin_rule_errors():
    x = pyst.array([0.0, 1.0, 2.0])
    with pytest.raises(
        ValueError, match='^histogram: bins must be "sturges", "fd" or "scott", got "auto"'
    ):
        pyst.histogram(x, bins="auto")
    with pytest.raises(ValueError, match="^histogram: a bin rule estimates the width"):
        pyst.histogram(x, bins="fd", weights=pyst.array([1.0, 1.0, 2.0]))
    with pytest.raises(ValueError, match="^histogram: the data span inf"):
        pyst.histogram(pyst.array([0.0, math.inf]), bins="sturges")


def test_histogram_bin_rules_are_thread_independent():
    a = pyst.asarray(np.random.default_rng(4).standard_normal(300_001))
    before = pyst.get_num_threads()
    try:
        results = []
        for threads in (1, 3, 10):
            pyst.set_num_threads(threads)
            results.append([pyst.histogram(a, bins=r)[1].to_numpy().tobytes() for r in RULES])
    finally:
        pyst.set_num_threads(before)
    assert results[0] == results[1] == results[2]


@pytest.mark.parametrize("method", METHODS)
def test_quantile_methods_on_known_sample(method):
    expected = {
        "inverted_cdf": 2.0,
        "averaged_inverted_cdf": 2.0,
        "closest_observation": 1.0,
        "interpolated_inverted_cdf": 1.4,
        "hazen": 1.9,
        "weibull": 1.7,
        "linear": 2.1,
        "median_unbiased": 11 / 6,
        "normal_unbiased": 1.85,
    }[method]
    x = pyst.array([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0])
    assert pyst.quantile(x, 0.3, method=method) == pytest.approx(expected, rel=1e-12)


@given(
    st.lists(st.floats(allow_nan=False, allow_infinity=False, width=32), min_size=1, max_size=50)
)
def test_median_matches_statistics(data):
    assert pyst.median(pyst.array(data)) == pytest.approx(statistics.median(data), rel=1e-12)


def test_quantile_shapes_and_policies():
    x = pyst.arange(0, 12.0).reshape((3, 4))
    assert pyst.quantile(x, pyst.array([0.0, 1.0]), axis=1).shape == (2, 3)
    assert pyst.quantile(x, 0.5, axis=0, keepdims=True).shape == (1, 4)
    y = pyst.array([1.0, math.nan, 3.0])
    assert math.isnan(pyst.median(y))
    assert pyst.median(y, nan="omit") == 2.0
    with pytest.raises(ValueError, match="q must be in"):
        pyst.quantile(x, 1.5)
    w = pyst.array([1.0, 1.0, 10.0])
    assert pyst.median(pyst.array([1.0, 2.0, 3.0]), weights=w) == 3.0


@pytest.mark.parametrize("function", ["quantile", "median"])
def test_quantile_and_median_out(function):
    a = np.random.default_rng(3).standard_normal((5, 7))

    def call(x, **options):
        if function == "quantile":
            return pyst.quantile(x, pyst.array([0.25, 0.75]), method="hazen", **options)
        return pyst.median(x, **options)

    expected = call(pyst.asarray(a), axis=0).to_numpy()
    shape = expected.shape
    out = pyst.zeros(shape)
    assert call(pyst.asarray(a), axis=0, out=out) is out
    assert out.to_numpy().tobytes() == expected.tobytes()
    # A strided out: every other column of a wider array.
    wide = pyst.zeros((*shape[:-1], 2 * shape[-1]))
    strided = wide[..., ::2]
    assert call(pyst.asarray(a), axis=0, out=strided) is strided
    assert wide.to_numpy()[..., ::2].tobytes() == expected.tobytes()
    assert not wide.to_numpy()[..., 1::2].any()
    # out overlapping the input gives the result of a separate array.
    y = pyst.asarray(a.copy())
    target = y[0] if function == "median" else y[0:2]
    call(y, axis=0, out=target)
    assert y.to_numpy()[: len(expected) if expected.ndim == 2 else 1].tobytes() == (
        expected.tobytes()
    )
    # Shape, dtype and type errors; an error leaves out untouched.
    with pytest.raises(ValueError, match=r"\(shape \((2,)?\)\), got shape \(1,\)"):
        call(pyst.asarray(a), out=pyst.zeros(1))
    with pytest.raises(ValueError, match="got shape .* and dtype float32"):
        call(pyst.asarray(a), axis=0, out=pyst.zeros(shape, dtype=pyst.float32))
    with pytest.raises(TypeError, match="out must be a pystat.ndarray"):
        call(pyst.asarray(a), axis=0, out=np.zeros(shape))
    kept = pyst.full(shape, 7.0)
    with_nan = a.copy()
    with_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="nan"):
        call(pyst.asarray(with_nan), axis=0, nan="raise", out=kept)
    assert kept.to_numpy().tolist() == np.full(shape, 7.0).tolist()


def test_isclose_is_symmetric():
    a, b = pyst.array([1.0, 100.0]), pyst.array([1.0 + 1e-10, 101.0])
    assert values(pyst.isclose(a, b)) == values(pyst.isclose(b, a)) == [True, False]
    assert values(pyst.isclose(a, b, rtol=0.02)) == [True, True]
    assert pyst.allclose(pyst.array([0.0]), pyst.array([1e-300]), atol=1e-200)
    with pytest.raises(ValueError, match="same shape"):
        pyst.allclose(pyst.zeros(2), pyst.zeros(3))


def _close(p, q, rtol, atol, equal_nan):
    if math.isnan(p) or math.isnan(q):
        return equal_nan and math.isnan(p) and math.isnan(q)
    if p == q:
        return True
    diff = abs(p - q)
    return math.isfinite(diff) and diff <= max(rtol * max(abs(p), abs(q)), atol)


@pytest.mark.parametrize("rtol, atol", [(1e-9, 0.0), (1e-5, 1e-8), (0.0, 0.0), (math.inf, 0.0)])
@pytest.mark.parametrize("equal_nan", [False, True])
def test_isclose_lanes_match_the_definition(rtol, atol, equal_nan):
    special = [0.0, -0.0, 1.0, -1.0, math.inf, -math.inf, math.nan, 5e-324, 1e308, 1e-8, 2e-8]
    g = np.random.default_rng(4)
    # 37 pairs: whole vectors of 16 and a tail, so both the vector loop and the scalar tail run.
    a = g.choice(special, 37)
    b = g.choice(special, 37)
    b[::4] = a[::4] * (1 + 1e-9)
    expect = [_close(p, q, rtol, atol, equal_nan) for p, q in zip(a, b, strict=True)]
    x, y = pyst.asarray(a), pyst.asarray(b)
    got = pyst.isclose(x, y, rtol=rtol, atol=atol, equal_nan=equal_nan)
    assert values(got) == expect
    assert pyst.allclose(x, y, rtol=rtol, atol=atol, equal_nan=equal_nan) == all(expect)
    # One operand broadcast, and strided operands and output.
    for s in special:
        row = [_close(p, s, rtol, atol, equal_nan) for p in a]
        assert values(pyst.isclose(x, s, rtol=rtol, atol=atol, equal_nan=equal_nan)) == row
    out = pyst.zeros((74,), dtype=pyst.bool)
    pyst.isclose(
        pyst.asarray(np.repeat(a, 2))[::2],
        y,
        rtol=rtol,
        atol=atol,
        equal_nan=equal_nan,
        out=out[::2],
    )
    assert values(out)[::2] == expect and not any(values(out)[1::2])


def test_allclose_stops_at_a_difference_and_isclose_out_overlaps():
    a = pyst.zeros((300_000,))
    b = pyst.asarray(np.r_[np.zeros(299_999), 1.0])
    assert pyst.allclose(a, a) and not pyst.allclose(a, b) and not pyst.allclose(b, a)
    # An out that shares memory with an operand gets the flags of the operands before writing.
    raw = np.zeros(16)
    raw[:2] = [1.0, 2.0]
    whole = pyst.asarray(raw)
    flags = pyst.asarray(raw.view(np.bool_))[:16]
    pyst.isclose(whole[:16], pyst.asarray(np.r_[1.0, 3.0, np.zeros(14)]), out=flags)
    assert values(flags) == [True, False] + [True] * 14


SORT_DTYPES = ["bool", "uint8", "int32", "int64", "float32", "float64"]


def _sample(dtype, n, seed):
    g = np.random.default_rng(seed)
    if dtype == "bool":
        return g.random(n) < 0.5
    if dtype in ("uint8", "int32", "int64"):
        info = np.iinfo(dtype)
        # Few distinct values in half the cases, so that ties occur.
        high = info.max if seed % 2 else 7
        return g.integers(info.min if seed % 2 else 0, high, n, dtype=dtype)
    a = g.standard_normal(n).astype(dtype)
    a[g.random(n) < 0.05] = np.nan
    a[g.random(n) < 0.05] = 0.0
    a[g.random(n) < 0.05] = -0.0
    a[g.random(n) < 0.05] = np.inf
    a[: n // 3] = np.round(a[: n // 3])
    return a


def _stable_order(a, descending):
    """Stable argsort with nan last in both directions, zeros of either sign equal."""
    keys = a.astype(np.float64) if a.dtype.kind == "f" else a.astype(np.int64)
    nan = np.isnan(keys) if a.dtype.kind == "f" else np.zeros(len(a), bool)
    if descending:
        keys = -keys
    return np.lexsort((np.arange(len(a)), np.where(nan, 0, keys), nan))


@pytest.mark.parametrize("dtype", SORT_DTYPES)
@pytest.mark.parametrize("n", [0, 1, 5, 255, 256, 3000, 140000])
@pytest.mark.parametrize("descending", [False, True])
def test_radix_sort_against_reference(dtype, n, descending):
    for seed in (1, 2):
        a = _sample(dtype, n, seed)
        x = pyst.asarray(a)
        order = _stable_order(a, descending)
        got = pyst.argsort(x, descending=descending).to_numpy()
        assert np.array_equal(got, order)
        got = pyst.argsort(x, descending=descending, stable=False).to_numpy()
        assert np.array_equal(got, order)
        values = pyst.sort(x, descending=descending).to_numpy()
        want = a[order]
        if a.dtype.kind == "f":
            # Zeros keep their input order, so sort equals the stable permutation bit for bit.
            same = (values == want) & (np.signbit(values) == np.signbit(want))
            same |= np.isnan(values) & np.isnan(want)
        else:
            same = values == want
        assert same.all()


@pytest.mark.parametrize("dtype", SORT_DTYPES)
def test_radix_sort_along_axes(dtype):
    a = _sample(dtype, 600, 3).reshape((20, 30))
    for axis in (0, 1):
        got = pyst.argsort(pyst.asarray(a), axis=axis).to_numpy()
        want = np.apply_along_axis(lambda r: _stable_order(r, False), axis, a)
        assert np.array_equal(got, want)


def test_lexical_argsort_mixed_dtypes():
    g = np.random.default_rng(5)
    k1 = g.integers(0, 3, 5000)
    k2 = g.standard_normal(5000).astype(np.float32)
    k2[::7] = np.nan
    got = pyst.lexical_argsort((pyst.asarray(k1), pyst.asarray(k2))).to_numpy()
    nan = np.isnan(k2)
    want = np.lexsort((np.arange(5000), np.where(nan, 0, k2), nan, k1))
    assert np.array_equal(got, want)


def _first_order(a):
    """Distinct values in order of first appearance, with first indices, counts and codes."""
    keys = [("nan",) if isinstance(v, float) and math.isnan(v) else (v + 0,) for v in a.tolist()]
    first, codes, number = {}, [], {}
    for i, k in enumerate(keys):
        if k not in number:
            number[k] = len(first)
            first[k] = i
        codes.append(number[k])
    index = np.array(list(first.values()), dtype=np.int64)
    counts = np.bincount(np.array(codes, dtype=np.int64), minlength=len(index))
    return index, counts, np.array(codes, dtype=np.int64)


@pytest.mark.parametrize("dtype", SORT_DTYPES)
@pytest.mark.parametrize("n", [1, 300, 20000])
def test_unique_against_reference(dtype, n):
    for seed in (1, 2):
        a = _sample(dtype, n, seed)
        x = pyst.asarray(a)
        index, counts, codes = _first_order(a)
        v, i, inv, c = pyst.unique(
            x, order="first", return_indices=True, return_inverse=True, return_counts=True
        )
        assert np.array_equal(i.to_numpy(), index)
        assert np.array_equal(c.to_numpy(), counts)
        assert np.array_equal(inv.to_numpy(), codes)
        assert np.array_equal(v.to_numpy(), a[index], equal_nan=a.dtype.kind == "f")
        assert np.array_equal(
            pyst.unique(x, order="first").to_numpy(), a[index], equal_nan=a.dtype.kind == "f"
        )
        order = _stable_order(a[index], False)
        v, c = pyst.unique(x, return_counts=True)
        assert np.array_equal(v.to_numpy(), a[index][order], equal_nan=a.dtype.kind == "f")
        assert np.array_equal(c.to_numpy(), counts[order])
        v, i, inv = pyst.unique(x, return_indices=True, return_inverse=True)
        assert np.array_equal(i.to_numpy(), index[order])
        rank = np.empty(len(order), dtype=np.int64)
        rank[order] = np.arange(len(order))
        assert np.array_equal(inv.to_numpy(), rank[codes])


@pytest.mark.parametrize("dtype", ["int32", "int64", "float32", "float64"])
@pytest.mark.parametrize("n", [2000, 300000])
def test_unique_of_few_distinct_values(dtype, n):
    # A few hundred distinct values spread over a wide range: counted by hashing. The first zero
    # and the first nan in input order represent theirs.
    g = np.random.default_rng(3)
    if dtype.startswith("int"):
        pool = g.integers(np.iinfo(dtype).min, np.iinfo(dtype).max, 200, dtype=dtype)
    else:
        pool = g.standard_normal(200).astype(dtype)
        pool[:4] = [0.0, -0.0, np.nan, -np.nan]
    a = pool[g.integers(0, len(pool), n)]
    index, counts, _ = _first_order(a)
    order = _stable_order(a[index], False)
    before = pyst.get_num_threads()
    try:
        for threads in (1, 3, 10):
            pyst.set_num_threads(threads)
            v, c = pyst.unique(pyst.asarray(a), return_counts=True)
            expected = a[index][order]
            assert v.to_numpy().tobytes() == expected.tobytes()
            assert np.array_equal(c.to_numpy(), counts[order])
    finally:
        pyst.set_num_threads(before)


def _element_key(v):
    """The sort key of one element: nan last and all nan equal, zeros of either sign equal."""
    if isinstance(v, str):
        return (False, v.encode())
    if isinstance(v, complex):
        nan = math.isnan(v.real) or math.isnan(v.imag)
        return (nan, 0.0, 0.0) if nan else (False, v.real + 0.0, v.imag + 0.0)
    if isinstance(v, float) and math.isnan(v):
        return (True, 0)
    return (False, v + 0)


def _unique_along_reference(a, axis, first_order):
    """First index, counts, codes and the sub-arrays of a lexical (or first-appearance) unique."""
    moved = np.moveaxis(a, axis, 0)
    keys = [tuple(_element_key(v) for v in moved[i].ravel().tolist()) for i in range(len(moved))]
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    ordered = list(groups.items()) if first_order else sorted(groups.items())
    index = np.array([members[0] for _, members in ordered], dtype=np.int64)
    counts = np.array([len(members) for _, members in ordered], dtype=np.int64)
    codes = np.empty(len(keys), dtype=np.int64)
    for g, (_, members) in enumerate(ordered):
        codes[members] = g
    return index, counts, codes, np.take(a, index, axis=axis)


def _axis_sample(dtype, shape, seed):
    g = np.random.default_rng(seed)
    n = math.prod(shape)
    if dtype == "string":
        words = np.array(["", "ab", "long text past twelve bytes"])
        return words[g.integers(0, 3, n)].reshape(shape)
    if dtype == "complex128":
        parts = np.array([0.0, -0.0, 1.0, np.nan])
        return (parts[g.integers(0, 4, n)] + 1j * parts[g.integers(0, 3, n)]).reshape(shape)
    a = _sample(dtype, n, 2)
    if dtype in ("uint8", "int32", "int64"):
        a = (a % 3).astype(dtype)
    elif dtype != "bool":
        a = np.array([0.0, -0.0, 1.5, np.nan], dtype=dtype)[g.integers(0, 4, n)]
    return a.reshape(shape)


@pytest.mark.parametrize("dtype", [*SORT_DTYPES, "complex128", "string"])
@pytest.mark.parametrize(
    "shape, axis",
    [
        ((40, 1), 0),
        ((60, 3), 0),
        ((3, 60), 1),
        ((50, 8), 0),
        ((50, 9), 0),
        ((30, 20), 0),
        ((4, 25, 2), 1),
        ((5, 3, 30), 2),
        ((0, 3), 0),
        ((3, 0), 0),
        ((3, 0), 1),
    ],
)
@pytest.mark.parametrize("first_order", [False, True])
def test_unique_along_axis_against_reference(dtype, shape, axis, first_order):
    a = _axis_sample(dtype, shape, 7)
    if dtype != "string":
        x = pyst.asarray(a)
    elif a.size:
        x = pyst.array(a.tolist())
    else:
        x = pyst.full(shape, "", dtype=pyst.string)
    index, counts, codes, sub = _unique_along_reference(a, axis, first_order)
    order = "first" if first_order else "sorted"
    v, i, inv, c = pyst.unique(
        x, axis=axis, order=order, return_indices=True, return_inverse=True, return_counts=True
    )
    assert np.array_equal(i.to_numpy(), index)
    assert np.array_equal(c.to_numpy(), counts)
    assert np.array_equal(inv.to_numpy(), codes)
    if dtype == "string":
        assert v.shape == sub.shape and v.reshape(-1).to_numpy().tolist() == sub.ravel().tolist()
    else:
        assert np.array_equal(v.to_numpy(), sub, equal_nan=True)
    plain = pyst.unique(x, axis=axis, order=order)
    assert plain.shape == v.shape


def test_unique_along_axis_options():
    x = pyst.array([[1, 2], [0, 5], [1, 2], [0, 4]])
    assert values(pyst.unique(x, axis=0)) == [[0, 4], [0, 5], [1, 2]]
    assert values(pyst.unique(x, axis=-2, order="first")) == [[1, 2], [0, 5], [0, 4]]
    assert values(pyst.unique(x, axis=1)) == [[1, 2], [0, 5], [1, 2], [0, 4]]
    with pytest.raises(ValueError, match="axis"):
        pyst.unique(x, axis=2)
    with pytest.raises(TypeError):
        pyst.unique(x, axis=(0,))


def test_unique_along_axis_is_thread_independent():
    g = np.random.default_rng(5)
    a = g.integers(0, 4, (300_000, 3))
    x = pyst.asarray(a)
    results = []
    before = pyst.get_num_threads()
    try:
        for threads in (1, 3, 10):
            pyst.set_num_threads(threads)
            results.append([r.to_numpy() for r in pyst.unique(x, axis=0, return_inverse=True)])
    finally:
        pyst.set_num_threads(before)
    for r in results[1:]:
        assert all(np.array_equal(p, q) for p, q in zip(r, results[0], strict=True))


@pytest.mark.parametrize("dtype", SORT_DTYPES)
def test_isin_against_reference(dtype):
    for seed in (1, 2):
        a = _sample(dtype, 3000, seed)
        b = _sample(dtype, 500, seed + 10)
        got = pyst.isin(pyst.asarray(a), pyst.asarray(b)).to_numpy()
        want = np.isin(a, b)
        if a.dtype.kind == "f":
            want |= np.isnan(a) & np.isnan(b).any()
        assert np.array_equal(got, want)


def _stable_sorted(a, descending):
    """The stable sort of the conventions: nan last in input order, zeros of either sign equal."""
    if a.dtype.kind == "f":
        nan = np.isnan(a)
        rest = a[~nan]
        order = np.argsort(-rest if descending else rest, kind="stable")
        return np.concatenate([rest[order], a[nan]])
    key = a.astype(np.int64)
    return a[np.argsort(-key if descending else key, kind="stable")]


@pytest.mark.parametrize("threads", [1, 3, 10])
@pytest.mark.parametrize("n", [2, 300, 5000, 300000])
@pytest.mark.parametrize("dtype", ["float64", "float32", "int64", "uint8", "bool"])
def test_sort_of_ordered_and_few_distinct_data(threads, n, dtype):
    rng = np.random.default_rng(11)
    few = rng.integers(-5, 6, n).astype(dtype)
    data = {"few": few, "sorted": np.sort(few), "reversed": np.sort(few)[::-1].copy()}
    if dtype.startswith("float"):
        signed = few.copy()
        zeros = signed == 0
        signed[zeros] = np.where(rng.random(n) < 0.5, -0.0, 0.0)[zeros]
        data["signed zeros"] = signed
        data["sorted signed zeros"] = np.sort(signed)
        data["reversed signed zeros"] = np.sort(signed)[::-1].copy()
        with_nan = signed.copy()
        with_nan[rng.random(n) < 0.05] = np.nan
        data["with nan"] = with_nan
    before = pyst.get_num_threads()
    pyst.set_num_threads(threads)
    try:
        for name, a in data.items():
            for descending in (False, True):
                got = pyst.sort(pyst.asarray(a).copy(), descending=descending).to_numpy()
                want = _stable_sorted(a, descending)
                assert got.view(np.uint8).tolist() == want.view(np.uint8).tolist(), name
    finally:
        pyst.set_num_threads(before)


@pytest.mark.parametrize("n", [5, 63, 64, 1000, 4097, 65535, 65537, 200001])
@pytest.mark.parametrize("values", ["distinct", "few", "equal"])
def test_quantiles_against_sorted_values(n, values):
    # Lengths across the stack path, the direct selection and the sampled brackets; many equal
    # keys exercise the split that separates the keys equal to the pivot.
    g = np.random.default_rng(n)
    if values == "distinct":
        x = g.standard_normal(n)
    elif values == "few":
        x = g.integers(0, 5, n).astype(np.float64)
    else:
        x = np.full(n, 2.5)
    q = np.array([0.0, 0.001, 0.3, 0.5, 0.77, 1.0])
    expected = np.quantile(x, q, method="inverted_cdf")
    ours = pyst.quantile(pyst.asarray(x), pyst.asarray(q), method="inverted_cdf")
    np.testing.assert_array_equal(ours.to_numpy(), expected)
    assert pyst.median(pyst.asarray(x)) == np.median(x)


@pytest.mark.parametrize("n", [300, 3000, 70000])
@pytest.mark.parametrize("values", ["distinct", "few", "equal", "nan"])
def test_partition_near_the_ends_is_the_stable_split(n, values):
    # Ranks within the near-end lists and just beyond them; above the short sorts, the
    # arrangement is the stable split around the element of rank k in the order (value,
    # position), nan last.
    g = np.random.default_rng(n)
    if values == "distinct":
        x = g.standard_normal(n)
    elif values == "few":
        x = g.integers(0, 3, n).astype(np.float64)
    elif values == "equal":
        x = np.full(n, -0.0)
    else:
        x = np.where(g.random(n) < 0.3, np.nan, g.standard_normal(n))
    order = np.lexsort((np.arange(n), np.where(np.isnan(x), np.inf, x), np.isnan(x)))
    for k in sorted({0, 3, 15, 16, 17, n - 18, n - 17, n - 16, n - 4, n - 1}):
        if not 0 <= k < n:
            continue
        pivot = order[k]
        before = [i for i in order[:k]]
        after = [i for i in order[k + 1 :]]
        expected = sorted(before) + [pivot] + sorted(after)
        got = pyst.argpartition(pyst.asarray(x), k).to_numpy().tolist()
        assert got == expected
        np.testing.assert_array_equal(pyst.partition(pyst.asarray(x), k).to_numpy(), x[expected])


@pytest.mark.parametrize("threads", [1, 3, 10])
@pytest.mark.parametrize("n", [40000, 140000, 1100000])
@pytest.mark.parametrize("dtype", ["float64", "float32", "int64", "int32"])
def test_sort_and_argsort_of_many_distinct_values(threads, n, dtype):
    # Sizes of the bucketed parallel sort, with clusters of equal keys around the splitters.
    rng = np.random.default_rng(n)
    a = rng.standard_normal(n) * 1e6
    a[rng.random(n) < 0.1] = 7.0
    a = a.astype(dtype)
    if dtype.startswith("float"):
        a[rng.random(n) < 0.01] = np.nan
        a[rng.random(n) < 0.01] = -0.0
    before = pyst.get_num_threads()
    pyst.set_num_threads(threads)
    try:
        for descending in (False, True):
            got = pyst.sort(pyst.asarray(a), descending=descending).to_numpy()
            want = _stable_sorted(a, descending)
            assert got.view(np.uint8).tolist() == want.view(np.uint8).tolist()
        order = pyst.argsort(pyst.asarray(a)).to_numpy()
        key = np.where(np.isnan(a), np.inf, a) if dtype.startswith("float") else a
        nan = np.isnan(a) if dtype.startswith("float") else np.zeros(n, bool)
        assert order.tolist() == np.lexsort((np.arange(n), key, nan)).tolist()
    finally:
        pyst.set_num_threads(before)


@pytest.mark.parametrize("bounds", [(-1.0, 1.0), (1e6, 1e6 + 1.0), (-3e-300, 7e-300), (0.1, 0.7)])
@pytest.mark.parametrize("bins", [1, 7, 100, 1000])
def test_histogram_counts_values_at_and_beside_edges(bounds, bins):
    # Values on every edge and one ulp to either side, among random ones: each must land in the
    # bin a binary search over the returned edges gives.
    g = np.random.default_rng(bins)
    lo, hi = bounds
    _, edges = pyst.histogram(pyst.asarray(np.array([lo, hi])), bins=bins)
    e = edges.to_numpy()
    x = np.concatenate(
        [e, np.nextafter(e, -np.inf), np.nextafter(e, np.inf), g.uniform(lo, hi, 5000)]
    )
    x = np.clip(x, lo, hi)
    x = np.concatenate([x, [lo, hi]])
    counts, edges2 = pyst.histogram(pyst.asarray(x), bins=bins)
    assert edges2.to_numpy().tolist() == e.tolist()
    expected = np.bincount(
        np.minimum(np.searchsorted(e, x, side="right") - 1, bins - 1), minlength=bins
    )
    assert counts.to_numpy().tolist() == expected.tolist()


@pytest.mark.parametrize("dtype", ["float64", "float32", "int64", "int32", "uint8"])
@pytest.mark.parametrize("n", [0, 1, 2, 7, 8, 9, 100, 5000])
def test_searchsorted_against_numpy(dtype, n):
    g = np.random.default_rng(n)
    if dtype.startswith("float"):
        a = np.sort(np.concatenate([np.round(g.uniform(-2, 2, n), 1), [np.nan] * (n // 7)]))
        v = np.concatenate([np.round(g.uniform(-3, 3, 37), 1), [np.nan, -0.0, 0.0, np.inf]])
    else:
        a = np.sort(g.integers(0, 50, n)).astype(dtype)
        v = g.integers(0, 60, 37).astype(dtype)
    a = a.astype(dtype)
    v = v.astype(dtype)
    for side in ("left", "right"):
        got = pyst.searchsorted(pyst.asarray(a), pyst.asarray(v), side=side).to_numpy()
        assert got.tolist() == np.searchsorted(a, v, side=side).tolist()
