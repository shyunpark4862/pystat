# SPDX-License-Identifier: MIT
"""Reductions, cumulative operations, diff, softmax and concat."""

import math
import statistics
import struct

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import pystat as pyst

FLOATS = st.lists(
    st.floats(allow_nan=False, allow_infinity=False, min_value=-1e100, max_value=1e100),
    min_size=2,
    max_size=200,
)


def values(x):
    return x.to_numpy().tolist()


def test_axis_and_keepdims():
    x = pyst.arange(0, 24.0).reshape((2, 3, 4))
    assert pyst.sum(x, axis=(0, 2)).shape == (3,)
    assert pyst.sum(x, axis=-1, keepdims=True).shape == (2, 3, 1)
    assert pyst.sum(x) == sum(range(24))
    assert isinstance(pyst.sum(x), float)


def test_integer_sums_accumulate_in_int64():
    assert pyst.sum(pyst.full((300,), 255, dtype=pyst.uint8)) == 76500
    assert pyst.sum(pyst.array([True, True, False])) == 2
    assert pyst.sum(pyst.arange(0, 3, dtype=pyst.int32), axis=0) == 3


@given(FLOATS)
def test_mean_and_variance_are_accurate(data):
    x = pyst.array(data)
    assert math.isclose(pyst.mean(x), statistics.fmean(data), rel_tol=1e-12, abs_tol=1e-300)
    expected = statistics.variance(data)
    assert math.isclose(pyst.var(x, ddof=1), expected, rel_tol=1e-9, abs_tol=1e-280)


@pytest.mark.serial
def test_results_do_not_depend_on_thread_count():
    data = pyst.asarray(np.random.default_rng(1).standard_normal(3_000_017))
    before = pyst.get_num_threads()
    seen = set()
    try:
        for threads in (1, 3, before):
            pyst.set_num_threads(threads)
            seen.add(
                tuple(float(v).hex() for v in (pyst.sum(data), pyst.var(data), pyst.max(data)))
            )
    finally:
        pyst.set_num_threads(before)
    assert len(seen) == 1


def test_nan_policies():
    x = pyst.array([1.0, math.nan, 3.0])
    assert math.isnan(pyst.sum(x))
    assert pyst.sum(x, nan="omit") == 4.0
    assert pyst.mean(x, nan="omit") == 2.0
    assert pyst.max(x, nan="omit") == 3.0
    assert pyst.argmax(x) == 1
    with pytest.raises(ValueError, match='nan="raise"'):
        pyst.mean(x, nan="raise")
    # Nothing left after omitting nan: like an empty reduction.
    for f in (pyst.max, pyst.argmax, pyst.mean, pyst.var):
        with pytest.raises(ValueError, match="nothing is left"):
            f(pyst.array([math.nan]), nan="omit")


def test_empty_inputs():
    empty = pyst.zeros(0)
    assert pyst.sum(empty) == 0.0 and pyst.prod(empty) == 1.0
    assert pyst.any(empty) is False and pyst.all(empty) is True
    for f in (pyst.min, pyst.max, pyst.mean, pyst.argmin):
        with pytest.raises(ValueError, match="empty"):
            f(empty)
    with pytest.raises(ValueError, match="ddof=1"):
        pyst.var(pyst.zeros(1), ddof=1)


def test_weights():
    x = pyst.array([1.0, 2.0, 4.0])
    w = pyst.array([1.0, 1.0, 2.0])
    assert pyst.mean(x, weights=w) == 11 / 4
    assert pyst.var(x, weights=w) == pytest.approx((1 * 1.75**2 + 0.75**2 + 2 * 1.25**2) / 4)
    with pytest.raises(TypeError):
        pyst.mean(x, weights=[1, 1, 2])


def test_argmin_argmax_first_occurrence_and_flat_index():
    x = pyst.array([[3, 1, 1], [0, 5, 5]])
    assert pyst.argmin(x) == 3 and pyst.argmax(x) == 4
    assert values(pyst.argmax(x, axis=1)) == [0, 1]


def test_complex_reductions():
    z = pyst.array([1 + 1j, 3 - 1j])
    assert pyst.sum(z) == 4 + 0j
    assert pyst.var(z) == 2.0 and isinstance(pyst.var(z), float)
    assert pyst.max(z) == 3 - 1j


def test_log_sum_exp_and_softmax():
    assert pyst.log_sum_exp(pyst.array([1000.0, 1000.0])) == pytest.approx(1000 + math.log(2))
    p = pyst.softmax(pyst.array([1.0, 2.0, 3.0]))
    assert pyst.sum(p) == pytest.approx(1.0)
    lp = pyst.log_softmax(pyst.array([-1000.0, 0.0]))
    assert values(lp)[0] == pytest.approx(-1000.0)


def test_cumulative_operations():
    assert values(pyst.cumsum(pyst.arange(0, 5))) == [0, 1, 3, 6, 10]
    assert values(pyst.cumprod(pyst.arange(1, 5))) == [1, 2, 6, 24]
    assert values(pyst.cummax(pyst.array([1, 3, 2, 5]))) == [1, 3, 3, 5]
    assert values(pyst.cummin(pyst.array([4.0, math.nan, 1.0]), nan="omit")) == [4.0, 4.0, 1.0]
    x = pyst.arange(0, 6).reshape((2, 3))
    assert values(pyst.cumsum(x, axis=0)) == [[0, 1, 2], [3, 5, 7]]
    assert values(pyst.cumsum(x)) == [[0, 1, 3], [3, 7, 12]]  # the last axis by default


def test_diff():
    assert values(pyst.diff(pyst.array([1, 4, 9, 16]))) == [3, 5, 7]
    assert values(pyst.diff(pyst.array([1, 4, 9, 16]), n=2)) == [2, 2]
    assert values(pyst.diff(pyst.arange(0, 3), prepend=0, append=10)) == [0, 1, 1, 8]
    assert values(pyst.diff(pyst.array([True, True, False]))) == [False, True]


def test_concat():
    out = pyst.concat([pyst.arange(0, 2), pyst.arange(0, 3.0)])
    assert out.dtype is pyst.float64 and values(out) == [0.0, 1.0, 0.0, 1.0, 2.0]
    m = pyst.concat([pyst.zeros((2, 2)), pyst.zeros((2, 3))], axis=1)
    assert m.shape == (2, 5)
    with pytest.raises(ValueError, match="extents differ"):
        pyst.concat([pyst.zeros((2, 2)), pyst.zeros((3, 3))])


def test_options_are_keyword_only():
    with pytest.raises(TypeError):
        pyst.sum(pyst.arange(0, 3), 0)


def test_out_argument():
    x = pyst.arange(0, 6.0).reshape((2, 3))
    out = pyst.zeros(3)
    assert pyst.sum(x, axis=0, out=out) is out
    assert values(out) == [3.0, 5.0, 7.0]
    scanned = pyst.zeros((2, 3))
    assert pyst.cumsum(x, out=scanned) is scanned
    # The message names the expected and the given shape and dtype.
    with pytest.raises(ValueError, match=r"\(shape \(3,\)\), got shape \(2,\) and dtype float64"):
        pyst.sum(x, axis=0, out=pyst.zeros(2))
    with pytest.raises(ValueError, match=r"\(shape \(\)\), got shape \(1,\) and dtype int64"):
        pyst.sum(x, out=pyst.zeros(1, dtype=pyst.int64))


def bits(r):
    return r.to_numpy().tobytes() if isinstance(r, pyst.ndarray) else float(r).hex()


def layouts(a):
    """The same values in C order, in Fortran order and as a reversed view."""
    yield pyst.asarray(a)
    yield pyst.asarray(np.asfortranarray(a))
    yield pyst.asarray(np.ascontiguousarray(a[::-1, ::-1]))[::-1, ::-1]


@pytest.mark.parametrize("axis", [None, 0, 1, (0, 2), (1, 2)])
def test_results_do_not_depend_on_the_memory_layout(axis):
    a = np.random.default_rng(2).standard_normal((30, 40, 50)) + 10.0
    a[3, 4, 5] = -0.0
    functions = (pyst.sum, pyst.mean, pyst.var, pyst.std, pyst.max, pyst.log_sum_exp)
    seen = {f: set() for f in functions}
    for x in layouts(a):
        for f in functions:
            seen[f].add(bits(f(x, axis=axis)))
    assert all(len(s) == 1 for s in seen.values())
    if not isinstance(axis, tuple):
        assert len({bits(pyst.argmax(x, axis=axis)) for x in layouts(a)}) == 1


@pytest.mark.serial
def test_outer_axis_and_strided_results_do_not_depend_on_thread_count():
    a = np.random.default_rng(3).standard_normal((3000, 700))
    x, xt = pyst.asarray(a), pyst.asarray(a).T
    before = pyst.get_num_threads()
    seen = set()
    try:
        for threads in (1, 3, before):
            pyst.set_num_threads(threads)
            seen.add(
                tuple(
                    bits(r)
                    for r in (
                        pyst.sum(x, axis=0),
                        pyst.var(x, axis=0),
                        pyst.argmin(x, axis=0),
                        pyst.sum(xt),
                        pyst.var(xt, axis=1),
                        pyst.log_sum_exp(xt),
                    )
                )
            )
    finally:
        pyst.set_num_threads(before)
    assert len(seen) == 1


def test_outer_axis_reductions_match_numpy():
    a = np.random.default_rng(4).standard_normal((2001, 37))
    a[5, 3] = np.nan
    for x in layouts(a):
        assert np.allclose(pyst.sum(x, axis=0, nan="omit").to_numpy(), np.nansum(a, axis=0))
        assert np.allclose(pyst.var(x, axis=0, nan="omit").to_numpy(), np.nanvar(a, axis=0))
        assert pyst.argmax(x, axis=0, nan="omit").to_numpy().tolist() == list(
            np.nanargmax(a, axis=0)
        )
        assert pyst.argmax(x, axis=0).to_numpy()[3] == 5
        assert np.allclose(pyst.max(x, axis=1).to_numpy(), np.max(a, axis=1), equal_nan=True)


def test_nan_raise_checks_values_not_results():
    with pytest.raises(ValueError, match='nan="raise"'):
        pyst.var(pyst.asarray(np.array([[1.0, 2.0], [np.nan, 3.0]])), axis=0, nan="raise")
    # inf - inf gives nan without a nan in the input.
    assert math.isnan(pyst.sum(pyst.array([math.inf, -math.inf]), nan="raise"))
    assert pyst.max(pyst.array([1.0, 2.0]), nan="raise") == 2.0


def test_weights_broadcast():
    a = np.random.default_rng(5).standard_normal((40, 30))
    w_row = np.random.default_rng(6).random(30)
    w_col = np.random.default_rng(7).random((40, 1))
    for x in layouts(a):
        got = pyst.mean(x, axis=1, weights=pyst.asarray(w_row)).to_numpy()
        assert np.allclose(got, np.average(a, axis=1, weights=np.broadcast_to(w_row, a.shape)))
        got = pyst.mean(x, axis=0, weights=pyst.asarray(w_col)).to_numpy()
        assert np.allclose(got, np.average(a, axis=0, weights=np.broadcast_to(w_col, a.shape)))
    counts = pyst.arange(1, 31).astype("int32")
    assert np.allclose(
        pyst.mean(pyst.asarray(a), axis=1, weights=counts).to_numpy(),
        np.average(a, axis=1, weights=np.broadcast_to(np.arange(1, 31), a.shape)),
    )
    with pytest.raises(ValueError, match="nothing is left"):
        pyst.mean(pyst.array([math.nan]), weights=pyst.array([1.0]), nan="omit")


def test_out_views_and_overlap():
    a = np.random.default_rng(8).standard_normal((50, 40))
    x = pyst.asarray(a)
    rows = pyst.zeros((3, 40))
    pyst.sum(x, axis=0, out=rows[1])
    assert np.allclose(rows.to_numpy()[1], a.sum(axis=0)) and not rows.to_numpy()[0].any()
    column = pyst.zeros((40, 2))
    pyst.var(x, axis=0, out=column[:, 1])
    assert np.allclose(column.to_numpy()[:, 1], a.var(axis=0))
    keep = pyst.zeros((1, 40))
    pyst.mean(x, axis=0, keepdims=True, out=keep)
    assert np.allclose(keep.to_numpy(), a.mean(axis=0, keepdims=True))
    # out is a row of the input itself.
    y = pyst.asarray(a.copy())
    pyst.sum(y, axis=0, out=y[0])
    assert np.allclose(y.to_numpy()[0], a.sum(axis=0))
    # An error leaves out untouched.
    target = pyst.full((40,), 7.0)
    with pytest.raises(ValueError):
        pyst.sum(pyst.asarray(np.full((2, 40), np.nan)), axis=0, nan="raise", out=target)
    assert target.to_numpy().tolist() == [7.0] * 40


def test_empty_reduced_axes_give_the_identity_per_result():
    z = pyst.zeros((0, 3))
    assert pyst.all(z, axis=0).to_numpy().tolist() == [True] * 3
    assert pyst.sum(z, axis=0).to_numpy().tolist() == [0.0] * 3
    assert pyst.prod(z, axis=0).to_numpy().tolist() == [1.0] * 3
    assert pyst.sum(z, axis=1).shape == (0,)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("n", [63, 64, 65, 1000, 100003])
def test_min_max_keep_the_first_nan_and_zero(dtype, n):
    g = np.random.default_rng(n)
    a = g.uniform(-1, 1, n).astype(dtype)
    for f, ref in ((pyst.max, np.max), (pyst.min, np.min)):
        assert f(pyst.asarray(a)) == ref(a)
        z = np.zeros(n, dtype)
        z[n // 3] = -0.0
        z[n // 2 :] = -0.0
        # The first of equal values: the sign of the first zero.
        assert math.copysign(1, f(pyst.asarray(z))) == 1
        assert math.copysign(1, f(pyst.asarray(-z))) == -1
        b = a.copy()
        b[n // 2] = np.float64(np.nan)
        bits = b.view(np.uint32 if dtype == "float32" else np.uint64)
        bits[n - 1] = bits[n // 2] | 1
        got = f(pyst.asarray(b))
        assert math.isnan(got)
        first = b[n // 2 : n // 2 + 1].astype(np.float64)[0]
        assert struct.pack("<d", got) == struct.pack("<d", first)
        m = g.uniform(-1, 1, (7, n)).astype(dtype)
        assert np.array_equal(f(pyst.asarray(m), axis=1).to_numpy(), ref(m, axis=1))


@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_arg_extremes_keep_the_first_of_leading_nans(dtype):
    nan = float("nan")
    for x, want in (([nan, nan], 0), ([nan, nan, 1], 0), ([1, nan, nan], 1), ([[nan], [nan]], 0)):
        a = pyst.asarray(np.array(x, dtype))
        assert pyst.argmax(a) == pyst.argmin(a) == want
    m = pyst.asarray(np.array([[0, 0, 0], [nan, nan, 5]], dtype))
    assert pyst.argmax(m, axis=1).to_numpy().tolist() == [0, 0]
    assert pyst.argmax(m) == 3


def _pairwise_rows(x):
    """The pairwise tree of the row reductions over axis 0, lane by lane, in float64."""
    n = x.shape[0]
    if n < 8:
        out = np.zeros(x.shape[1])
        for i in range(n):
            out = out + x[i]
        return out
    if n <= 128:
        r = [x[k].copy() for k in range(8)]
        i = 8
        while i + 8 <= n:
            for k in range(8):
                r[k] = r[k] + x[i + k]
            i += 8
        out = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
        for j in range(i, n):
            out = out + x[j]
        return out
    half = n // 2
    half -= half % 8
    return _pairwise_rows(x[:half]) + _pairwise_rows(x[half:])


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "shape",
    [
        (3, 5),
        (8, 9),
        (13, 4),
        (127, 33),
        (129, 6),
        (300, 17),
        (1000, 3),
        # Short rows of an input larger than the cache.
        (6000, 100),
        # Rows of more than a kilobyte, also a power of two apart, and lanes beyond the vectors.
        (5, 300),
        (127, 300),
        (300, 260),
        (256, 512),
        (200, 1027),
    ],
)
def test_axis_0_sums_follow_the_pairwise_rows(dtype, shape):
    g = np.random.default_rng(shape[0])
    a = (g.standard_normal(shape) * 10.0 ** g.integers(-8, 8, shape)).astype(dtype)
    a[0, 0] = -0.0
    before = pyst.get_num_threads()
    pyst.set_num_threads(1)
    try:
        got = pyst.sum(pyst.asarray(a), axis=0).to_numpy()
    finally:
        pyst.set_num_threads(before)
    want = _pairwise_rows(a.astype(np.float64)).astype(dtype)
    assert got.tobytes() == want.tobytes()


def _fold_extreme(x, largest):
    """max or min over axis 0 folded in row order: the first nan, else the first best value."""
    out = x[0].copy()
    for row in x[1:]:
        for j, v in enumerate(row):
            b = out[j]
            better = v > b if largest else v < b
            if b == b and (v != v or better):
                out[j] = v
    return out


@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("shape", [(9, 8), (40, 33), (130, 21)])
def test_axis_0_extremes_keep_the_first_nan_and_zero(largest, shape):
    g = np.random.default_rng(shape[0])
    a = g.standard_normal(shape)
    a[g.random(shape) < 0.3] = 0.0
    a[g.random(shape) < 0.3] = -0.0
    a[:, ::3] = np.abs(a[:, ::3]) * (-1.0 if largest else 1.0)
    bits = a.view(np.uint64)
    nan = g.random(shape) < 0.02
    bits[nan] = 0x7FF8000000000000 | g.integers(1, 1 << 40, nan.sum()).astype(np.uint64)
    f = pyst.max if largest else pyst.min
    got = f(pyst.asarray(a), axis=0).to_numpy()
    assert got.tobytes() == _fold_extreme(a, largest).tobytes()
