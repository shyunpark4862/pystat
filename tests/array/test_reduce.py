# SPDX-License-Identifier: MIT
"""Reductions, cumulative operations, diff, softmax and concat."""

import math
import statistics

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
    pyst.sum(x, axis=0, out=out)
    assert values(out) == [3.0, 5.0, 7.0]
    with pytest.raises(ValueError, match="out must have"):
        pyst.sum(x, axis=0, out=pyst.zeros(2))
