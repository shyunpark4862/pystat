# SPDX-License-Identifier: MIT
"""Sorting, searching, unique values, sets, hashing, counting, histograms, quantiles, closeness."""

import math
import statistics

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


def test_isclose_is_symmetric():
    a, b = pyst.array([1.0, 100.0]), pyst.array([1.0 + 1e-10, 101.0])
    assert values(pyst.isclose(a, b)) == values(pyst.isclose(b, a)) == [True, False]
    assert values(pyst.isclose(a, b, rtol=0.02)) == [True, True]
    assert pyst.allclose(pyst.array([0.0]), pyst.array([1e-300]), atol=1e-200)
    with pytest.raises(ValueError, match="same shape"):
        pyst.allclose(pyst.zeros(2), pyst.zeros(3))
