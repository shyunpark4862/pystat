# SPDX-License-Identifier: MIT
"""Integer-array and mask indexing, the @ operator and einsum."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import pystat as pyst


def values(x):
    return x.to_numpy().tolist()


def test_integer_array_indexing():
    x = pyst.arange(0, 10) * 10
    assert values(x[pyst.array([1, -1, 3])]) == [10, 90, 30]
    a = pyst.arange(0, 12).reshape((3, 4))
    assert a[pyst.array([0, 2])].shape == (2, 4)
    assert values(a[pyst.array([0, 2]), pyst.array([1, 3])]) == [1, 11]
    with pytest.raises(IndexError, match="out of bounds"):
        x[pyst.array([10])]
    with pytest.raises(TypeError, match="integer or bool"):
        x[pyst.array([1.0])]


def test_index_arrays_broadcast_and_place_like_the_rule_says():
    z = pyst.zeros((3, 4, 5))
    assert z[pyst.array([0, 1]), :, pyst.array([1, 2])].shape == (2, 4)
    assert z[:, pyst.array([0, 1]), pyst.array([1, 2])].shape == (3, 2)
    a = pyst.arange(0, 12).reshape((3, 4))
    assert a[pyst.array([[0], [2]]), pyst.array([1, 3])].shape == (2, 2)


def test_boolean_masks():
    x = pyst.arange(0, 6)
    assert values(x[x > 3]) == [4, 5]
    m = pyst.arange(0, 6).reshape((2, 3))
    assert values(m[m % 2 == 0]) == [0, 2, 4]
    with pytest.raises(IndexError, match="mask shape"):
        m[pyst.array([True, False, True])]


def test_scatter_assignment():
    x = pyst.zeros(5, dtype=pyst.int64)
    x[pyst.array([0, 0, 2])] = pyst.array([7, 8, 9])
    assert values(x) == [8, 0, 9, 0, 0]  # the last repeated index wins
    x[x == 0] = -1
    assert values(x) == [8, -1, 9, -1, -1]


@given(st.integers(1, 5), st.integers(1, 5), st.integers(1, 5))
def test_matmul_matches_reference(m, k, n):
    rng = np.random.default_rng(m * 100 + k * 10 + n)
    a, b = rng.standard_normal((m, k)), rng.standard_normal((k, n))
    got = (pyst.asarray(a) @ pyst.asarray(b)).to_numpy()
    assert np.allclose(got, a @ b, rtol=1e-12, atol=1e-12)


def test_matmul_shapes_and_dtypes():
    v = pyst.arange(0, 3)
    assert v @ v == 5
    assert (pyst.full((2, 3, 4), 1.0) @ pyst.full((4,), 2.0)).shape == (2, 3)
    i = pyst.array([[2**62, 1]], dtype=pyst.int64) @ pyst.array([[4], [1]], dtype=pyst.int64)
    assert values(i) == [[1]]  # wraps like integer multiplication
    with pytest.raises(ValueError, match="inner extents differ"):
        pyst.zeros((2, 3)) @ pyst.zeros((2, 3))


def test_einsum():
    a, b = pyst.arange(0, 6.0).reshape((2, 3)), pyst.arange(0, 12.0).reshape((3, 4))
    assert values(pyst.einsum("ij,jk->ik", (a, b))) == values(a @ b)
    assert pyst.einsum("ii", (pyst.eye(3),)) == 3.0
    assert pyst.einsum("ij->ji", (a,)).shape == (3, 2)
    assert values(
        pyst.einsum("i,i", (pyst.arange(0, 3), pyst.arange(0, 3))) * 1 + pyst.zeros(1)
    ) == [5.0]
    with pytest.raises(ValueError, match="extents"):
        pyst.einsum("ij,ij", (pyst.zeros((2, 2)), pyst.zeros((2, 3))))
