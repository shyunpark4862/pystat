# SPDX-License-Identifier: MIT
"""The ndarray type: properties, methods, basic indexing, assignment, printing, protocols."""

import math
import struct

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import pystat as pyst


def values(x):
    return x.to_numpy().tolist()


def test_properties_and_allowed_methods():
    x = pyst.arange(0, 6).reshape((2, 3))
    assert x.shape == (2, 3) and x.ndim == 2 and x.size == 6 and x.dtype is pyst.int64
    assert x.T.shape == (3, 2)
    assert values(x.T) == [[0, 3], [1, 4], [2, 5]]
    assert values(x.reshape(-1)) == list(range(6))
    assert x.copy() is not x and values(x.copy()) == values(x)
    assert pyst.array([4.5]).item() == 4.5
    with pytest.raises(ValueError, match="needs exactly one"):
        x.item()


def test_basic_indexing_returns_views():
    x = pyst.arange(0, 12).reshape((3, 4))
    row = x[1]
    row[0] = -1
    assert x[1, 0] == -1
    assert values(x[:, ::2]) == [[0, 2], [-1, 6], [8, 10]]
    assert values(x[::-1, -1]) == [11, 7, 3]
    assert x[None].shape == (1, 3, 4)
    assert x[..., 1].shape == (3,)
    x[None, 0, 0] = 5
    assert x[0, 0] == 5
    assert x[2, 3] == 11 and isinstance(x[2, 3], int)


def test_indexing_errors():
    x = pyst.arange(0, 4)
    with pytest.raises(IndexError, match="out of bounds"):
        x[4]
    with pytest.raises(IndexError, match="too many indices"):
        x[0, 0]
    with pytest.raises(TypeError):
        x[True]
    with pytest.raises(TypeError, match="convert lists with pyst.array"):
        x[[0, 1]]


def test_assignment_broadcasts_and_casts():
    x = pyst.zeros((2, 3))
    x[0] = 1
    x[1] = pyst.array([1.0, 2.0, 3.0])
    assert values(x) == [[1.0, 1.0, 1.0], [1.0, 2.0, 3.0]]
    y = pyst.zeros(3, dtype=pyst.int32)
    with pytest.warns(pyst.warnings.CastWarning, match="assignment: 1 of 3"):
        y[:] = pyst.array([1.0, 2.5, 3.0])
    assert values(y) == [1, 2, 3]
    with pytest.raises(TypeError, match="convert with pyst.array"):
        y[:] = [1, 2, 3]


def test_overlapping_assignment_uses_original_values():
    x = pyst.arange(0, 5)
    x[1:] = x[:-1]
    assert values(x) == [0, 0, 1, 2, 3]


def test_python_conversions_are_explicit():
    x = pyst.array([1.0])
    for convert in (bool, float, int, complex):
        with pytest.raises(TypeError):
            convert(x)
    with pytest.raises(TypeError):
        hash(x)
    assert len(pyst.zeros((3, 2))) == 3
    assert [v for v in pyst.arange(0, 3)] == [0, 1, 2]


def test_foreign_operators_refuse_to_mix():
    with pytest.raises(TypeError):
        np.add(np.ones(2), pyst.zeros(2))


def test_buffer_protocol_roundtrip():
    x = pyst.arange(0, 6.0).reshape((2, 3))
    a = np.asarray(x)
    a[0, 0] = 5.0
    assert x[0, 0] == 5.0
    assert np.asarray(x.T).strides == (8, 24)
    m = memoryview(pyst.array([1, 2], dtype=pyst.int32))
    assert m.format == "i" and m.tolist() == [1, 2]


def rebuild(text):
    return eval(text, {"pyst": pyst, "int32": pyst.int32, "float32": pyst.float32})


def test_repr_is_an_expression_that_rebuilds_the_array():
    x = pyst.array([[1.0, -2.5], [1e20, 0.1]])
    assert values(rebuild(repr(x))) == values(x)
    assert repr(pyst.array([1.0, 2.5, 3.0])) == "pyst.array([1. , 2.5, 3. ])"
    assert repr(pyst.array([1 + 2j, -1j])) == "pyst.array([ 1.+2.j, -0.-1.j])"
    assert repr(pyst.array([True])) == "pyst.array([True])"


def test_dtype_is_written_only_when_the_values_would_give_another():
    assert repr(pyst.array([1, 2])) == "pyst.array([1, 2])"
    assert repr(pyst.array([1, 2], dtype=pyst.int32)) == "pyst.array([1, 2], dtype=int32)"
    assert repr(pyst.array([])) == "pyst.array([])"
    assert repr(pyst.array([], dtype=pyst.int64)) == "pyst.array([], dtype=int64)"
    for x in [pyst.array([1, 2], dtype=pyst.int32), pyst.array([1.5], dtype=pyst.float32)]:
        assert rebuild(repr(x)).dtype == x.dtype


def test_str_shows_the_values_alone():
    assert str(pyst.array([1.0, 2.5, 3.0])) == "[1.  2.5 3. ]"
    assert str(pyst.array([[1, 2], [3, 4]])) == "[[1 2]\n [3 4]]"


def test_points_line_up_and_notation_is_shared_by_the_array():
    assert str(pyst.array([1.5, -20.25])) == "[  1.5  -20.25]"
    assert str(pyst.array([1e-7, 3.0])) == "[1.e-07 3.e+00]"
    assert str(pyst.array([1 + 2j, 3.5 - 1.25j])) == "[1. +2.j   3.5-1.25j]"


@given(st.lists(st.floats(allow_nan=False, allow_infinity=False), min_size=1, max_size=5))
def test_float_text_reads_back_exactly(items):
    x = pyst.array(items)
    assert [struct.pack("d", v) for v in values(rebuild(repr(x)))] == [
        struct.pack("d", v) for v in items
    ]


@given(st.floats(width=32, allow_nan=False, allow_infinity=False))
def test_float32_text_reads_back(value):
    x = pyst.array([value], dtype=pyst.float32)
    assert values(rebuild(repr(x))) == [value]


def test_summarized_output():
    pyst.set_print_options(threshold=5)
    try:
        assert repr(pyst.arange(0, 20)) == "pyst.array([ 0,  1,  2, ..., 17, 18, 19])"
        assert str(pyst.arange(0, 20)) == "[ 0  1  2 ... 17 18 19]"
    finally:
        pyst.set_print_options(threshold=1000)


def test_special_values_print_as_python_spells_them():
    text = repr(pyst.array([math.nan, math.inf, -math.inf]))
    assert text == "pyst.array([ nan,  inf, -inf])"


@pytest.mark.parametrize(
    "dtype", ["bool", "uint8", "int32", "int64", "float32", "float64", "complex64", "complex128"]
)
@pytest.mark.parametrize("shape", [(1, 1), (3, 5), (37, 70), (130, 67), (600, 600)])
def test_transposed_and_strided_copies(dtype, shape):
    # Tiles of the transposing copy have ragged edges in every combination of these shapes.
    a = np.arange(math.prod(shape) * 2).reshape((shape[0], 2 * shape[1])).astype(dtype)
    x = pyst.asarray(a)
    assert np.array_equal(pyst.transpose(x, axis=(1, 0)).copy().to_numpy(), a.T)
    assert np.array_equal(pyst.transpose(x[:, ::2], axis=(1, 0)).copy().to_numpy(), a[:, ::2].T)
    assert np.array_equal(x[::-1, ::3].copy().to_numpy(), a[::-1, ::3])
    c = a.reshape((shape[0], 2, shape[1]))
    y = pyst.asarray(c)
    assert np.array_equal(pyst.transpose(y, axis=(2, 0, 1)).copy().to_numpy(), c.transpose(2, 0, 1))
    assert np.array_equal(pyst.transpose(y, axis=(1, 2, 0)).copy().to_numpy(), c.transpose(1, 2, 0))


def test_strings_transposed_copy():
    words = np.array([["a", "bb"], ["ccc", "a much longer string than twelve bytes"]])
    x = pyst.array(words.tolist())
    assert pyst.transpose(x, axis=(1, 0)).copy().to_numpy().tolist() == words.T.tolist()


@pytest.mark.parametrize("dtype", ["bool", "uint8", "int32", "float64", "complex64", "complex128"])
def test_where_layouts(dtype):
    g = np.random.default_rng(3)
    c = g.random((37, 29)) < 0.5
    a = g.integers(0, 9, (37, 29)).astype(dtype)
    b = g.integers(0, 9, (29,)).astype(dtype)
    got = pyst.where(pyst.asarray(c), pyst.asarray(a), pyst.asarray(b))
    assert np.array_equal(got.to_numpy(), np.where(c, a, b))
    t = pyst.asarray(np.ascontiguousarray(a.T)).T
    got = pyst.where(pyst.asarray(c)[:, ::-1], t, pyst.asarray(b))
    assert np.array_equal(got.to_numpy(), np.where(c[:, ::-1], a, b))
