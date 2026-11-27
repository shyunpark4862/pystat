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
    x = pyst.arange(6).reshape((2, 3))
    assert x.shape == (2, 3) and x.ndim == 2 and x.size == 6 and x.dtype is pyst.int64
    assert x.T.shape == (3, 2)
    assert values(x.T) == [[0, 3], [1, 4], [2, 5]]
    assert values(x.reshape(-1)) == list(range(6))
    assert x.copy() is not x and values(x.copy()) == values(x)
    assert pyst.array([4.5]).item() == 4.5
    with pytest.raises(ValueError, match="needs exactly one"):
        x.item()


def test_basic_indexing_returns_views():
    x = pyst.arange(12).reshape((3, 4))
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
    x = pyst.arange(4)
    with pytest.raises(IndexError, match="out of bounds"):
        x[4]
    with pytest.raises(IndexError, match="too many indices"):
        x[0, 0]
    with pytest.raises(TypeError):
        x[True]
    with pytest.raises(TypeError, match="not available yet"):
        x[pyst.array([0, 1])]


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
    x = pyst.arange(5)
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
    assert [v for v in pyst.arange(3)] == [0, 1, 2]


def test_foreign_operators_refuse_to_mix():
    with pytest.raises(TypeError):
        np.add(np.ones(2), pyst.zeros(2))


def test_buffer_protocol_roundtrip():
    x = pyst.arange(6.0).reshape((2, 3))
    a = np.asarray(x)
    a[0, 0] = 5.0
    assert x[0, 0] == 5.0
    assert np.asarray(x.T).strides == (8, 24)
    m = memoryview(pyst.array([1, 2], dtype=pyst.int32))
    assert m.format == "i" and m.tolist() == [1, 2]


def test_repr_is_an_expression_that_rebuilds_the_array():
    x = pyst.array([[1.0, -2.5], [1e20, 0.1]])
    text = repr(x)
    assert text.startswith("pyst.array([[") and text.endswith("dtype=float64)")
    rebuilt = eval(text.replace("dtype=float64", "dtype=pyst.float64"), {"pyst": pyst})
    assert values(rebuilt) == values(x)
    assert str(x) == text
    assert repr(pyst.array([1 + 2j, -1j])) == "pyst.array([ (1+2j), (-0-1j)], dtype=complex128)"
    assert repr(pyst.array([True])) == "pyst.array([True], dtype=bool)"


@given(st.floats(allow_nan=False, allow_infinity=False))
def test_float_text_matches_python(value):
    assert repr(pyst.array([value])) == f"pyst.array([{value!r}], dtype=float64)"


@given(st.floats(width=32, allow_nan=False, allow_infinity=False))
def test_float32_text_reads_back(value):
    text = repr(pyst.array([value], dtype=pyst.float32))
    shown = text[len("pyst.array([") : -len("], dtype=float32)")]
    assert struct.unpack("f", struct.pack("f", float(shown)))[0] == value


def test_summarized_output():
    pyst.set_print_options(threshold=5)
    try:
        assert repr(pyst.arange(20)) == "pyst.array([ 0,  1,  2, ..., 17, 18, 19], dtype=int64)"
    finally:
        pyst.set_print_options(threshold=1000)


def test_special_values_print_as_python_spells_them():
    text = repr(pyst.array([math.nan, math.inf, -math.inf]))
    assert text == "pyst.array([ nan,  inf, -inf], dtype=float64)"
