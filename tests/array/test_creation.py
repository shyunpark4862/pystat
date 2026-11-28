# SPDX-License-Identifier: MIT
"""Creation functions, dtype inference and the explicit conversion entry points."""

import array as std_array
import math

import numpy as np
import pytest

import pystat as pyst


def values(x):
    return x.to_numpy().tolist()


def test_array_infers_dtype():
    assert pyst.array([True, False]).dtype is pyst.bool
    assert pyst.array([1, 2]).dtype is pyst.int64
    assert pyst.array([1, 2.5]).dtype is pyst.float64
    assert pyst.array([1, 2j]).dtype is pyst.complex128
    assert pyst.array([]).dtype is pyst.float64
    assert pyst.array([[1, 2], [3, 4]]).shape == (2, 2)


def test_array_rejects_mixed_bool_and_numbers():
    with pytest.raises(TypeError, match="mix bool and numbers"):
        pyst.array([True, 1])


def test_array_rejects_ragged_and_scalars():
    with pytest.raises(ValueError, match="ragged"):
        pyst.array([[1, 2], [3]])
    with pytest.raises(ValueError, match="zero-dimensional"):
        pyst.array(3.0)
    with pytest.raises(TypeError, match="use pyst.asarray"):
        pyst.array(np.arange(3))


def test_array_integer_overflow():
    with pytest.raises(ValueError, match="does not fit int64"):
        pyst.array([2**70])
    assert values(pyst.array([2**70], dtype=pyst.float64)) == [float(2**70)]


def test_asarray_shares_memory_with_buffers():
    a = np.arange(6.0).reshape(2, 3)
    b = pyst.asarray(a)
    a[1, 2] = -1.0
    assert b[1, 2] == -1.0
    assert b.dtype is pyst.float64 and b.shape == (2, 3)
    c = pyst.asarray(std_array.array("i", [1, 2, 3]))
    assert c.dtype is pyst.int32 and values(c) == [1, 2, 3]


@pytest.mark.parametrize(
    "source, expected",
    [
        (np.array([-3, 4], dtype=np.int8), pyst.int32),
        (np.array([-3, 4], dtype=np.int16), pyst.int32),
        (np.array([3, 4], dtype=np.uint16), pyst.int32),
        (np.array([3, 4], dtype=np.uint32), pyst.int64),
        (np.array([3, 4], dtype=np.uint64), pyst.int64),
        (np.array([0.5, 2.0], dtype=np.float16), pyst.float32),
    ],
)
def test_asarray_converts_foreign_dtypes(source, expected):
    out = pyst.asarray(source)
    assert out.dtype is expected
    assert values(out) == source.astype(float).tolist()


def test_asarray_warns_for_uint64_out_of_range():
    with pytest.warns(pyst.warnings.CastWarning, match="1 of 2"):
        pyst.asarray(np.array([1, 2**63], dtype=np.uint64))


def test_asarray_rejects_lists():
    with pytest.raises(TypeError, match="use pyst.array for lists"):
        pyst.asarray([1, 2])


def test_read_only_buffers_stay_read_only():
    a = np.arange(3.0)
    a.flags.writeable = False
    b = pyst.asarray(a)
    with pytest.raises(ValueError, match="read-only"):
        b[0] = 1.0


def test_zeros_full_eye():
    assert values(pyst.zeros(3)) == [0.0, 0.0, 0.0]
    assert pyst.zeros((2, 0)).shape == (2, 0)
    assert pyst.full((2,), 7).dtype is pyst.int64
    assert values(pyst.full((2,), 7, dtype=pyst.float32)) == [7.0, 7.0]
    assert values(pyst.eye(2, m=3, k=1)) == [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    with pytest.raises(TypeError, match="expected an int for 'shape'"):
        pyst.zeros((2.0,))
    with pytest.raises(TypeError):
        pyst.zeros(True)
    with pytest.raises(ValueError, match="non-negative"):
        pyst.zeros(-1)


def test_arange():
    assert values(pyst.arange(0, 5)) == [0, 1, 2, 3, 4]
    assert values(pyst.arange(5, 0, step=-2)) == [5, 3, 1]
    assert values(pyst.arange(0.0, 1.0, step=0.25)) == [0.0, 0.25, 0.5, 0.75]
    assert pyst.arange(0, 3).dtype is pyst.int64 and pyst.arange(0, 3.0).dtype is pyst.float64
    with pytest.raises(ValueError, match="step must not be zero"):
        pyst.arange(0, 3, step=0)


def test_linspace_hits_both_ends():
    x = values(pyst.linspace(0.1, 0.7, 7))
    assert x[0] == 0.1 and x[-1] == 0.7 and len(x) == 7
    assert values(pyst.linspace(0, 1, 4, endpoint=False)) == [0.0, 0.25, 0.5, 0.75]
    assert values(pyst.linspace(2, 3, 1)) == [2.0]
    assert pyst.linspace(0, 1, 0).shape == (0,)


def test_dtype_arguments_accept_names():
    assert pyst.zeros(2, dtype="int32").dtype is pyst.int32
    with pytest.raises(ValueError, match="unknown dtype name"):
        pyst.zeros(2, dtype="float16")
    with pytest.raises(TypeError, match="expected a dtype"):
        pyst.zeros(2, dtype=float)


def test_constants():
    assert pyst.pi == math.pi and pyst.e == math.e
    assert math.isinf(pyst.inf) and math.isnan(pyst.nan)
