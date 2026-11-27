# SPDX-License-Identifier: MIT
"""Casting rules of docs/conventions.md section 4: defined results and CastWarning counts."""

import math
import warnings

import pytest

import pystat as pyst


def cast(values, source, target):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = pyst.array(values, dtype=source).astype(target)
    counts = [str(w.message).split(": ")[1].split(" of ")[0] for w in caught]
    return out.to_numpy().tolist(), int(counts[0]) if counts else 0


def test_widening_is_exact_and_silent():
    assert cast([1, 255], pyst.uint8, pyst.int32) == ([1, 255], 0)
    assert cast([0.1], pyst.float32, pyst.float64)[1] == 0
    assert cast([2**53], pyst.int64, pyst.float64) == ([float(2**53)], 0)


def test_float_to_int_truncates_saturates_and_maps_nan_to_zero():
    out, changed = cast([1.9, -1.9, math.nan, 1e300, -1e300, 3.0], pyst.float64, pyst.int32)
    assert out == [1, -1, 0, 2**31 - 1, -(2**31), 3]
    assert changed == 5
    assert cast([-0.5, 300.0], pyst.float64, pyst.uint8) == ([0, 255], 2)


def test_integer_narrowing_wraps():
    assert cast([256, -1, 7], pyst.int64, pyst.uint8) == ([0, 255, 7], 2)
    assert cast([2**31], pyst.int64, pyst.int32) == ([-(2**31)], 1)


def test_int64_to_float64_warns_only_when_value_changes():
    assert cast([2**53 + 1], pyst.int64, pyst.float64)[1] == 1
    assert cast([2**53 + 2], pyst.int64, pyst.float64)[1] == 0


def test_double_to_float_warns_on_overflow_and_underflow_only():
    out, changed = cast([0.1, 1e300, 1e-300, 0.0], pyst.float64, pyst.float32)
    assert out[1] == math.inf and out[2] == 0.0
    assert changed == 2


def test_complex_to_real_drops_imaginary_part():
    assert cast([1 + 2j, 3 + 0j], pyst.complex128, pyst.float64) == ([1.0, 3.0], 1)


def test_bool_conversions():
    assert cast([0.0, -2.0, math.nan], pyst.float64, pyst.bool) == ([False, True, True], 0)
    assert cast([True, False], pyst.bool, pyst.float64) == ([1.0, 0.0], 0)


def test_python_scalars_follow_the_same_rules():
    x = pyst.zeros(2, dtype=pyst.uint8)
    with pytest.warns(pyst.warnings.CastWarning):
        x[0] = 300
    assert x[0] == 44
    with pytest.warns(pyst.warnings.CastWarning):
        x[1] = 2.5
    assert x[1] == 2


def test_cast_warning_can_be_suppressed():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pyst.warnings.ignore(pyst.warnings.CastWarning):
            pyst.array([1.5]).astype(pyst.int64)
