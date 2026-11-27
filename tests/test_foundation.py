# SPDX-License-Identifier: MIT
"""dtype objects, thread control, exception translation and warning emission."""

import pytest

import pystat as pyst

DTYPES = [
    "bool",
    "uint8",
    "int32",
    "int64",
    "float32",
    "float64",
    "complex64",
    "complex128",
    "string",
]


@pytest.mark.parametrize("name", DTYPES)
def test_dtype_objects(name):
    d = getattr(pyst, name)
    assert isinstance(d, pyst.DType)
    assert d.name == name
    assert repr(d) == f"pyst.{name}"
    assert str(d) == repr(d)
    assert d is getattr(pyst, name)


def test_dtype_limits():
    assert pyst.float64.eps == 2.0**-52
    assert pyst.float32.eps == 2.0**-23
    assert pyst.float64.tiny == 2.0**-1022
    assert pyst.int32.min == -(2**31) and pyst.int32.max == 2**31 - 1
    assert pyst.uint8.max == 255
    assert pyst.complex64.eps == pyst.float32.eps
    with pytest.raises(AttributeError, match="eps is not defined for dtype int64"):
        _ = pyst.int64.eps
    with pytest.raises(AttributeError):
        _ = pyst.string.max


def test_dtype_sizes():
    assert [getattr(pyst, n).itemsize for n in DTYPES] == [1, 1, 4, 8, 4, 8, 8, 16, 16]


@pytest.mark.serial
def test_thread_control():
    before = pyst.get_num_threads()
    try:
        pyst.set_num_threads(2)
        assert pyst.get_num_threads() == 2
        with pytest.raises(ValueError, match="set_num_threads: n must be between 1 and"):
            pyst.set_num_threads(0)
        with pytest.raises(TypeError):
            pyst.set_num_threads(2.0)
    finally:
        pyst.set_num_threads(before)


@pytest.mark.serial
def test_parallel_result_independent_of_threads():
    before = pyst.get_num_threads()
    try:
        results = set()
        for threads in (1, 3, pyst.get_num_threads() if before > 1 else 1, before):
            pyst.set_num_threads(threads)
            for _ in range(5):
                results.add(pyst._core._probe_parallel_sum(1_000_003, 4096).hex())
        assert len(results) == 1
    finally:
        pyst.set_num_threads(before)


def test_parallel_exception_propagates():
    with pytest.raises(ValueError, match="block 7 failed"):
        pyst._core._probe_parallel_raise(64, 7)
    # The pool stays usable afterwards.
    assert pyst._core._probe_parallel_sum(10_000, 100) == pyst._core._probe_parallel_sum(
        10_000, 100
    )


def test_linalg_error_is_value_error():
    assert issubclass(pyst.LinAlgError, ValueError)
    assert pyst.LinAlgError.__module__ == "pystat"


def test_warning_from_kernel_flags():
    with pytest.warns(pyst.warnings.CastWarning) as record:
        pyst._core._probe_warn(3, 1000)
    assert str(record[0].message) == (
        "_probe_warn: 3 of 1000 values had a fractional part and were truncated toward zero"
    )


def test_warning_filter_can_raise():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", pyst.warnings.CastWarning)
        with pytest.raises(pyst.warnings.CastWarning):
            pyst._core._probe_warn(1, 2)
