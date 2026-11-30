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


# Large enough that every reduction runs in dozens of parallel blocks (kBlockElements in
# cpp/base/thread_pool.hpp), more than there are threads.
PARALLEL_SIZE = 4_000_003


@pytest.mark.serial
@pytest.mark.parametrize("reduction", ["sum", "mean", "std", "log_sum_exp"])
def test_parallel_reduction_independent_of_threads(reduction):
    # The blocks of a parallel reduction combine in index order, so the bits do not depend on the
    # thread count or on which thread finishes first.
    x = pyst.random.uniform(shape=(PARALLEL_SIZE,), rng=pyst.random.Generator(3)) - 0.5
    f = getattr(pyst, reduction)
    before = pyst.get_num_threads()
    try:
        results = set()
        for threads in (1, 3, 10, before):
            pyst.set_num_threads(min(threads, before))
            for _ in range(3):
                results.add(float(f(x)).hex())
        assert len(results) == 1
    finally:
        pyst.set_num_threads(before)


def test_parallel_exception_propagates():
    # An exception thrown inside a worker-thread block reaches the caller.
    with pytest.raises(ValueError, match="_test_parallel_raise: block 7 failed"):
        pyst._core._test_parallel_raise(64, 7)
    # The pool stays usable afterwards.
    x = pyst.random.uniform(shape=(PARALLEL_SIZE,), rng=pyst.random.Generator(4))
    assert float(pyst.sum(x)) == float(pyst.sum(x))


def test_linalg_error_is_value_error():
    assert issubclass(pyst.LinAlgError, ValueError)
    assert pyst.LinAlgError.__module__ == "pystat"


def test_warning_from_kernel_flags():
    # Kernels count the affected values; the message is "<function>: <count> of <total> ...".
    x = pyst.array([300, 1, 2, -1] * 250)
    with pytest.warns(pyst.warnings.CastWarning) as record:
        x.astype("uint8")
    assert len(record) == 1
    assert str(record[0].message) == (
        "astype: 500 of 1000 values were out of range and wrapped around (two's complement)"
    )


def test_warning_filter_can_raise():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", pyst.warnings.CastWarning)
        with pytest.raises(pyst.warnings.CastWarning):
            pyst.array([1.5, 2.0]).astype("int32")
