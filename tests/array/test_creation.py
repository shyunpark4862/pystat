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


def unaligned(dtype, shape):
    """A NumPy array of distinct values whose memory starts one byte off its item alignment."""
    count = math.prod(shape)
    item = np.dtype(dtype).itemsize
    raw = bytearray(count * item + 1)
    a = np.frombuffer(raw, dtype=dtype, offset=1, count=count).reshape(shape)
    a[...] = np.arange(count).reshape(shape) % 7 - 3
    assert not a.flags.aligned
    return a


@pytest.mark.parametrize("dtype", ["int32", "int64", "float32", "float64", "complex128"])
def test_asarray_copies_unaligned_buffers(dtype):
    # Every array is item-aligned: memory that is not is copied, and the kernels that read
    # elements through typed pointers then work on the copy (also under ASan and UBSan).
    a = unaligned(dtype, (6, 5))
    b = pyst.asarray(a)
    assert b.dtype.name == dtype and b.shape == (6, 5)
    assert not np.shares_memory(b.to_numpy(), a)
    assert np.array_equal(b.to_numpy(), a)
    a[0, 0] = 99
    assert b[0, 0] == -3
    assert pyst.sum(b) == a.sum() - 99 - 3
    if dtype != "complex128":
        assert np.array_equal(pyst.sort(b, axis=0).to_numpy(), np.sort(b.to_numpy(), axis=0))
    assert np.array_equal((b @ b.T).to_numpy(), b.to_numpy() @ b.to_numpy().T)
    mask = np.arange(30).reshape(6, 5) % 3 == 0
    got = pyst.where(pyst.asarray(mask), b, b + 1).to_numpy()
    assert np.array_equal(got, np.where(mask, b.to_numpy(), b.to_numpy() + 1))
    assert np.array_equal((b + b).to_numpy(), 2 * b.to_numpy())


def test_asarray_copies_buffers_with_unaligned_strides():
    # A field of a packed record: aligned start, strides of 12 bytes for 8-byte elements.
    records = np.zeros(5, dtype=[("a", "i4"), ("b", "f8")])
    records["b"] = np.arange(5.0)
    b = pyst.asarray(records["b"])
    assert values(b) == [0.0, 1.0, 2.0, 3.0, 4.0]
    records["b"][0] = 7.0
    assert b[0] == 0.0
    assert pyst.sum(b) == 10.0


def test_asarray_of_unaligned_memoryview():
    view = memoryview(bytearray(41))[1:].cast("d")
    b = pyst.asarray(view)
    assert b.shape == (5,) and values(b) == [0.0] * 5
    assert b.to_numpy().ctypes.data % 8 == 0


def test_aligned_buffers_are_not_copied():
    a = np.arange(12.0).reshape(3, 4)[1:, ::2]
    assert np.shares_memory(pyst.asarray(a).to_numpy(), a)


def _set_dlpack_device(capsule, device_type):
    """Mark the tensor of a fresh DLPack capsule as living on another device."""
    import ctypes

    get = ctypes.pythonapi.PyCapsule_GetPointer
    get.restype = ctypes.c_void_p
    get.argtypes = [ctypes.py_object, ctypes.c_char_p]
    versioned = ctypes.pythonapi.PyCapsule_IsValid(
        ctypes.py_object(capsule), ctypes.c_char_p(b"dltensor_versioned")
    )
    name = b"dltensor_versioned" if versioned else b"dltensor"
    # The DLTensor's device follows its data pointer; in the versioned managed tensor the
    # DLTensor follows the version, the context, the deleter and the flags (8 bytes each).
    offset = 40 if versioned else 8
    ctypes.c_int32.from_address(get(capsule, name) + offset).value = device_type


class DLPackOnly:
    """A producer with DLPack only (no buffer protocol), handing on the capsules of an array."""

    def __init__(self, array, device=(1, 0), legacy=False):
        self.array = array
        self.device = device
        self.legacy = legacy

    def __dlpack__(self, **options):
        if self.legacy:
            if options:
                raise TypeError("__dlpack__() takes no keyword arguments")
            capsule = self.array.__dlpack__()
        else:
            capsule = self.array.__dlpack__(**options)
        if self.device[0] != 1:
            _set_dlpack_device(capsule, self.device[0])
        return capsule

    def __dlpack_device__(self):
        return self.device


DLPACK_DTYPES = [
    ("bool", pyst.bool),
    ("uint8", pyst.uint8),
    ("int32", pyst.int32),
    ("int64", pyst.int64),
    ("float32", pyst.float32),
    ("float64", pyst.float64),
    ("complex64", pyst.complex64),
    ("complex128", pyst.complex128),
    ("int8", pyst.int32),
    ("int16", pyst.int32),
    ("uint16", pyst.int32),
    ("uint32", pyst.int64),
    ("uint64", pyst.int64),
    ("float16", pyst.float32),
]


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("name, expected", DLPACK_DTYPES)
def test_asarray_dlpack_dtypes(name, expected, legacy):
    a = (np.arange(12) % 5).astype(name).reshape(3, 4)
    b = pyst.asarray(DLPackOnly(a, legacy=legacy))
    assert b.dtype is expected and b.shape == (3, 4)
    assert np.array_equal(b.to_numpy(), a.astype(b.to_numpy().dtype))
    if name == expected.name:
        assert np.shares_memory(b.to_numpy(), a)


@pytest.mark.parametrize("legacy", [False, True])
def test_asarray_dlpack_strided_views(legacy):
    base = np.arange(60.0).reshape(6, 10)
    for view in (base[::2, 1::3], base[::-1, ::-2], base.T, base[:, 4:5]):
        b = pyst.asarray(DLPackOnly(view, legacy=legacy))
        assert np.array_equal(b.to_numpy(), view)
        assert np.shares_memory(b.to_numpy(), base)
    b = pyst.asarray(DLPackOnly(base[1:, ::3], legacy=legacy))
    base[1, 0] = -5.0
    assert b[0, 0] == -5.0
    b[0, 1] = 8.0
    assert base[1, 3] == 8.0


def test_asarray_dlpack_read_only():
    a = np.arange(4.0)
    a.flags.writeable = False
    b = pyst.asarray(DLPackOnly(a))
    assert values(b) == [0.0, 1.0, 2.0, 3.0]
    with pytest.raises(ValueError, match="read-only"):
        b[0] = 1.0
    with pytest.raises(ValueError, match="read-only"):
        pyst.asarray(DLPackOnly(a[::2]))[:] = 0.0


def test_asarray_dlpack_empty_and_unaligned():
    for shape in [(0,), (3, 0), (0, 4)]:
        b = pyst.asarray(DLPackOnly(np.zeros(shape, dtype=np.int32)))
        assert b.shape == shape and b.dtype is pyst.int32
    a = unaligned("float64", (4, 3))
    b = pyst.asarray(DLPackOnly(a))
    assert np.array_equal(b.to_numpy(), a) and not np.shares_memory(b.to_numpy(), a)
    assert pyst.sum(b, axis=0).shape == (3,)


def test_asarray_dlpack_keeps_the_producer_alive():
    import gc
    import weakref

    a = np.arange(1000.0)
    ref = weakref.ref(a)
    b = pyst.asarray(DLPackOnly(a))
    del a
    gc.collect()
    assert ref() is not None and b[999] == 999.0
    view = b[10:20]
    del b
    gc.collect()
    assert ref() is not None and view[0] == 10.0
    del view
    gc.collect()
    assert ref() is None


def test_asarray_dlpack_errors():
    with pytest.raises(ValueError, match="device type 2.*CPU memory only"):
        pyst.asarray(DLPackOnly(np.arange(3.0), device=(2, 0)))
    with pytest.raises(ValueError, match="device type 2.*CPU memory only"):
        pyst.asarray(DLPackOnly(np.arange(3.0), device=(2, 0), legacy=True))

    class Failing:
        def __dlpack__(self, **options):
            raise AttributeError("inner failure")

    with pytest.raises(AttributeError, match="inner failure"):
        pyst.asarray(Failing())
    with pytest.raises(ValueError, match="zero-dimensional"):
        pyst.asarray(DLPackOnly(np.array(1.0)))
    capsule = np.arange(3.0).__dlpack__()
    reused = DLPackOnly(None)
    reused.__dlpack__ = lambda **options: capsule
    assert values(pyst.asarray(reused)) == [0.0, 1.0, 2.0]
    with pytest.raises(TypeError, match="no unused DLPack capsule"):
        pyst.asarray(reused)
    with pytest.raises(TypeError, match="buffer protocol or __dlpack__"):
        pyst.asarray(object())


@pytest.mark.parametrize(
    "name", ["bool", "uint8", "int32", "int64", "float32", "float64", "complex64", "complex128"]
)
def test_dlpack_export_dtypes_and_views(name):
    a = pyst.asarray((np.arange(24) % 5).astype(name).reshape((4, 6)))
    for view in (a, a.T, a[::2, ::-3], a[1:2], a[:, :0], a.reshape((2, 3, 4))[:, ::-1, 1:]):
        b = np.from_dlpack(view)
        assert b.dtype == np.dtype(name) and np.array_equal(b, view.to_numpy())
        assert np.shares_memory(b, view.to_numpy()) or b.size == 0
        # Both capsule kinds read back through pystat's own import.
        for legacy in (False, True):
            assert np.array_equal(pyst.asarray(DLPackOnly(view, legacy=legacy)).to_numpy(), b)


def test_dlpack_export_shares_memory_and_read_only():
    a = pyst.asarray(np.arange(6.0))
    np.from_dlpack(a)[0] = 7.0
    assert a[0] == 7.0
    r = pyst.asarray(np.frombuffer(bytes(48), dtype=np.float64))
    assert not np.from_dlpack(r).flags.writeable
    assert not pyst.asarray(DLPackOnly(r)).to_numpy().flags.writeable
    with pytest.raises(ValueError, match="read-only.*legacy capsule"):
        r.__dlpack__()
    producer = DLPackOnly(None)
    producer.__dlpack__ = lambda **options: r.__dlpack__(copy=True)
    copied = pyst.asarray(producer)
    copied[0] = 1.0
    assert copied[0] == 1.0 and r[0] == 0.0
    assert a.__dlpack_device__() == (1, 0)


def test_dlpack_export_keeps_the_buffer_alive():
    import gc
    import weakref

    base = np.arange(1000.0)
    ref = weakref.ref(base)
    a = pyst.asarray(base)
    del base
    b = np.from_dlpack(a[10:])
    del a
    gc.collect()
    assert ref() is not None and b[0] == 10.0
    del b
    gc.collect()
    assert ref() is None
    # A capsule no consumer took releases its tensor too.
    base = np.arange(10.0)
    ref = weakref.ref(base)
    capsule = pyst.asarray(base).__dlpack__(max_version=(1, 0))
    del base
    gc.collect()
    assert ref() is not None
    del capsule
    gc.collect()
    assert ref() is None


def test_dlpack_export_errors():
    a = pyst.zeros(3)
    with pytest.raises(TypeError, match="string array"):
        pyst.array(["a"]).__dlpack__()
    with pytest.raises(ValueError, match="not the CPU"):
        a.__dlpack__(dl_device=(2, 0))
    with pytest.raises(ValueError, match="stream"):
        a.__dlpack__(stream=1)
    with pytest.raises(TypeError, match="max_version"):
        a.__dlpack__(max_version=1)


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
