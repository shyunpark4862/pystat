# SPDX-License-Identifier: MIT
"""Regressions in the array core: empty products, overlapping out, integer limits, rounding."""

import math
import random
import re
import warnings

import numpy as np
import pytest

import pystat as pyst


@pytest.mark.parametrize("dtype", ["float64", "float32", "complex128", "int64", "uint8"])
@pytest.mark.parametrize(
    "a, b", [((2, 0), (0, 3)), ((2, 3), (3, 0)), ((0,), (0,)), ((2, 0), (0,)), ((0, 0), (0, 0))]
)
def test_matmul_with_empty_extents(dtype, a, b):
    r = pyst.zeros(a, dtype=dtype) @ pyst.zeros(b, dtype=dtype)
    want = np.zeros(a) @ np.zeros(b)
    if isinstance(r, pyst.ndarray):
        assert r.shape == want.shape and not np.any(r.to_numpy())
    else:
        assert r == 0


def test_integer_products_accumulate_in_int64():
    u = pyst.asarray(np.array([[200]], dtype=np.uint8))
    r = u @ u
    assert r.dtype == pyst.int64 and r.to_numpy().tolist() == [[40000]]
    v = pyst.asarray(np.array([200, 200], dtype=np.uint8))
    assert pyst.einsum("i,i->", (v, v)) == 80000
    assert pyst.einsum("i,i->i", (v, v)).dtype == pyst.int64


def test_einsum_validation():
    with pytest.raises(ValueError, match="appears twice"):
        pyst.einsum("ij->ii", (pyst.zeros((2, 2)),))
    with pytest.raises(TypeError, match="numeric"):
        pyst.einsum("i->", (pyst.array(["a"]),))
    m = pyst.zeros((2, 3))
    with pytest.raises(ValueError, match="output has no '...'"):
        pyst.einsum("...i->i", (m,))
    with pytest.raises(ValueError, match="outside an ellipsis"):
        pyst.einsum("..i", (m,))
    with pytest.raises(ValueError, match="do not broadcast"):
        pyst.einsum("...,...", (m, pyst.zeros((3, 3))))
    with pytest.raises(ValueError, match="names more axes"):
        pyst.einsum("ijk...", (m,))


def test_out_overlapping_the_input():
    y = pyst.arange(0, 6).astype("float64") + 1
    pyst.exp(y[::-1], out=y)
    assert np.allclose(y.to_numpy(), np.exp(np.arange(6, 0, -1.0)))
    y = pyst.arange(0, 5).astype("float64")
    pyst.exp(y[:4], out=y[1:])
    assert np.allclose(y.to_numpy(), [0, 1, math.e, math.e**2, math.e**3])
    y = pyst.arange(0, 5).astype("float64")
    pyst.maximum(y[:4], y[:4], out=y[1:])
    assert y.to_numpy().tolist() == [0, 0, 1, 2, 3]
    y = pyst.arange(0, 5).astype("float64")
    pyst.atan2(y[::-1], y, out=y)
    assert np.allclose(y.to_numpy(), np.arctan2(np.arange(4, -1, -1.0), np.arange(5.0)))


def test_integer_mean_does_not_wrap():
    assert pyst.mean(pyst.asarray(np.array([2**62, 2**62]))) == 2.0**62
    m = pyst.asarray(np.full((3, 4), 2**62))
    assert pyst.mean(m, axis=0).to_numpy().tolist() == [2.0**62] * 4


def test_integer_arange_near_the_limits():
    assert pyst.arange(0, 2**63 - 1, step=2**62).to_numpy().tolist() == [0, 2**62]
    assert pyst.arange(-(2**63), 2**63 - 1, step=2**62).size == 4
    assert pyst.arange(2**63 - 1, -(2**63), step=-(2**62)).size == 4
    assert pyst.eye(3, k=2**63 - 1).to_numpy().sum() == 0


def test_round_with_negative_digits_matches_python():
    values = [1e300, 1.2345, 7.5e25, -149.6, 150.0, 250.0, -0.0, 45.0, 55.0, 5e-324]
    for k in (1, 2, 3, 25, 308, 400):
        got = round(pyst.array(values), -k).to_numpy().tolist()
        want = [round(v, -k) for v in values]
        assert [repr(g) for g in got] == [repr(w) for w in want]
    rng = random.Random(1)
    xs = [rng.uniform(-1e6, 1e6) for _ in range(500)]
    assert round(pyst.array(xs), -2).to_numpy().tolist() == [round(v, -2) for v in xs]


def test_clip_bounds_saturate():
    u = pyst.asarray(np.array([1, 200], dtype=np.uint8))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert pyst.clip(u, low=5, high=300).to_numpy().tolist() == [5, 200]
        assert pyst.clip(u, low=-5, high=300).to_numpy().tolist() == [1, 200]
        assert pyst.clip(u, low=2**70).to_numpy().tolist() == [255, 255]


def test_size_checks_before_work():
    for f in (
        lambda: pyst.repeat(pyst.arange(0, 3), 2**62),
        lambda: pyst.tile(pyst.arange(0, 3), (2**62,)),
        lambda: pyst.ravel_index(([2**40], [0]), (2**41, 2**30)),
    ):
        with pytest.raises(ValueError, match="too many elements"):
            f()
    assert pyst.zeros((2**62, 2**62, 0)).shape == (2**62, 2**62, 0)
    assert pyst.repeat(pyst.zeros((2, 2)), 2).shape == (2, 4)  # the last axis by default


def test_variance_rules():
    with pytest.raises(ValueError, match="ddof"):
        pyst.var(pyst.array([1.0, 2.0]), ddof=2, weights=pyst.array([0.5, 0.5]))
    with pytest.raises(ValueError, match="non-negative"):
        pyst.var(pyst.array([1.0, 2.0]), ddof=-1)


def test_argument_checks():
    inf, nan = math.inf, math.nan
    with pytest.raises(ValueError, match="histogram"):
        pyst.histogram(pyst.array([1.0, inf, 2.0]), bins=3)
    with pytest.raises(ValueError, match="histogram"):
        pyst.histogram(pyst.array([1.0]), bins=2, range=(3, 1))
    with pytest.raises(ValueError, match="histogram"):
        pyst.histogram(pyst.array([1.0]), bins=pyst.array([0.0, nan, 3.0]))
    with pytest.raises(ValueError, match="range applies"):
        pyst.histogram(pyst.array([1.0]), bins=pyst.array([0.0, 3.0]), range=(0, 1))
    with pytest.raises(TypeError, match="expected a number for 'q'"):
        pyst.quantile(pyst.array([1.0, 2.0]), [0.5])
    with pytest.raises(ValueError, match="^median:"):
        pyst.median(pyst.zeros(0))
    with pytest.raises(ValueError, match="value applies"):
        pyst.pad(pyst.arange(0, 3), 1, mode="edge", value=5)
    with pytest.raises(ValueError, match="rng applies"):
        pyst.random.halton(2, 2, scramble=False, rng=pyst.random.Generator(1))


def test_one_cast_warning_per_call():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pyst.pad(pyst.arange(0, 3), 1, value=0.5)
    assert len(w) == 1 and "1 of 1 values" in str(w[0].message)
    assert pyst.pad(pyst.array(["a"]), 1).to_numpy().tolist() == ["", "a", ""]


def test_repr_rebuilds_the_array():
    namespace = dict(vars(pyst))
    namespace["pyst"] = pyst
    for a in (
        pyst.zeros((2, 0, 3)),
        pyst.zeros((3, 0), dtype="string"),
        pyst.asarray(np.array([complex(math.nan, math.inf), 1 + 2j, complex(2, -math.inf)])),
        pyst.zeros((0,), dtype="int32"),
    ):
        b = eval(repr(a), namespace)  # noqa: S307
        assert b.shape == a.shape and b.dtype == a.dtype
        if a.dtype != pyst.string:
            assert np.array_equal(b.to_numpy(), a.to_numpy(), equal_nan=True)


def test_string_min_max():
    s = pyst.array([["abc", "Hello", "b"], ["z", "a", "m"]])
    assert pyst.min(s) == "Hello" and pyst.max(s) == "z" and pyst.argmax(s) == 3
    assert pyst.min(s, axis=1).to_numpy().tolist() == ["Hello", "a"]
    assert pyst.argmin(s, axis=0).to_numpy().tolist() == [0, 0, 0]
    with pytest.raises(TypeError, match="strings support"):
        pyst.sum(s)


def test_python_scalars_in_elementwise_functions():
    assert pyst.isclose(1.0, 1.0) is True
    assert pyst.clip(2.0, low=0, high=1) == 1.0
    assert pyst.where(True, 1.0, 2.0) == 1.0
    assert pyst.where(pyst.array([True, False]), 1.0, 2.0).to_numpy().tolist() == [1.0, 2.0]


def test_angle_of_integers_and_inplace_warnings():
    assert pyst.angle(pyst.array([1, -2])).to_numpy().tolist() == [0.0, math.pi]
    u = pyst.arange(0, 4).astype("uint8")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        u += 300
    assert len(w) == 1 and "1 of 1 values" in str(w[0].message)
    assert u.to_numpy().tolist() == [44, 45, 46, 47]


def test_overlap_is_found_across_imports_of_one_buffer():
    # Two imports of one NumPy array are different buffers over the same memory.
    n = np.arange(6.0)
    a, b = pyst.asarray(n), pyst.asarray(n)
    assert pyst.shares_memory(a, b)
    a[::-1] = b
    assert n.tolist() == [5.0, 4.0, 3.0, 2.0, 1.0, 0.0]
    n = np.arange(6.0)
    a, b = pyst.asarray(n), pyst.asarray(n)
    a[pyst.arange(5, -1, step=-1)] = b
    assert n.tolist() == [5.0, 4.0, 3.0, 2.0, 1.0, 0.0]
    n = np.arange(6.0)
    a, b = pyst.asarray(n), pyst.asarray(n)
    pyst.cumsum(b[::-1], out=a)
    assert n.tolist() == [5.0, 9.0, 12.0, 14.0, 15.0, 15.0]
    assert not pyst.shares_memory(pyst.asarray(n[:3]), pyst.asarray(n[3:]))


def _get_buffer(obj, flags):
    """Request a buffer of `obj` with PyObject_GetBuffer; True when the export succeeds."""
    import ctypes

    view = (ctypes.c_char * 256)()  # room for a Py_buffer
    api = ctypes.pythonapi
    api.PyObject_GetBuffer.argtypes = [ctypes.py_object, ctypes.c_void_p, ctypes.c_int]
    api.PyBuffer_Release.argtypes = [ctypes.c_void_p]
    try:
        api.PyObject_GetBuffer(obj, view, flags)
    except BufferError:
        return False
    api.PyBuffer_Release(view)
    return True


def test_buffer_export_honours_the_requested_layout():
    strides, c_order, f_order, any_order = 0x18, 0x38, 0x58, 0x98
    c = pyst.zeros((3, 4))
    f = c.T
    gappy = pyst.zeros((4, 4))[::2]
    assert _get_buffer(c, c_order) and not _get_buffer(c, f_order) and _get_buffer(c, any_order)
    assert not _get_buffer(f, c_order) and _get_buffer(f, f_order) and _get_buffer(f, any_order)
    assert not _get_buffer(gappy, any_order) and _get_buffer(gappy, strides)


@pytest.mark.parametrize(
    "dtype, value",
    [("float32", 1j), ("float32", 2.5), ("uint8", 3), ("int32", 2.5), ("bool", 2), ("int64", 1j)],
)
def test_where_promotes_python_scalars_like_operators(dtype, value):
    x = pyst.zeros((3,), dtype=dtype)
    c = pyst.array([True, False, True])
    want = (x + value).dtype
    assert pyst.where(c, x, value).dtype == want
    assert pyst.where(c, value, x).dtype == want
    assert pyst.result_dtype([x, value]) == want


def test_creation_errors_name_the_function():
    with pytest.raises(ValueError, match="^zeros: "):
        pyst.zeros((-1,))
    with pytest.raises(ValueError, match="^full: "):
        pyst.full((2, -3), 1.0)
    with pytest.raises(ValueError, match="^zeros: "):
        pyst.zeros((2**40, 2**40))


def test_number_options_reject_bool_and_other_objects():
    class Half:
        def __float__(self):
            return 0.5

    x = pyst.zeros((2,))
    for value in (True, Half(), "1"):
        with pytest.raises(TypeError, match="^linspace: "):
            pyst.linspace(value, 1.0, 3)
        with pytest.raises(TypeError, match="^linspace: "):
            pyst.linspace(0.0, value, 3)
        with pytest.raises(TypeError, match="^isclose: "):
            pyst.isclose(x, x, rtol=value)
        with pytest.raises(TypeError, match="^allclose: "):
            pyst.allclose(x, x, atol=value)
    with pytest.raises(ValueError, match="^isclose: "):
        pyst.isclose(x, x, rtol=math.nan)
    assert pyst.linspace(0, 2, 3).to_numpy().tolist() == [0.0, 1.0, 2.0]
    assert pyst.allclose(x, x + 1e-12, atol=1e-9)


@pytest.mark.parametrize(
    "option, value", [("threshold", -5), ("width", 0), ("edge_items", -1), ("edge_items", 0)]
)
def test_print_options_are_validated(option, value):
    before = repr(pyst.arange(0, 2000))
    with pytest.raises(ValueError, match="^set_print_options: "):
        pyst.set_print_options(**{"threshold": 10, option: value})
    assert repr(pyst.arange(0, 2000)) == before


def test_read_only_errors_share_one_wording():
    x = pyst.broadcast_to(pyst.zeros((3,)), (2, 3))
    hint = "the array is read-only; write into a writeable copy made with x.copy()"
    for write in (
        lambda: x.__setitem__(0, 1.0),
        lambda: x.__setitem__((0, 1), 1.0),
        lambda: x.__setitem__(pyst.array([0]), 1.0),
        lambda: x.__iadd__(1.0),
    ):
        with pytest.raises(ValueError, match=re.escape(hint)):
            write()
    with pytest.raises(ValueError, match="out is read-only; pass a writeable array"):
        pyst.sum(pyst.zeros((2, 3)), axis=0, out=x[0])
    with pytest.raises(ValueError, match="out is read-only; pass a writeable array"):
        pyst.exp(pyst.zeros((2, 3)), out=x)


def test_cast_warning_totals_count_each_converted_value_once():
    with pytest.warns(pyst.warnings.CastWarning, match=r"^array: 1 of 3 "):
        pyst.array([1.0, 2.0, 10**400])
    with pytest.warns(pyst.warnings.CastWarning, match=r"^full: 1 of 1 "):
        pyst.full((4,), 300, dtype=pyst.uint8)
    x = pyst.zeros((4,), dtype=pyst.uint8)
    with pytest.warns(pyst.warnings.CastWarning, match=r"^assignment: 1 of 1 "):
        x[1:] = 300
    with pytest.warns(pyst.warnings.CastWarning, match=r"^assignment: 1 of 1 "):
        x[0] = 300
    with pytest.warns(pyst.warnings.CastWarning, match=r"^__add__: 1 of 1 "):
        x + 300


def test_float32_cast_keeps_the_callers_floating_point_flags():
    import ctypes

    libc = ctypes.CDLL(None)
    overflow, underflow = 4, 8  # FE_OVERFLOW and FE_UNDERFLOW on arm64
    flags = overflow | underflow
    x = pyst.full((5000,), 1.5)
    libc.feclearexcept(flags)
    libc.feraiseexcept(overflow)
    x.astype(pyst.float32)
    assert libc.fetestexcept(flags) == overflow
    libc.feclearexcept(flags)
    with pytest.warns(pyst.warnings.CastWarning):
        pyst.full((5000,), 1e300).astype(pyst.float32)
    assert libc.fetestexcept(flags) == 0


@pytest.mark.parametrize("dtype", ["int8", "int16", "uint16", "uint32", "uint64", "float16"])
@pytest.mark.parametrize("n", [5, 300_000])
def test_foreign_buffers_convert_in_any_layout(dtype, n):
    base = (np.arange(2 * n * 3) % 100).astype(dtype).reshape(2 * n, 3)
    for view in (base, base[::-2, ::-1], base.T):
        r = pyst.asarray(view).to_numpy()
        assert r.shape == view.shape and np.array_equal(r, view.astype(r.dtype))


def test_foreign_uint64_counts_wrapped_values():
    with pytest.warns(pyst.warnings.CastWarning, match=r"^asarray: 2 of 6 "):
        r = pyst.asarray(np.array([1, 2**63, 2**64 - 1, 4, 5, 6], dtype=np.uint64)[::-1])
    assert r.to_numpy().tolist() == [6, 5, 4, -1, -(2**63), 1]


def test_take_along_axis_needs_integer_indices():
    x = pyst.asarray(np.arange(12.0).reshape(3, 4))
    for bad in (pyst.zeros((3, 1)), pyst.full((3, 1), True)):
        with pytest.raises(TypeError, match="^take_along_axis: indices must have an integer"):
            pyst.take_along_axis(x, bad, axis=1)
    i = pyst.asarray(np.array([[3], [0], [-1]], dtype=np.int32))
    r = pyst.take_along_axis(x, i, axis=1).to_numpy()
    assert r.tolist() == np.take_along_axis(x.to_numpy(), np.array([[3], [0], [-1]]), 1).tolist()
    # Broadcasting on the other axes, and along a strided view.
    v = pyst.asarray(np.arange(24.0).reshape(2, 3, 4))[:, ::-1]
    j = pyst.asarray(np.array([[[1, 0]]]))
    want = np.take_along_axis(v.to_numpy(), np.broadcast_to(np.array([[[1, 0]]]), (2, 3, 2)), 2)
    assert pyst.take_along_axis(v, j, axis=2).to_numpy().tolist() == want.tolist()
    with pytest.raises(IndexError, match="^take_along_axis: index 4 is out of bounds"):
        pyst.take_along_axis(x, pyst.asarray(np.array([[4]])), axis=1)


def test_large_calls_from_several_threads():
    # These run without the GIL above the release threshold; concurrent calls give the results
    # of a single call.
    import threading

    x = pyst.asarray(np.random.default_rng(1).uniform(-2.0, 2.0, (300, 200)))
    i = pyst.asarray(np.argsort(x.to_numpy(), axis=1))
    calls = [
        lambda: x.astype(pyst.float32),
        lambda: x.copy(),
        lambda: pyst.array(x, dtype=pyst.complex64),
        lambda: pyst.cumsum(x, axis=0),
        lambda: pyst.softmax(x),
        lambda: pyst.concat((x, x), axis=1),
        lambda: pyst.diff(x, n=2),
        lambda: pyst.where(x > 0, x, 0.0),
        lambda: pyst.clip(x, low=-1.0, high=1.0),
        lambda: pyst.pad(x, 2, mode="reflect"),
        lambda: pyst.tile(x, (2, 1)),
        lambda: pyst.repeat(x, 2, axis=0),
        lambda: pyst.take_along_axis(x, i, axis=1),
    ]
    expected = [c().to_numpy().tobytes() for c in calls]
    results = [None] * 4

    def work(k):
        results[k] = [c().to_numpy().tobytes() for c in calls]

    threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == [expected] * 4


@pytest.mark.parametrize(
    "source, dtype, text",
    [
        (
            np.array([1.5, 2.0]),
            "int32",
            "1 of 2 values had a fractional part and were truncated toward zero",
        ),
        (
            np.array([1e10, -2.0]),
            "uint8",
            "2 of 2 values were outside the range of the integer dtype and were saturated to its "
            "nearest bound",
        ),
        (
            np.array([np.nan, np.inf, 1.0], dtype=np.float32),
            "int64",
            "2 of 3 values were nan or infinite and became 0 for nan and the nearest bound for inf",
        ),
        (
            np.array([1.5, 1e300, 1.0]),
            "int32",
            "2 of 3 values had a fractional part or were outside the range of the integer dtype "
            "and were truncated toward zero or saturated to its nearest bound",
        ),
        (
            np.array([1.5, 1e300, np.nan]),
            "int64",
            "3 of 3 values had a fractional part, were outside the range of the integer dtype or "
            "were nan or infinite and were truncated toward zero, saturated to its nearest bound, "
            "or became 0 for nan",
        ),
        (
            np.array([1e300, 1.0]),
            "float32",
            "1 of 2 values were outside the range of the narrower dtype and became infinite or "
            "zero",
        ),
        (
            np.array([2**62 + 1]),
            "float64",
            "1 of 1 integers had more digits than the floating-point dtype holds and were rounded "
            "to the nearest value",
        ),
        (
            np.array([300, 1]),
            "uint8",
            "1 of 2 values were out of range and wrapped around (two's complement)",
        ),
        (
            np.array([1 + 1j]),
            "float64",
            "1 of 1 values had a nonzero imaginary part and it was dropped",
        ),
    ],
)
def test_cast_warnings_name_the_kind_of_loss(source, dtype, text):
    with pytest.warns(pyst.warnings.CastWarning, match=f"^astype: {re.escape(text)}$"):
        pyst.asarray(source).astype(dtype)


@pytest.mark.parametrize(
    "edge, dtype, kind",
    [
        (-(2.0**31) - 0.5, "int32", "had a fractional part and"),
        (-(2.0**31) - 1.0, "int32", "or were outside the range"),
        (2.0**31 - 0.5, "int32", "had a fractional part and"),
        (2.0**31, "int32", "or were outside the range"),
        (-0.5, "uint8", "had a fractional part and"),
        (-1.0, "uint8", "or were outside the range"),
        (255.5, "uint8", "had a fractional part and"),
        (256.0, "uint8", "or were outside the range"),
        (-(2.0**63), "int64", "had a fractional part and"),
        (2.0**63, "int64", "or were outside the range"),
        (np.nan, "int64", "or were nan or infinite"),
    ],
)
def test_cast_warning_kinds_at_the_range_bounds(edge, dtype, kind):
    # Long enough for the vector loops, with the edge value in a vector lane and in the tail.
    for at in (5, 36):
        source = np.full(37, 1.5)
        source[at] = edge
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pyst.asarray(source).astype(dtype)
        assert len(caught) == 1 and kind in str(caught[0].message)


def test_scalar_cast_warnings_name_the_kind_of_loss():
    x = pyst.zeros((2,), dtype=pyst.int32)
    with pytest.warns(
        pyst.warnings.CastWarning,
        match="^assignment: 1 of 1 values had a fractional part and were truncated toward zero$",
    ):
        x[0] = 2.5
    with pytest.warns(pyst.warnings.CastWarning, match="^assignment: 1 of 1 values were nan"):
        x[0] = float("nan")


def test_text_cast_warnings_name_the_result():
    s = pyst.array(["x", "1"])
    with pytest.warns(
        pyst.warnings.CastWarning, match="could not be read as numbers and became nan"
    ):
        s.astype(pyst.float64)
    with pytest.warns(pyst.warnings.CastWarning, match="and became 0$"):
        s.astype(pyst.int64)
    with pytest.warns(pyst.warnings.CastWarning, match="and became False$"):
        s.astype(pyst.bool)


def test_partition_of_strings_names_partition():
    s = pyst.array(["b", "a", "c"])
    with pytest.raises(ValueError, match="^partition: k=5"):
        pyst.partition(s, 5)
    assert pyst.partition(s, 0).to_numpy().tolist()[0] == "a"


@pytest.mark.parametrize("n", [1, 15, 16, 17, 100])
def test_classification_of_float64_against_numpy(n):
    g = np.random.default_rng(n)
    a = g.uniform(-1, 1, n)
    for value, p in ((np.inf, 0.2), (-np.inf, 0.1), (np.nan, 0.2), (-0.0, 0.1), (5e-324, 0.1)):
        a[g.random(n) < p] = value
    for ours, theirs in (
        (pyst.isnan, np.isnan),
        (pyst.isinf, np.isinf),
        (pyst.isfinite, np.isfinite),
    ):
        assert ours(pyst.asarray(a)).to_numpy().tolist() == theirs(a).tolist()


@pytest.mark.parametrize("dtype", ["int64", "int32", "uint8"])
@pytest.mark.parametrize("n", [1, 15, 16, 17, 33, 1000])
def test_integer_extremes_at_every_position(dtype, n):
    info = np.iinfo(dtype)
    for at in sorted({0, n // 2, n - 1}):
        for value in (info.min, info.max):
            a = np.full(n, (int(info.min) + int(info.max)) // 2, dtype=dtype)
            a[at] = value
            assert pyst.max(pyst.asarray(a)) == a.max()
            assert pyst.min(pyst.asarray(a)) == a.min()
