# SPDX-License-Identifier: MIT
"""The typed element-wise loops: every operand layout, cast on load and block boundaries give the
same elements as one reference computation, and narrowing counts stay exact."""

import math
import operator
import warnings

import numpy as np
import pytest

import pystat as pyst

# Longer than one cast-on-load chunk (512) and than one parallel block (65536), with a tail.
N = 70001


def values(dtype, n, seed):
    rng = np.random.default_rng(seed)
    if dtype in ("uint8", "int32", "int64"):
        return rng.integers(1, 100, n).astype(dtype)
    if dtype == "bool":
        return rng.integers(0, 2, n).astype(bool)
    return (rng.standard_normal(n) * 10).astype(dtype)


def same(x, y):
    a, b = x.to_numpy(), y.to_numpy()
    assert x.dtype == y.dtype and a.shape == b.shape
    assert a.tobytes() == b.tobytes()


LAYOUTS = {
    "contiguous": lambda x: x,
    "strided": lambda x: x[::3],
    "reversed": lambda x: x[::-1],
}


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("op", [operator.add, operator.mul, operator.lt, operator.floordiv])
@pytest.mark.parametrize(
    ("da", "db"),
    [("float64", "float64"), ("float32", "int32"), ("int32", "int64"), ("uint8", "float64")],
)
def test_layouts_and_cast_on_load_agree(layout, op, da, db):
    a = pyst.asarray(values(da, N, 1))
    b = pyst.asarray(values(db, N, 2))
    view = LAYOUTS[layout]
    got = op(view(a), view(b))
    # Reference: contiguous copies already in the compute dtype, so no cast on load.
    compute = pyst.result_dtype([a, b])
    ca = view(a).astype(compute)
    cb = view(b).astype(compute)
    ref = op(ca, cb)
    same(got, ref)


@pytest.mark.parametrize("dtype", ["float64", "int32", "complex128"])
def test_scalar_operands_broadcast(dtype):
    a = pyst.asarray(values("float64", N, 3)).astype(dtype)
    s = a[5:6]
    same(a * s, a * pyst.broadcast_to(s, a.shape).astype(dtype))
    same(s - a, pyst.broadcast_to(s, a.shape).astype(dtype) - a)


def test_out_that_is_an_input():
    a = pyst.asarray(values("float64", N, 4))
    b = pyst.asarray(values("float64", N, 5))
    expected = a + b
    x = abs(a)
    assert pyst.sqrt(x, out=x) is x
    same(x, pyst.sqrt(abs(a)))
    y = b.astype("float64")
    y += a
    same(y, expected)
    z = b.astype("float64")
    assert pyst.maximum(a, z, out=z) is z
    same(z, pyst.maximum(a, b))


def test_inplace_with_a_scalar_and_with_itself():
    a = pyst.asarray(values("int32", N, 6))
    x = a.astype("int32")
    x *= 3
    same(x, a * 3)
    y = a.astype("int32")
    y += y
    same(y, a + a)


@pytest.mark.parametrize("threads", [1, 3, 10])
@pytest.mark.parametrize("n", [1000, 40000, 65536, 70001, 300007])
def test_block_plans_do_not_change_elements(threads, n):
    x = pyst.asarray(values("float64", n, 7))
    old = pyst.get_num_threads()
    try:
        pyst.set_num_threads(1)
        ref = [pyst.exp(x), x + x, x.astype("float32")]
        pyst.set_num_threads(threads)
        got = [pyst.exp(x), x + x, x.astype("float32")]
    finally:
        pyst.set_num_threads(old)
    for g, r in zip(got, ref, strict=True):
        same(g, r)


def count_cast(x, target):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        x.astype(target)
    if not caught:
        return 0
    return int(str(caught[0].message).split(": ")[1].split(" of ")[0])


def test_narrowing_counts_overflow_and_underflow_exactly():
    big = float.fromhex("0x1.ffffffp127")  # the midpoint above FLT_MAX: rounds to inf
    tiny = 2.0**-150  # the midpoint below the least subnormal: rounds to 0
    edges = [
        big,
        math.nextafter(big, 0),
        -big,
        tiny,
        math.nextafter(tiny, 1),
        -tiny,
        0.0,
        -0.0,
        math.inf,
        -math.inf,
        math.nan,
        1.0,
        1e-300,
        1e300,
    ]
    lossy = [
        True,
        False,
        True,
        True,
        False,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        True,
    ]
    # Placed at many positions, so that some chunks have no zero or infinite result at all.
    data = np.full(5000, 1.5)
    data[::7][: len(edges)] = edges
    expected = sum(lossy)
    assert count_cast(pyst.asarray(data), "float32") == expected
    assert count_cast(pyst.asarray(data)[::2], "float32") == sum(
        flag for k, flag in enumerate(lossy) if (7 * k) % 2 == 0
    )
    many = np.where(np.arange(200000) % 3 == 0, 0.0, 1e-310)
    assert count_cast(pyst.asarray(many), "float32") == int(np.count_nonzero(many))
