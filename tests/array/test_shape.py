# SPDX-License-Identifier: MIT
"""Shape and selection functions."""

import math

import numpy as np
import pytest

import pystat as pyst


def values(x):
    return x.to_numpy().tolist()


def test_stack_and_split():
    x = pyst.arange(0, 6).reshape((2, 3))
    assert pyst.stack([x, x]).shape == (2, 2, 3)
    assert pyst.stack([x, x], axis=-1).shape == (2, 3, 2)
    parts = pyst.split(pyst.arange(0, 7), indices=[2, 5])
    assert [values(p) for p in parts] == [[0, 1], [2, 3, 4], [5, 6]]
    with pytest.raises(ValueError, match="equal sections"):
        pyst.split(pyst.arange(0, 7), sections=3)
    with pytest.raises(ValueError, match="exactly one"):
        pyst.split(pyst.arange(0, 4))


def test_flip_is_a_view_and_roll_copies():
    x = pyst.arange(0, 4)
    f = pyst.flip(x)
    assert values(f) == [3, 2, 1, 0] and pyst.shares_memory(f, x)
    assert values(pyst.roll(x, -1)) == [1, 2, 3, 0]
    m = pyst.arange(0, 6).reshape((2, 3))
    assert values(pyst.roll(m, 1, axis=1)) == [[2, 0, 1], [5, 3, 4]]
    assert values(pyst.roll(m, 1)) == [[2, 0, 1], [5, 3, 4]]  # the last axis by default


def test_tile_and_repeat():
    assert values(pyst.tile(pyst.arange(0, 2), (3,))) == [0, 1, 0, 1, 0, 1]
    assert values(pyst.repeat(pyst.arange(0, 3), 2)) == [0, 0, 1, 1, 2, 2]
    assert values(pyst.repeat(pyst.arange(0, 3), pyst.array([1, 0, 2]))) == [0, 2, 2]


@pytest.mark.parametrize("dtype", ["bool", "uint8", "int32", "float64", "complex128"])
@pytest.mark.parametrize("shape", [(7,), (3, 5), (2, 3, 4), (40000,), (300, 200)])
@pytest.mark.parametrize("threads", [1, 3])
def test_repeat_along_each_axis(dtype, shape, threads):
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(5)
    a = (rng.uniform(size=shape) * 10).astype(dtype)
    x = pyst.asarray(a).copy()
    before = pyst.get_num_threads()
    pyst.set_num_threads(threads)
    try:
        for axis in range(len(shape)):
            n = shape[axis]
            for counts in (0, 1, 3, 6, rng.integers(0, 3, n), rng.integers(0, 9, n)):
                want = [
                    np.take(a, [i], axis=axis)
                    for i in range(n)
                    for _ in range(int(counts if np.isscalar(counts) else counts[i]))
                ]
                want = np.concatenate(want, axis=axis) if want else np.take(a, [], axis=axis)
                r = counts if np.isscalar(counts) else pyst.asarray(counts.astype("int32"))
                got = pyst.repeat(x, r, axis=axis).to_numpy()
                assert got.shape == want.shape and (got == want).all()
    finally:
        pyst.set_num_threads(before)
    # A strided view repeats its own elements.
    v = x[..., ::2] if len(shape) > 1 else x[::2]
    assert values(pyst.repeat(v, 2, axis=0)) == values(pyst.repeat(v.copy(), 2, axis=0))
    with pytest.raises(ValueError, match="non-negative"):
        pyst.repeat(x, -1, axis=0)


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("constant", [0, 0, 1, 2, 3, 0, 0]),
        ("edge", [1, 1, 1, 2, 3, 3, 3]),
        ("reflect", [3, 2, 1, 2, 3, 2, 1]),
        ("symmetric", [2, 1, 1, 2, 3, 3, 2]),
        ("wrap", [2, 3, 1, 2, 3, 1, 2]),
    ],
)
def test_pad_modes(mode, expected):
    assert values(pyst.pad(pyst.arange(1, 4), 2, mode=mode)) == expected


def test_where_and_clip():
    x = pyst.arange(0, 4)
    assert values(pyst.where(x > 1, x, 0.5)) == [0.5, 0.5, 2.0, 3.0]
    with pytest.raises(TypeError, match="bool array"):
        pyst.where(x, x, 0)
    assert values(pyst.clip(pyst.array([-2.0, 0.5, math.nan, 9.0]), low=0.0, high=1.0))[:2] == [
        0.0,
        0.5,
    ]


def test_where_clip_isclose_take_out():
    x = pyst.arange(0, 6) * 1.0
    out = pyst.zeros(6)
    assert pyst.where(x > 2, x, -1.0, out=out) is out
    assert values(out) == [-1.0, -1.0, -1.0, 3.0, 4.0, 5.0]
    # A strided out and outs that overlap an input give the result of a separate array.
    wide = pyst.zeros(12)
    assert pyst.where(x > 2, x, -1.0, out=wide[::2]) is not None
    assert values(wide[::2]) == values(out)
    y = pyst.arange(0, 6) * 1.0
    pyst.where(y > 2, y[::-1], y, out=y)
    assert values(y) == [0.0, 1.0, 2.0, 2.0, 1.0, 0.0]
    with pytest.raises(ValueError, match="out must have"):
        pyst.where(x > 2, x, -1.0, out=pyst.zeros(6, dtype=pyst.float32))
    with pytest.raises(TypeError, match="string results"):
        pyst.where(x > 2, pyst.array(["a"] * 6), "b", out=pyst.array(["c"] * 6))

    for low, high, want in [
        (1.0, 4.0, [1.0, 1.0, 2.0, 3.0, 4.0, 4.0]),
        (1.0, None, [1.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
        (None, 4.0, [0.0, 1.0, 2.0, 3.0, 4.0, 4.0]),
        (None, None, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
    ]:
        out = pyst.zeros(6)
        assert pyst.clip(x, low=low, high=high, out=out) is out
        assert values(out) == want
        y = pyst.arange(0, 6) * 1.0
        assert pyst.clip(y, low=low, high=high, out=y) is y and values(y) == want
        z = pyst.arange(0, 7) * 1.0
        pyst.clip(z[1:], low=low, high=high, out=z[:6])
        assert values(z[:6]) == [min(max(v, low or -9), high or 9) for v in range(1, 7)]

    out = pyst.zeros(3, dtype=pyst.bool)
    a = pyst.array([1.0, 2.0, 3.0])
    assert pyst.isclose(a, pyst.array([1.0, 2.5, 3.0]), out=out) is out
    assert values(out) == [True, False, True]
    flags = pyst.zeros(6, dtype=pyst.bool)
    pyst.isclose(a, 2.0, out=flags[::2])
    assert values(flags) == [False, False, True, False, False, False]
    with pytest.raises(ValueError, match="out must have"):
        pyst.isclose(a, a, out=pyst.zeros(3))
    with pytest.raises(TypeError, match="unknown keyword argument .out."):
        pyst.allclose(a, a, out=out)


def test_nonzero_and_take_along_axis():
    rows, cols = pyst.nonzero(pyst.array([[0, 2], [3, 0]]))
    assert values(rows) == [0, 1] and values(cols) == [1, 0]
    x = pyst.array([[10, 30, 20]])
    assert values(pyst.take_along_axis(x, pyst.array([[1, 2, 0]]), axis=1)) == [[30, 20, 10]]


def test_axes_and_broadcasting():
    x = pyst.zeros((2, 3, 4))
    assert pyst.transpose(x, axis=(2, 0, 1)).shape == (4, 2, 3)
    assert pyst.move_axis(x, axis=-1, destination=0).shape == (4, 2, 3)
    y = pyst.zeros((2, 3, 4, 5))
    assert pyst.move_axis(y, axis=(0, 1), destination=(-1, -2)).shape == (4, 5, 3, 2)
    assert pyst.move_axis(y, axis=(3, 0), destination=(0, 1)).shape == (5, 2, 3, 4)
    # Layout arguments are options, so keyword-only (conventions section 1).
    with pytest.raises(TypeError):
        pyst.transpose(x, (2, 0, 1))
    with pytest.raises(TypeError):
        pyst.move_axis(x, -1, 0)
    with pytest.raises(ValueError, match="every axis"):
        pyst.transpose(x, axis=(1, 0))
    with pytest.raises(ValueError, match="more than once"):
        pyst.transpose(x, axis=(1, 1, 0))
    with pytest.raises(ValueError, match="one destination per moved axis"):
        pyst.move_axis(y, axis=(0, 1), destination=0)
    b = pyst.broadcast_to(pyst.arange(0, 3), (2, 3))
    with pytest.raises(ValueError, match="read-only"):
        b[0, 0] = 1
    assert pyst.broadcast_shapes(((2, 1), (3,), (1, 1))) == (2, 3)
    with pytest.raises(ValueError, match="do not broadcast"):
        pyst.broadcast_shapes(((2,), (3,)))


def test_diagonals_and_triangles():
    assert values(pyst.diag(pyst.array([1, 2]))) == [[1, 0], [0, 2]]
    assert values(pyst.diagonal(pyst.arange(0, 9).reshape((3, 3)), k=1)) == [1, 5]
    assert values(pyst.triu(pyst.full((2, 2), 1))) == [[1, 1], [0, 1]]
    r, c = pyst.triu_indices(3)
    assert values(r) == [0, 0, 0, 1, 1, 2] and values(c) == [0, 1, 2, 1, 2, 2]
    r, c = pyst.triu_indices(3, k=-1, m=2)
    assert values(r) == [0, 0, 1, 1, 2] and values(c) == [0, 1, 0, 1, 1]
    r, c = pyst.triu_indices(2, k=5)
    assert values(r) == [] and values(c) == []


def test_grids_and_index_conversion():
    gx, gy = pyst.meshgrid((pyst.arange(0, 2), pyst.arange(0, 3)))
    assert gx.shape == (2, 3) and values(gy)[0] == [0, 1, 2]
    i, j = pyst.unravel_index(pyst.array([0, 5]), (2, 3))
    assert values(i) == [0, 1] and values(j) == [0, 2]
    assert values(pyst.ravel_index((i, j), (2, 3))) == [0, 5]


def test_result_dtype():
    assert pyst.result_dtype((pyst.int32, pyst.float32)) is pyst.float64
    assert pyst.result_dtype((pyst.zeros(1, dtype=pyst.float32), 1.0)) is pyst.float32
    assert pyst.result_dtype((pyst.zeros(1, dtype=pyst.int32), 1.5)) is pyst.float64
    assert pyst.result_dtype(("uint8", "int32")) is pyst.int32


@pytest.mark.parametrize("inner", [1, 2, 3, 7, 1000, 2**20 + 1, 2**25 - 1, 2**49 + 3])
def test_unravel_index_at_the_extremes_of_the_quotient(inner):
    # Flat indices just below and at multiples of the inner extent, up to the largest total that
    # takes the floating-point quotient (2^50), and a total beyond it.
    for total_bits in (50, 51):
        outer = max(1, 2**total_bits // inner)
        top = outer * inner
        g = np.random.default_rng(inner)
        q = np.concatenate([g.integers(0, outer, 200), [0, 1, outer - 1, outer // 2]])
        flat = np.concatenate(
            [q * inner, q * inner + inner - 1, g.integers(0, top, 200), [top - 1]]
        )
        flat = flat[(flat >= 0) & (flat < top)]
        i, j = pyst.unravel_index(pyst.asarray(flat), (outer, inner))
        assert i.to_numpy().tolist() == (flat // inner).tolist()
        assert j.to_numpy().tolist() == (flat % inner).tolist()
