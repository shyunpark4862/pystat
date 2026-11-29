# SPDX-License-Identifier: MIT
"""The shortcuts of small calls give what the general paths give: one-run element-wise loops,
indexing methods called by name, maximum and minimum keywords, contiguous copies and concat,
argmin and argmax over contiguous lines, and scans along the last axis."""

import warnings

import numpy as np
import pytest

import pystat as pyst


def same(x, y):
    a, b = x.to_numpy(), y.to_numpy()
    assert x.dtype == y.dtype and a.shape == b.shape
    assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize("n", [1, 7, 64, 65536, 65537])
def test_one_run_matches_strided(n):
    # A contiguous call (one run) against the same values through a strided view (general path).
    rng = np.random.default_rng(1)
    a = rng.standard_normal(2 * n)
    b = rng.standard_normal(2 * n)
    x, y = pyst.asarray(a[::2].copy()), pyst.asarray(b[::2].copy())
    xs, ys = pyst.asarray(a)[::2], pyst.asarray(b)[::2]
    same(x + y, xs + ys)
    same(x * 1.5, xs * 1.5)
    same(pyst.exp(x), pyst.exp(xs))
    same(pyst.maximum(x, y), pyst.maximum(xs, ys))


def test_maximum_minimum_lanes():
    values = [np.nan, 1.0, -0.0, 0.0, np.inf, -np.inf, 2.0, np.nan]
    a = np.array([u for u in values for _ in values] * 3)
    b = np.array([v for _ in values for v in values] * 3)
    x, y = pyst.asarray(a), pyst.asarray(b)
    for f, keep in ((pyst.maximum, np.greater_equal), (pyst.minimum, np.less_equal)):
        r = f(x, y).to_numpy()
        # x where x is nan or not beaten, y otherwise: the scalar rule, sign of zero included.
        with np.errstate(invalid="ignore"):
            expect = np.where(np.isnan(a) | keep(a, b), a, b)
        assert r.tobytes() == expect.tobytes()


def test_maximum_keywords():
    x = pyst.asarray(np.array([1.0, np.nan, 3.0]))
    assert pyst.maximum(x, 2.0, nan="omit").to_numpy().tolist() == [2.0, 2.0, 3.0]
    assert pyst.maximum(a=x, b=2.0, nan="omit").to_numpy().tolist() == [2.0, 2.0, 3.0]
    out = pyst.asarray(np.zeros(3))
    assert pyst.minimum(x, 2.0, nan="omit", out=out) is out
    assert out.to_numpy().tolist() == [1.0, 2.0, 2.0]
    with pytest.raises(TypeError, match="expected a str for 'nan'"):
        pyst.maximum(x, x, nan=1)
    with pytest.raises(ValueError, match="nan must be"):
        pyst.maximum(x, x, nan="skip")
    with pytest.raises(TypeError, match="did you mean 'nan'"):
        pyst.maximum(x, x, nam="omit")
    with pytest.raises(TypeError, match="positional"):
        pyst.maximum(x, x, "omit")
    assert pyst.maximum(1.0, 2.0) == 2.0


def test_indexing_methods_by_name():
    x = pyst.asarray(np.arange(6.0))
    assert x.__getitem__(2) == 2.0
    same(x.__getitem__(slice(1, None, 2)), x[1::2])
    assert x.__setitem__(3, 0.5) is None
    assert x[3] == 0.5
    x.__setitem__(slice(0, 2), 9.0)
    assert x.to_numpy().tolist()[:2] == [9.0, 9.0]
    with pytest.raises(TypeError):
        x.__setitem__(1)
    with pytest.raises(IndexError):
        x.__setitem__(10, 1.0)
    with pytest.raises(TypeError):
        x.__delitem__(1)


def test_slices_of_matrices():
    a = np.arange(24.0).reshape(4, 6)
    x = pyst.asarray(a)
    for key in (slice(1, 3), slice(None, None, -1), slice(3, 0, -2), slice(10, 20)):
        assert x[key].to_numpy().tolist() == a[key].tolist()
        assert x[key].shape == a[key].shape


def test_copies_and_concat():
    rng = np.random.default_rng(2)
    a, b = rng.standard_normal((3, 4)), rng.standard_normal((3, 2))
    x, y = pyst.asarray(a), pyst.asarray(b)
    assert pyst.concat([x, y], axis=1).to_numpy().tolist() == np.concatenate([a, b], 1).tolist()
    assert pyst.concat([x.T, y.T]).to_numpy().tolist() == np.concatenate([a.T, b.T]).tolist()
    parts = [pyst.asarray(rng.standard_normal(3)) for _ in range(11)]
    joined = np.concatenate([p.to_numpy() for p in parts])
    assert pyst.concat(parts).to_numpy().tolist() == joined.tolist()
    assert pyst.concat([x, y.astype(pyst.float32)], axis=1).dtype == pyst.float64
    z = x.copy()
    z[1:, :2] = x[:-1, 2:]
    expect = a.copy()
    expect[1:, :2] = a[:-1, 2:]
    assert z.to_numpy().tolist() == expect.tolist()


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("n", [64, 100, 1000, 70000])
def test_argmax_lines(dtype, n):
    rng = np.random.default_rng(3)
    a = rng.integers(0, 5, n).astype(dtype)
    x = pyst.asarray(a)
    assert pyst.argmax(x) == int(np.argmax(a))
    assert pyst.argmin(x) == int(np.argmin(a))
    m = pyst.asarray(np.tile(a[:64], (5, 1)))
    assert pyst.argmax(m, axis=1).to_numpy().tolist() == [int(np.argmax(a[:64]))] * 5
    # The first of zeros of both signs, and the first nan.
    z = np.zeros(n, dtype)
    z[n // 2] = -0.0
    z[: n // 3] = -1.0
    assert pyst.argmax(pyst.asarray(z)) == n // 3
    z[n - 5] = np.nan
    z[n - 2] = np.nan
    assert pyst.argmax(pyst.asarray(z)) == n - 5
    assert pyst.argmin(pyst.asarray(z)) == n - 5


@pytest.mark.parametrize("op", ["cumsum", "cumprod"])
def test_scans_last_axis(op):
    rng = np.random.default_rng(4)
    a = rng.standard_normal((3, 50)) * 0.5 + 1.0
    a[1, 7] = np.nan
    f, g = getattr(pyst, op), getattr(np, op)
    x = pyst.asarray(a)
    assert np.array_equal(f(x, axis=1).to_numpy(), g(a, axis=1), equal_nan=True)
    assert np.array_equal(f(x, axis=0).to_numpy(), g(a, axis=0), equal_nan=True)
    assert np.array_equal(f(x).to_numpy(), g(a, axis=-1), equal_nan=True)
    out = pyst.asarray(np.zeros((3, 50)))
    assert f(x, axis=1, out=out) is out
    assert np.array_equal(out.to_numpy(), g(a, axis=1), equal_nan=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        omitted = f(x, axis=-1, nan="omit").to_numpy()
    filled = np.where(np.isnan(a), 0.0 if op == "cumsum" else 1.0, a)
    assert np.allclose(omitted, g(filled, axis=1))
    i = pyst.asarray(np.arange(1, 40))
    assert f(i).to_numpy().tolist() == g(np.arange(1, 40)).tolist()


@pytest.mark.parametrize("shape", [(8, 8, 8), (9, 5, 11), (3, 7, 16), (2, 4, 1), (5, 3, 13)])
def test_complex_matmul_rows(shape):
    # Rows computed in pairs give the bits of rows computed alone (a one-row product).
    m, k, n = shape
    rng = np.random.default_rng(10)
    a = rng.standard_normal((m, k)) + 1j * rng.standard_normal((m, k))
    b = rng.standard_normal((k, n)) + 1j * rng.standard_normal((k, n))
    x, y = pyst.asarray(a), pyst.asarray(b)
    whole = (x @ y).to_numpy()
    for i in range(m):
        assert (x[i : i + 1] @ y).to_numpy().tobytes() == whole[i : i + 1].tobytes()
    batched = (pyst.asarray(np.stack([a, a])) @ y).to_numpy()
    assert batched[1].tobytes() == whole.tobytes()
    assert np.allclose(whole, a @ b, rtol=1e-13, atol=1e-13)
