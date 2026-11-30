# SPDX-License-Identifier: MIT
"""Gather and scatter kernels: every path, against a reference built element by element."""

import numpy as np
import pytest

import pystat as pyst

THREADS = (1, 3, 10)
DTYPES = ("bool", "uint8", "int32", "float32", "float64", "complex64", "complex128")


@pytest.fixture
def threads():
    before = pyst.get_num_threads()
    yield
    pyst.set_num_threads(before)


def at_threads(f):
    """f() at 1, 3 and 10 threads."""
    out = []
    for t in THREADS:
        pyst.set_num_threads(t)
        out.append(f())
    return out


def sample(rng, shape, dtype):
    if dtype == "bool":
        return rng.random(shape) < 0.5
    if dtype.startswith("complex"):
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)
    return (rng.standard_normal(shape) * 50).astype(dtype)


def keys(rng, shape):
    """Keys with integer arrays and masks in each position the planner distinguishes."""
    n0, n1, n2 = shape
    yield (rng.integers(-n0, n0, 7),)
    yield (slice(None), rng.integers(0, n1, (2, 3)))
    yield (slice(1, None, 2), slice(None), rng.integers(-n2, n2, 5))
    yield (rng.integers(0, n0, 4), slice(None), rng.integers(0, n2, 4))
    yield (rng.integers(0, n0, (4, 1)), rng.integers(0, n1, 3))
    yield (rng.random(n0) < 0.5,)
    yield (rng.random((n0, n1)) < 0.5,)
    yield (slice(None), rng.random(n1) < 0.5)
    yield (rng.random(n0) < 0.5, slice(None, None, -1), rng.integers(0, n2, 1))
    yield (None, rng.integers(0, n0, 3), 1)
    yield (Ellipsis, rng.random(n2) < 0.3)


def as_key(key):
    return tuple(
        pyst.asarray(np.ascontiguousarray(k)) if isinstance(k, np.ndarray) else k for k in key
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(6, 5, 4), (300, 40, 20)])
def test_gather_matches_reference_at_every_thread_count(dtype, shape, threads):
    rng = np.random.default_rng(1)
    x = sample(rng, shape, dtype)
    for view in (x, x[::-1, :, ::2]):
        px = pyst.asarray(np.ascontiguousarray(x)).copy()
        if view is not x:
            px = px[::-1, :, ::2]
        for key in keys(rng, view.shape):
            want = view[key]
            got = at_threads(lambda px=px, key=key: px[as_key(key)].to_numpy().copy())
            for g in got:
                assert g.shape == want.shape
                assert g.tobytes() == want.tobytes(), key


@pytest.mark.parametrize("dtype", DTYPES)
def test_scatter_matches_reference_at_every_thread_count(dtype, threads):
    rng = np.random.default_rng(2)
    shape = (300, 40, 20)
    x = sample(rng, shape, dtype)
    for key in keys(rng, shape):
        sel = x[key]
        for value in ("scalar", "array", "one"):
            want = x.copy()
            if value == "scalar":
                v = sample(rng, (1,), dtype)[0].item()
                pv = v
            elif value == "one":
                v = sample(rng, (1,), dtype)
                pv = pyst.asarray(v).copy()
            else:
                v = sample(rng, sel.shape, dtype)
                pv = pyst.asarray(np.ascontiguousarray(v)).copy()
            # Repeated elements take the value that comes last in the order of the result.
            pos = np.arange(x.size).reshape(shape)[key]
            flat = want.reshape(-1)
            vals = np.broadcast_to(np.asarray(v, dtype=x.dtype), sel.shape)
            for p, w in zip(pos.reshape(-1), vals.reshape(-1), strict=True):
                flat[p] = w

            def run(key=key, pv=pv):
                px = pyst.asarray(x.copy()).copy()
                px[as_key(key)] = pv
                return px.to_numpy().copy()

            for g in at_threads(run):
                assert g.tobytes() == want.tobytes(), (key, value)


@pytest.mark.parametrize("n", [100, 200_000])
def test_repeated_indices_last_write_wins_at_every_thread_count(n, threads):
    rng = np.random.default_rng(3)
    idx = rng.integers(0, n // 10, n)
    v = rng.standard_normal(n)
    want = np.zeros(n)
    for i, w in zip(idx, v, strict=True):
        want[i] = w
    rows = np.zeros((n // 10, 3))
    want_rows = rows.copy()
    for i, w in zip(idx, v, strict=True):
        want_rows[i] = w

    def flat():
        x = pyst.zeros((n,))
        x[pyst.asarray(idx).copy()] = pyst.asarray(v).copy()
        return x.to_numpy().copy()

    def two_d():
        x = pyst.zeros((n // 10, 3))
        x[pyst.asarray(idx).copy(), pyst.asarray(np.zeros(1, dtype=np.int64)).copy()] = (
            pyst.asarray(v).copy()
        )
        return x.to_numpy().copy()

    for g in at_threads(flat):
        assert np.array_equal(g, want)
    want_col = np.zeros((n // 10, 3))
    want_col[:, 0] = want_rows[:, 0]
    for g in at_threads(two_d):
        assert np.array_equal(g, want_col)


def test_unique_permutation_scatter_runs_in_parallel_and_matches(threads):
    rng = np.random.default_rng(4)
    p = rng.permutation(300_000)
    v = rng.standard_normal(300_000)
    want = np.empty(300_000)
    want[p] = v

    def run():
        x = pyst.zeros((300_000,))
        x[pyst.asarray(p).copy()] = pyst.asarray(v).copy()
        return x.to_numpy().copy()

    for g in at_threads(run):
        assert np.array_equal(g, want)


@pytest.mark.parametrize("n", [50, 100_000])
def test_out_of_bounds_reports_the_first_index_and_writes_nothing(n, threads):
    idx = np.arange(n)
    idx[n // 2] = n + 5
    idx[-1] = -n - 7
    for t in THREADS:
        pyst.set_num_threads(t)
        x = pyst.arange(0, n)
        with pytest.raises(IndexError, match=f"index {n + 5} is out of bounds for extent {n}"):
            x[pyst.asarray(idx).copy()]
        with pytest.raises(IndexError, match=f"index {n + 5} is out of bounds"):
            x[pyst.asarray(idx).copy()] = 0
        assert np.array_equal(x.to_numpy(), np.arange(n))


def test_large_inner_runs_are_split():
    x = np.arange(2 * 200_000, dtype=np.float64).reshape(2, 200_000)
    px = pyst.asarray(x).copy()
    k = pyst.array([1, 0, 1])
    assert np.array_equal(px[k].to_numpy(), x[[1, 0, 1]])
    px[pyst.array([1])] = pyst.asarray(np.ones((1, 200_000))).copy()
    assert np.array_equal(px.to_numpy()[1], np.ones(200_000))


def test_empty_selections():
    x = pyst.zeros((4, 3))
    assert x[pyst.asarray(np.zeros(4, dtype=bool)).copy()].shape == (0, 3)
    assert x[pyst.asarray(np.zeros(0, dtype=np.int64)).copy()].shape == (0, 3)
    x[pyst.asarray(np.zeros(4, dtype=bool)).copy()] = 1.0
    assert pyst.all(x == 0)


def strings(rng, n, long_share=0.5):
    out = []
    for k in range(n):
        if rng.random() < long_share:
            out.append(f"long string number {k} " + "x" * int(rng.integers(0, 30)))
        else:
            out.append(f"s{k % 1000}")
    return out


def test_string_gather_and_scatter():
    rng = np.random.default_rng(5)
    words = strings(rng, 50)
    x = pyst.array(words)
    idx = [3, -1, 7, 7]
    got = x[pyst.array(idx)]
    assert [got[i] for i in range(4)] == [words[i] for i in idx]
    m = np.array([len(w) > 12 for w in words])
    got = x[pyst.asarray(m).copy()]
    assert [got[i] for i in range(got.size)] == [w for w in words if len(w) > 12]
    x[pyst.asarray(m).copy()] = "a replacement that is long"
    x[pyst.array([0])] = pyst.array(["another heap's long string"])
    assert x[0] == "another heap's long string"
    assert all(x[i] == "a replacement that is long" for i in range(1, 50) if m[i])


def layouts(make):
    out = []
    for t in THREADS:
        pyst.set_num_threads(t)
        out.append(pyst._core.strings._layout(make()))
    return out


def test_string_heap_layout_is_identical_at_every_thread_count(threads):
    # Every run starts from arrays with fresh heaps, so the layouts compare like for like.
    rng = np.random.default_rng(6)
    words = strings(rng, 200_000)
    others = strings(rng, 200_000)
    mask = rng.random(200_000) < 0.5
    rows = rng.random(50_000) < 0.5

    def concat():
        return pyst.concat([pyst.array(words), pyst.array(others[:1000])])

    def assign():
        x = pyst.array(words)
        m = pyst.asarray(mask).copy()
        x[m] = pyst.array(others)[m]
        return x

    def broadcast():
        x = pyst.array(words).reshape((50_000, 4))
        x[pyst.asarray(rows).copy()] = pyst.array(["first long value!", "s", "x" * 13, "y" * 30])
        return x

    for name, make in {"concat": concat, "assign": assign, "broadcast": broadcast}.items():
        first, *rest = layouts(make)
        assert len(first[1]) > 1, name
        for other in rest:
            assert other == first, name


def test_long_string_reads_agree_with_threads(threads):
    rng = np.random.default_rng(7)
    words = strings(rng, 100_000, 1.0)
    a = pyst.array(words)
    b = pyst.array(words)
    for t in THREADS:
        pyst.set_num_threads(t)
        assert pyst.all(a == b)
        assert pyst.all(pyst.concat([a]) == b)


@pytest.mark.parametrize("density", [0.0, 0.01, 0.5, 0.99, 1.0])
@pytest.mark.parametrize(
    "shape", [(1,), (7,), (65536 * 2 + 13,), (300, 501), (3, 70000), (4, 5, 6)]
)
def test_nonzero_against_numpy(density, shape):
    a = np.random.default_rng(len(shape)).random(shape) < density
    for given in (a, a.astype(np.float64) * 2.5):
        got = pyst.nonzero(pyst.asarray(given))
        want = np.nonzero(given)
        assert len(got) == len(want)
        for g, w in zip(got, want, strict=True):
            assert np.array_equal(g.to_numpy(), w)
    if a.ndim > 1:
        flipped = pyst.asarray(np.ascontiguousarray(a.T)).T
        for g, w in zip(pyst.nonzero(flipped), np.nonzero(a), strict=True):
            assert np.array_equal(g.to_numpy(), w)


@pytest.mark.parametrize("density", [0.0, 0.003, 0.05, 0.3, 0.9, 1.0])
@pytest.mark.parametrize("n", [1, 15, 16, 63, 64, 65, 1000, 2**18 - 1, 2**18 + 7])
@pytest.mark.parametrize("step", [1, 3])
def test_mask_select_and_assign_against_numpy(density, n, step, threads):
    # Short and long masks (the direct path and the Selection blocks), with runs of False
    # elements, sparse and dense groups, and a strided source.
    g = np.random.default_rng(n)
    base = g.uniform(0.0, 1.0, n * step)
    m = g.random(n) < density
    for t in THREADS:
        pyst.set_num_threads(t)
        a = pyst.asarray(base)[::step]
        np.testing.assert_array_equal(a[pyst.asarray(m)].to_numpy(), base[::step][m])
        b = pyst.asarray(base.copy())[::step]
        b[pyst.asarray(m)] = -1.0
        expected = base[::step].copy()
        expected[m] = -1.0
        np.testing.assert_array_equal(b.to_numpy(), expected)


@pytest.mark.parametrize("shape", [(7, 5), (4, 3, 6), (3, 2, 2, 5)])
def test_points_gather_against_numpy(shape, threads):
    g = np.random.default_rng(len(shape))
    base = g.uniform(0.0, 1.0, shape)
    keys = [g.integers(-e, e, (40, 3)) for e in shape]
    for t in THREADS:
        pyst.set_num_threads(t)
        got = pyst.asarray(base)[tuple(pyst.asarray(k) for k in keys)]
        np.testing.assert_array_equal(got.to_numpy(), base[tuple(keys)])
    keys[-1][5, 1] = shape[-1]
    with pytest.raises(IndexError, match=f"index {shape[-1]} is out of bounds"):
        pyst.asarray(base)[tuple(pyst.asarray(k) for k in keys)]
