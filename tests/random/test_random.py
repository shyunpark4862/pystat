# SPDX-License-Identifier: MIT
"""pystat.random: the generator, sampling primitives and quasi-random points."""

import copy
import math
import pickle
from fractions import Fraction

import numpy as np
import pytest

import pystat as pyst

R = pyst.random
CORE = pyst._core.random


def g(seed=7):
    return R.Generator(seed)


def values(x):
    return np.asarray(x).tolist()


# --- generator ----------------------------------------------------------------------------------


def test_philox_known_answer():
    block = CORE._philox([0, 0, 0, 0], [0, 0])
    assert block == [
        0x16554D9ECA36314C,
        0xDB20FE9D672D0FDC,
        0xD7E772CEE186176B,
        0x7E68B68AEC7BA23B,
    ]


def test_philox_matches_an_independent_implementation():
    rng = np.random.default_rng(1)
    for _ in range(20):
        counter = [int(v) for v in rng.integers(1, 2**63, 4)]
        key = [int(v) for v in rng.integers(0, 2**63, 2)]
        # numpy's Philox increments its counter before the first block.
        bg = np.random.Philox(
            counter=np.array([counter[0] - 1, *counter[1:]], dtype=np.uint64),
            key=np.array(key, dtype=np.uint64),
        )
        assert CORE._philox(counter, key) == [int(v) for v in bg.random_raw(4)]


def test_seeds_give_reproducible_and_distinct_streams():
    assert R.uniform(rng=g(1)) == R.uniform(rng=g(1))
    firsts = {R.uniform(rng=R.Generator(s)) for s in [0, 1, 2, [0], [1], [0, 0], 2**64, 2**200]}
    assert len(firsts) == 8
    assert R.uniform(rng=R.Generator()) != R.uniform(rng=R.Generator())


@pytest.mark.parametrize("seed", [-1, True, 1.5, "1", [1, -2]])
def test_bad_seeds(seed):
    with pytest.raises((TypeError, ValueError)):
        R.Generator(seed)


def test_rng_must_be_a_generator():
    with pytest.raises(TypeError, match="Generator"):
        R.uniform(rng=1)


def test_each_call_reserves_one_position():
    rng = g()
    R.uniform(shape=10**5, rng=rng)
    R.integers(0, 3, rng=rng)
    assert repr(rng) == "<pyst.random.Generator position=2>"


def test_state_protocol():
    rng = g()
    R.uniform(rng=rng)
    for twin in [copy.copy(rng), copy.deepcopy(rng), pickle.loads(pickle.dumps(rng))]:
        assert values(R.uniform(shape=5, rng=twin)) == values(
            R.uniform(shape=5, rng=copy.copy(rng))
        )


def test_default_generator_is_fixed_by_seed():
    R.seed(123)
    a = values(R.uniform(shape=4))
    R.seed(123)
    assert values(R.uniform(shape=4)) == a
    R.seed(None)
    assert values(R.uniform(shape=4)) != a


def test_spawn_gives_independent_reproducible_children():
    a = [values(R.uniform(shape=3, rng=c)) for c in R.spawn(4, rng=g())]
    b = [values(R.uniform(shape=3, rng=c)) for c in R.spawn(4, rng=g())]
    assert a == b
    assert len({tuple(v) for v in a}) == 4


def test_results_do_not_depend_on_the_thread_count():
    def draw():
        return [
            values(R.uniform(shape=300_000, rng=g())),
            values(R.integers(0, 7, shape=300_000, rng=g())),
            values(R.permutation(pyst.arange(0, 300_000), rng=g())),
            values(CORE._standard_normal(300_000, rng=g())),
        ]

    old = pyst.get_num_threads()
    try:
        pyst.set_num_threads(1)
        one = draw()
        pyst.set_num_threads(3)
        assert draw() == one
        pyst.set_num_threads(old)
        assert draw() == one
    finally:
        pyst.set_num_threads(old)


# --- uniform and integers -----------------------------------------------------------------------


def test_uniform_values_lie_on_the_grid():
    x = np.asarray(R.uniform(shape=100_000, rng=g()))
    assert x.dtype == np.float64 and x.min() >= 0 and x.max() < 1
    assert np.all(x * 2.0**53 == np.floor(x * 2.0**53))
    y = np.asarray(R.uniform(shape=(10, 20), dtype=pyst.float32, rng=g()))
    assert y.shape == (10, 20) and y.dtype == np.float32
    assert np.all(y * np.float32(2.0**24) == np.floor(y * np.float32(2.0**24)))
    assert isinstance(R.uniform(rng=g()), float) and isinstance(R.uniform(shape=(), rng=g()), float)
    with pytest.raises(ValueError):
        R.uniform(shape=3, dtype=pyst.int64)


def test_integers_are_in_range_and_uniform():
    x = np.asarray(R.integers(-3, 4, shape=70_000, rng=g()))
    assert x.min() == -3 and x.max() == 3
    counts = np.bincount(x + 3)
    chi2 = ((counts - 10_000) ** 2 / 10_000).sum()
    assert chi2 < 40  # 6 degrees of freedom
    assert isinstance(R.integers(0, 5, rng=g()), int)


def test_integers_full_range_and_dtypes():
    x = np.asarray(R.integers(-(2**63), 2**63 - 1, shape=1000, rng=g()))
    assert x.min() < -(2**61) and x.max() > 2**61
    assert np.asarray(R.integers(0, 256, shape=10, dtype=pyst.uint8, rng=g())).dtype == np.uint8
    assert np.asarray(R.integers(-5, 5, shape=10, dtype="int32", rng=g())).dtype == np.int32
    with pytest.raises(ValueError, match="does not fit"):
        R.integers(0, 257, shape=10, dtype=pyst.uint8)
    with pytest.raises(ValueError, match="less than"):
        R.integers(3, 3)


def test_32_bit_outputs_take_half_a_word():
    # Element i takes the low (even i) or high (odd i) half of word 0 of 64-bit element i // 2;
    # a scalar draw is element 0 of the array.
    gen = g(11)
    _, _, key0, key1, position = gen.__getstate__()
    n = 37
    halves = []
    for i in range(n):
        e = i >> 1
        word = CORE._philox([0, e >> 2, position, 0], [key0, key1])[e & 3]
        halves.append((word >> (32 * (i & 1))) & 0xFFFFFFFF)
    x = values(R.uniform(shape=n, dtype=pyst.float32, rng=copy.copy(gen)))
    assert x == [float(np.float32((h >> 8) * 2.0**-24)) for h in halves]
    assert R.uniform(dtype=pyst.float32, rng=copy.copy(gen)) == x[0]
    y = values(R.integers(-(2**31), 2**31, shape=n, dtype=pyst.int32, rng=copy.copy(gen)))
    assert y == [h - 2**31 for h in halves]
    z = values(R.integers(0, 1000, shape=n, dtype=pyst.int32, rng=copy.copy(gen)))
    threshold = 2**32 % 1000
    kept = [i for i, h in enumerate(halves) if (h * 1000) & 0xFFFFFFFF >= threshold]
    assert len(kept) == n and [z[i] for i in kept] == [(halves[i] * 1000) >> 32 for i in kept]
    assert R.integers(0, 1000, dtype=pyst.int32, rng=copy.copy(gen)) == z[0]


def test_integers_with_array_bounds():
    low = pyst.array([0, 100, 1000])
    x = np.asarray(R.integers(low, low + 2, shape=(4, 3), rng=g()))
    assert x.shape == (4, 3)
    assert np.all((x >= [0, 100, 1000]) & (x < [2, 102, 1002]))
    assert R.integers(low, 2000, rng=g()).shape == (3,)
    with pytest.raises(ValueError, match="broadcast"):
        R.integers(low, 2000, shape=(3, 2))
    with pytest.raises(TypeError):
        R.integers(pyst.array([0.0]), 1)


# --- permutation and choice ---------------------------------------------------------------------


def test_permutation_of_an_int():
    p = np.asarray(R.permutation(pyst.arange(0, 1000), rng=g()))
    assert sorted(p.tolist()) == list(range(1000)) and p.tolist() != list(range(1000))
    assert R.permutation(pyst.arange(0, 0), rng=g()).shape == (0,)


def test_permutation_of_an_array_moves_whole_slices():
    a = pyst.arange(0, 12).reshape((3, 4))
    p = np.asarray(R.permutation(a, axis=0, rng=g()))
    assert sorted(p[:, 0].tolist()) == [0, 4, 8] and np.all(p - p[:, :1] == [0, 1, 2, 3])
    q = np.asarray(R.permutation(a, axis=1, rng=g()))
    assert np.all(q - q[:1] == [[0], [4], [8]])
    # The default is the last axis.
    assert values(R.permutation(a, rng=g(), axis=-1)) == values(R.permutation(a, rng=g()))
    assert values(a) == np.arange(12).reshape(3, 4).tolist()


def test_independent_permutation_shuffles_each_slice():
    a = pyst.arange(0, 2000).reshape((20, 100))
    p = np.asarray(R.permutation(a, axis=1, independent=True, rng=g()))
    assert all(
        sorted(row) == list(range(100 * i, 100 * i + 100)) for i, row in enumerate(p.tolist())
    )
    assert len({tuple(np.argsort(row)) for row in p}) == 20


@pytest.mark.parametrize("n", [1, 2, 100, 20_000, 40_000, 140_000])
def test_independent_lanes_follow_the_permutation_order(n):
    # Lane 0 takes the stream positions of a permutation of one lane, so the two agree for every
    # length: short lanes, lanes split before ordering, and lanes ordered in parallel.
    a = pyst.asarray(np.arange(3 * n, dtype=np.float64).reshape(3, n))
    lanes = np.asarray(R.permutation(a, independent=True, rng=R.Generator(11)))
    first = np.asarray(R.permutation(a[0], rng=R.Generator(11)))
    assert np.array_equal(lanes[0], first)
    assert all(sorted(row) == list(range(k * n, k * n + n)) for k, row in enumerate(lanes.tolist()))


def test_permutation_keeps_strings():
    s = pyst.array(["a long string of text", "b", "c"])
    assert sorted(values(R.permutation(s, rng=g()))) == ["a long string of text", "b", "c"]


def test_choice_with_and_without_replacement():
    x = np.asarray(R.choice(pyst.arange(0, 5), shape=1000, rng=g()))
    assert set(x.tolist()) == set(range(5))
    y = np.asarray(R.choice(pyst.arange(0, 100), shape=100, replace=False, rng=g()))
    assert sorted(y.tolist()) == list(range(100))
    with pytest.raises(ValueError, match="without replacement"):
        R.choice(pyst.arange(0, 3), shape=4, replace=False)
    with pytest.raises(ValueError, match="empty"):
        R.choice(pyst.arange(0, 0), shape=1)


def test_choice_with_probabilities():
    p = pyst.array([0.5, 0.0, 0.3, 0.2])
    x = np.asarray(R.choice(pyst.arange(0, 4), shape=100_000, p=p, rng=g()))
    freq = np.bincount(x, minlength=4) / x.size
    assert freq[1] == 0 and np.allclose(freq, [0.5, 0, 0.3, 0.2], atol=0.01)
    y = np.asarray(R.choice(pyst.arange(0, 4), shape=3, replace=False, p=p, rng=g()))
    assert sorted(y.tolist()) == [0, 2, 3]
    with pytest.raises(ValueError, match="positive probability"):
        R.choice(pyst.arange(0, 4), shape=4, replace=False, p=p)
    with pytest.raises(ValueError, match="sum to 1"):
        R.choice(pyst.arange(0, 2), p=pyst.array([0.5, 0.6]))
    with pytest.raises(ValueError):
        R.choice(pyst.arange(0, 2), p=pyst.array([1.5, -0.5]))
    with pytest.raises(ValueError, match="one entry per"):
        R.choice(pyst.arange(0, 3), p=pyst.array([0.5, 0.5]))
    # Integer probabilities widen to float64; complex ones are rejected.
    for one_hot in (pyst.array([0, 1, 0]), pyst.array([0, 1, 0], dtype=pyst.uint8)):
        assert (
            R.choice(pyst.arange(0, 3), shape=5, p=one_hot, rng=g()).to_numpy().tolist() == [1] * 5
        )
    with pytest.raises(TypeError, match="choice: 'p' must hold real numbers"):
        R.choice(pyst.arange(0, 2), p=pyst.array([0.5 + 0j, 0.5]))


def test_weighted_choice_without_replacement_has_the_right_first_draw():
    p = pyst.array([0.6, 0.3, 0.1])
    firsts = [
        R.choice(pyst.arange(0, 3), shape=1, replace=False, p=p, rng=c)[0]
        for c in R.spawn(20_000, rng=g())
    ]
    freq = np.bincount(firsts, minlength=3) / len(firsts)
    assert np.allclose(freq, [0.6, 0.3, 0.1], atol=0.015)


def test_weighted_choice_without_replacement_is_a_prefix_of_the_key_order():
    # Short draws order only the items that pass a filter, long ones (more than an eighth of the
    # items) all of them: both give prefixes of the same order of the keys.
    rng = np.random.default_rng(9)
    for n, weights in (
        (5000, rng.uniform(0, 1, 5000)),
        (20_000, rng.pareto(0.5, 20_000)),
        (20_000, np.where(rng.uniform(0, 1, 20_000) < 0.7, 0.0, rng.uniform(0, 1, 20_000))),
        (40_000, np.sort(rng.uniform(0, 1, 40_000))),
    ):
        p = pyst.asarray(weights / weights.sum()).copy()
        positive = int((weights > 0).sum())
        full = R.choice(pyst.arange(0, n), shape=positive // 2, replace=False, p=p, rng=g())
        for k in (1, 7, n // 100, n // 20):
            short = R.choice(pyst.arange(0, n), shape=k, replace=False, p=p, rng=g())
            assert short.to_numpy().tolist() == full.to_numpy()[:k].tolist()


def test_choice_of_rows():
    a = pyst.array([[1, 2], [3, 4], [5, 6]])
    rows = np.asarray(R.choice(a, shape=(4, 2), rng=g()))
    assert rows.shape == (4, 2, 2) and set(map(tuple, rows.reshape(-1, 2))) <= {
        (1, 2),
        (3, 4),
        (5, 6),
    }
    assert R.choice(a, rng=g()).shape == (2,)
    assert R.choice(pyst.array(["x", "y"]), rng=g()) in ("x", "y")


# --- quasi-random points ------------------------------------------------------------------------


def radical_inverse(k, b):
    x, scale = Fraction(0), Fraction(1, b)
    while k:
        x += scale * (k % b)
        k //= b
        scale /= b
    return x


def test_halton_without_scrambling_is_correctly_rounded():
    x = np.asarray(R.halton(300, 6, scramble=False, start=5))
    for i in range(300):
        for d, b in enumerate([2, 3, 5, 7, 11, 13]):
            assert x[i, d] == float(radical_inverse(i + 5, b))


def test_scrambled_halton_continues_with_start():
    rng = g()
    whole = np.asarray(R.halton(20, 4, rng=copy.copy(rng)))
    tail = np.asarray(R.halton(10, 4, start=10, rng=copy.copy(rng)))
    assert np.array_equal(whole[10:], tail)
    assert whole.min() >= 0 and whole.max() < 1
    # Scrambling keeps the stratification of each coordinate: 16 points, one per sixteenth.
    first = np.asarray(R.halton(16, 1, rng=rng))[:, 0]
    assert sorted(np.floor(first * 16).astype(int).tolist()) == list(range(16))


def test_sobol_matches_the_published_points():
    # The first points in three dimensions as printed by the authors of the direction numbers.
    expected = [
        [0, 0, 0],
        [0.5, 0.5, 0.5],
        [0.75, 0.25, 0.25],
        [0.25, 0.75, 0.75],
        [0.375, 0.375, 0.625],
        [0.875, 0.875, 0.125],
        [0.625, 0.125, 0.875],
        [0.125, 0.625, 0.375],
        [0.1875, 0.3125, 0.9375],
        [0.6875, 0.8125, 0.4375],
    ]
    assert values(R.sobol(10, 3, scramble=False)) == expected


def is_net(x, m):
    """Each coordinate has one point per 2**-m interval, and the first two coordinates form a
    (0, m, 2)-net: every box of size 2**-a by 2**-(m - a) holds exactly one point."""
    x = np.asarray(x)
    n = 2**m
    for d in range(x.shape[1]):
        if sorted(np.floor(x[:, d] * n).astype(int).tolist()) != list(range(n)):
            return False
    for a in range(m + 1):
        cells = set(
            zip(
                np.floor(x[:, 0] * 2**a).astype(int).tolist(),
                np.floor(x[:, 1] * 2 ** (m - a)).astype(int).tolist(),
                strict=True,
            )
        )
        if len(cells) != n:
            return False
    return True


@pytest.mark.parametrize("scramble", [False, True])
def test_sobol_points_form_nets(scramble):
    rng = {"rng": g()} if scramble else {}
    assert is_net(R.sobol(1024, 6, scramble=scramble, **rng), 10)


def test_sobol_dimensions_and_continuation():
    x = np.asarray(R.sobol(8, 21201, scramble=False))
    assert x.shape == (8, 21201) and x.min() >= 0 and x.max() < 1
    with pytest.raises(ValueError, match="at most 21201"):
        R.sobol(2, 21202)
    rng = g()
    whole = np.asarray(R.sobol(32, 4, rng=copy.copy(rng)))
    tail = np.asarray(R.sobol(16, 4, start=16, rng=copy.copy(rng)))
    assert np.array_equal(whole[16:], tail)


def test_scrambled_sobol_gives_unbiased_estimates():
    # The integral of prod(1 + (x_k - 1/2)) over [0, 1)^8 is 1.
    estimates = [
        np.prod(1 + (np.asarray(R.sobol(1024, 8, rng=c)) - 0.5), axis=1).mean()
        for c in R.spawn(64, rng=g())
    ]
    spread = np.std(estimates) / math.sqrt(len(estimates))
    assert abs(np.mean(estimates) - 1) < 4 * spread
    assert np.std(estimates) < 0.005


def test_latin_hypercube_has_one_point_per_stratum():
    x = np.asarray(R.latin_hypercube(50, 3, rng=g()))
    assert x.shape == (50, 3)
    for d in range(3):
        assert sorted(np.floor(x[:, d] * 50).astype(int).tolist()) == list(range(50))
    c = np.asarray(R.latin_hypercube(4, 2, centered=True, rng=g()))
    assert sorted(c[:, 0].tolist()) == [0.125, 0.375, 0.625, 0.875]


def exact_discrepancy(points, method):
    n, d = len(points), len(points[0])
    x = [[Fraction(v) for v in row] for row in points]
    half = Fraction(1, 2)

    def prod(values_):
        out = Fraction(1)
        for v in values_:
            out *= v
        return out

    if method == "centered":
        c = Fraction(13, 12) ** d
        s = sum(prod(1 + abs(v - half) / 2 - abs(v - half) ** 2 / 2 for v in r) for r in x)
        t = sum(
            prod(
                1 + abs(a - half) / 2 + abs(b - half) / 2 - abs(a - b) / 2
                for a, b in zip(r, q, strict=True)
            )
            for r in x
            for q in x
        )
        sq = c - 2 * s / n + t / n**2
    elif method == "wrap_around":
        t = sum(
            prod(Fraction(3, 2) - abs(a - b) * (1 - abs(a - b)) for a, b in zip(r, q, strict=True))
            for r in x
            for q in x
        )
        sq = -(Fraction(4, 3) ** d) + t / n**2
    elif method == "mixture":
        c = Fraction(19, 12) ** d
        s = sum(
            prod(Fraction(5, 3) - abs(v - half) / 4 - abs(v - half) ** 2 / 4 for v in r) for r in x
        )
        t = sum(
            prod(
                Fraction(15, 8)
                - abs(a - half) / 4
                - abs(b - half) / 4
                - 3 * abs(a - b) / 4
                + abs(a - b) ** 2 / 2
                for a, b in zip(r, q, strict=True)
            )
            for r in x
            for q in x
        )
        sq = c - 2 * s / n + t / n**2
    else:
        s = sum(prod(1 - v * v for v in r) for r in x)
        t = sum(prod(1 - max(a, b) for a, b in zip(r, q, strict=True)) for r in x for q in x)
        sq = Fraction(1, 3**d) - Fraction(2, 2**d) * s / n + t / n**2
    return math.sqrt(sq)


@pytest.mark.parametrize("method", ["centered", "wrap_around", "mixture", "l2_star"])
def test_discrepancy_matches_exact_arithmetic(method):
    x = R.halton(40, 3, rng=g())
    expected = exact_discrepancy(np.asarray(x).tolist(), method)
    assert R.discrepancy(x, method=method) == pytest.approx(expected, rel=1e-12)


def test_discrepancy_of_a_known_design():
    # A 6-point Latin square design scaled into the unit square; its squared centered
    # discrepancy is a published value.
    pts = (np.array([[1, 3], [2, 6], [3, 2], [4, 5], [5, 1], [6, 4]]) - 0.5) / 6
    value = R.discrepancy(pyst.array(pts.tolist()))
    assert value**2 == pytest.approx(0.008142039609053464, rel=1e-12)


def test_discrepancy_arguments():
    with pytest.raises(ValueError, match="unit cube"):
        R.discrepancy(pyst.array([[1.5, 0.2]]))
    with pytest.raises(ValueError, match="method"):
        R.discrepancy(pyst.array([[0.5]]), method="star")
    with pytest.raises(ValueError, match="two-dimensional"):
        R.discrepancy(pyst.array([0.5]))
    with pytest.raises(TypeError, match="discrepancy: expected a str for 'method'"):
        R.discrepancy(pyst.array([[0.5]]), method=1)
    with pytest.raises(TypeError, match="discrepancy: 'x' must hold real numbers"):
        R.discrepancy(pyst.array([["a"]]))
    # Integer points widen to float64.
    corners = pyst.array([[0, 1], [1, 0]])
    assert R.discrepancy(corners) == R.discrepancy(corners.astype(pyst.float64))


# --- internal samplers --------------------------------------------------------------------------


def ks_statistic(sample, cdf):
    x = np.sort(np.asarray(sample))
    n = x.size
    f = np.array([cdf(v) for v in x])
    i = np.arange(1, n + 1)
    return max((i / n - f).max(), (f - (i - 1) / n).max())


def test_standard_normal_and_exponential_distributions():
    n = 20_000
    bound = 1.95 / math.sqrt(n)  # Kolmogorov-Smirnov at about 0.1% significance
    normal = CORE._standard_normal(n, rng=g())
    assert ks_statistic(normal, lambda v: 0.5 * math.erfc(-v / math.sqrt(2))) < bound
    expo = CORE._standard_exponential(n, rng=g())
    assert ks_statistic(expo, lambda v: -math.expm1(-v)) < bound
    gamma1 = CORE._standard_gamma(1.0, n, rng=g())
    assert ks_statistic(gamma1, lambda v: -math.expm1(-v)) < bound


def test_normal_tails_are_reached():
    x = np.asarray(CORE._standard_normal(2_000_000, rng=g()))
    assert np.abs(x).max() > 4.5
    # Beyond the ziggurat's base strip the tail sampler takes over.
    r = 3.6541528853610088
    expected = math.erfc(r / math.sqrt(2))
    sigma = math.sqrt(expected * (1 - expected) / x.size)
    assert abs((np.abs(x) > r).mean() - expected) < 4 * sigma


@pytest.mark.parametrize("a", [0.3, 0.9, 2.5, 40.0])
def test_gamma_moments(a):
    x = np.asarray(CORE._standard_gamma(a, 400_000, rng=g()))
    assert x.min() >= 0
    assert x.mean() == pytest.approx(a, rel=0.01)
    assert x.var() == pytest.approx(a, rel=0.03)
