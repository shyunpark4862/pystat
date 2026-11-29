# SPDX-License-Identifier: MIT
"""The array core against contracts/array.toml.

Element-wise entries are measured on their committed reference sets (ball arithmetic), in float64,
float32, complex128 and complex64. Reductions and the other entries without reference data are
measured here against exact values: sums, products, variances (also weighted and with
nan="omit"), linspace, arange, histogram edges, quantiles and matrix products in exact rational
arithmetic, log_sum_exp, softmax and log_softmax with mpmath at 160 bits. Each measure is the
expression named by the entry's `measure`; the largest value over the data sets must not exceed
its `tolerance`.
"""

import functools
import math
from fractions import Fraction

import accuracy
import mpmath
import numpy as np
import pytest

import pystat as pyst
import refs

ENTRIES = refs.load_contracts(["array"])
REFERENCED = [e for e in ENTRIES if e.table.get("reference") in refs.REFERENCE_KINDS]
MEASURED = {e.name: e for e in ENTRIES if "reference" not in e.table}

U64 = 2.0**-53
U32 = 2.0**-24
EPS64 = 2.0**-52
EPS32 = 2.0**-23


@pytest.mark.parametrize("entry", REFERENCED, ids=[e.name for e in REFERENCED])
def test_meets_the_contract_on_the_reference_set(entry):
    inputs, reference = refs.load(entry.module, entry.name)
    envelope = refs.load_envelope(entry.module, entry.name)
    values = accuracy.evaluate_entry(entry, inputs)
    dtype = entry.table.get("dtype", "float64")
    worst = 0.0
    for i in range(len(reference)):
        scale = None if envelope is None else envelope[i]
        worst = max(worst, accuracy.ulp_error(values[i], reference[i], scale, dtype))
    assert worst <= entry.table["tolerance_ulp"]


# --- Exact arithmetic ----------------------------------------------------------------------------


def ratio(error: Fraction, bound: Fraction) -> float:
    """error / bound, where an exact result needs no bound."""
    if error == 0:
        return 0.0
    return float(error / bound) if bound else math.inf


def exact(values) -> list[Fraction]:
    return [Fraction(float(v)) for v in values]


def exact_sum(values) -> Fraction:
    """The exact sum of float64 values: their integer significands on a common exponent."""
    parts = [float(v).as_integer_ratio() for v in values]
    denominator = max((d for _, d in parts), default=1)
    return Fraction(sum(n * (denominator // d) for n, d in parts), denominator)


def exact_prod(values) -> Fraction:
    """The exact product of float64 values: integer numerators and power-of-two denominators."""
    parts = [float(v).as_integer_ratio() for v in values]
    return Fraction(math.prod(n for n, _ in parts), math.prod(d for _, d in parts))


@functools.cache
def depth(n: int) -> int:
    """The largest number of roundings between an element and the result of the pairwise tree of
    cpp/array/reduce_engine.hpp over n elements: eight running sums up to 128 elements (with a
    sequential tail below a multiple of eight), halves of a multiple of eight above."""
    if n < 8:
        return max(n - 1, 0)
    if n <= 128:
        return (n // 8 - 1) + 3 + n % 8
    half = n // 2
    half -= half % 8
    return 1 + max(depth(half), depth(n - half))


def sum_depth(n: int) -> int:
    """Roundings on the longest path of a sum: chunks of 8192 elements, each a pairwise tree, and
    the chunk results combined by the same tree."""
    if n <= 8192:
        return depth(n)
    return depth(8192) + depth(-(-n // 8192))


# --- Data sets -----------------------------------------------------------------------------------

SIZES = [1, 2, 3, 7, 8, 9, 15, 16, 17, 100, 127, 128, 129, 1000, 8191, 8192, 8193, 30000]
DEEP_SIZES = [10**6]


def data(kind: str, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "uniform":
        return rng.uniform(0, 1, n)
    if kind == "normal":
        return rng.normal(0, 1, n)
    if kind == "shifted":
        # Variance condition number about 1e4: mean 1e4, spread 1.
        return rng.normal(1e4, 1, n)
    if kind == "wide":
        # Magnitudes from 1e-100 to 1e100 with random signs.
        return rng.choice([-1.0, 1.0], n) * 10.0 ** rng.uniform(-100, 100, n)
    if kind == "cancel":
        # Nearly cancelling: pairs x, -x(1 + d) with tiny d, shuffled.
        half = rng.uniform(1, 2, (n + 1) // 2)
        v = np.concatenate([half, -half * (1 + rng.uniform(-1e-10, 1e-10, half.size))])[:n]
        return rng.permutation(v)
    raise ValueError(kind)


KINDS = ["uniform", "normal", "shifted", "wide", "cancel"]


def cases(sizes=SIZES, kinds=KINDS):
    for n in sizes:
        for k, kind in enumerate(kinds):
            yield n, kind, data(kind, n, 1000 * n + k)


def narrow(x: np.ndarray, dtype) -> np.ndarray:
    """x in dtype; float32 data is clipped to +-1e30 first, inside its range."""
    if dtype in (np.float32, np.complex64):
        x = np.clip(x, -1e30, 1e30)
    return x.astype(dtype)


def as_pyst(x: np.ndarray, dtype) -> object:
    return pyst.asarray(np.ascontiguousarray(x.astype(dtype)))


def check(name: str, worst: float) -> None:
    """The largest measure over the data sets of entry `name` is within its tolerance."""
    assert worst <= float(MEASURED[name].table["tolerance"]), f"{name}: {worst}"


# --- Sums ----------------------------------------------------------------------------------------


def sum_measure(x: np.ndarray, dtype) -> float:
    """|s - s_ref| / (u32 |s_ref| [float32] + D(n) u64 sum|x|), parts of complex data apart."""
    n = x.size
    xs = narrow(x, dtype) if not np.iscomplexobj(x) else x.astype(dtype)
    value = pyst.sum(as_pyst(xs, dtype))
    worst = 0.0
    parts = (
        [(xs.real, complex(value).real), (xs.imag, complex(value).imag)]
        if np.iscomplexobj(xs)
        else [(xs, value)]
    )
    for part, got in parts:
        reference = exact_sum(part)
        absolute = exact_sum(np.abs(part))
        bound = sum_depth(n) * Fraction(U64) * absolute
        if xs.dtype in (np.float32, np.complex64):
            bound += Fraction(U32) * abs(reference)
        error = abs(Fraction(float(got)) - reference)
        worst = max(worst, ratio(error, bound))
    return worst


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.complex128, np.complex64])
def test_sum(dtype):
    worst = 0.0
    for _, _, x in cases():
        if dtype in (np.complex128, np.complex64):
            x = narrow(x, np.float32 if dtype == np.complex64 else np.float64)
            x = x + 1j * np.roll(x, 1)
        worst = max(worst, sum_measure(x, dtype))
    check("sum", worst)


def test_sum_along_axes():
    # The lane kernel (a reduced axis that is not the most contiguous) evaluates the same tree.
    worst = 0.0
    for n, _, x in cases(sizes=[7, 129, 8193], kinds=["normal", "wide"]):
        matrix = np.stack([x, x[::-1], -x], axis=1)
        values = pyst.sum(pyst.asarray(matrix), axis=0).to_numpy()
        for column, got in zip(matrix.T, values, strict=True):
            bound = sum_depth(n) * Fraction(U64) * exact_sum(np.abs(column))
            worst = max(worst, ratio(abs(Fraction(float(got)) - exact_sum(column)), bound))
    check("sum", worst)


def test_mean():
    worst = 0.0
    for n, _, x in cases():
        for dtype in (np.float64, np.float32):
            xs = narrow(x, dtype)
            got = Fraction(float(pyst.mean(as_pyst(xs, dtype))))
            reference = exact_sum(xs) / n
            bound = Fraction(U64) * (abs(reference) + sum_depth(n) * exact_sum(np.abs(xs)) / n)
            if dtype == np.float32:
                bound += Fraction(U32) * abs(reference)
            worst = max(worst, ratio(abs(got - reference), bound))
    check("mean", worst)


def test_prod():
    worst = 0.0
    for n in [s for s in SIZES if s <= 8193]:
        rng = np.random.default_rng(n)
        # Factors near 1 without drift keep every partial product in range.
        x = np.exp(rng.uniform(-0.3, 0.3, n)) * rng.choice([-1.0, 1.0], n)
        for dtype in (np.float64, np.float32):
            xs = x.astype(dtype)
            reference = exact_prod(xs)
            got = Fraction(float(pyst.prod(as_pyst(xs, dtype))))
            bound = max(n - 1, 0) * Fraction(U64) * abs(reference)
            if dtype == np.float32:
                bound += Fraction(U32) * abs(reference)
            error = abs(got - reference)
            worst = max(worst, ratio(error, bound))
    check("prod", worst)


def test_cumsum():
    worst = 0.0
    for _, _, x in cases(sizes=[1, 2, 9, 100, 3000]):
        for dtype in (np.float64, np.float32):
            xs = narrow(x, dtype)
            got = pyst.cumsum(as_pyst(xs, dtype)).to_numpy()
            running, absolute = Fraction(0), Fraction(0)
            for k, (v, g) in enumerate(zip(exact(xs), got, strict=True)):
                running += v
                absolute += abs(v)
                bound = k * Fraction(U64) * absolute
                if dtype == np.float32:
                    bound += Fraction(U32) * abs(running)
                error = abs(Fraction(float(g)) - running)
                worst = max(worst, ratio(error, bound))
    check("cumsum", worst)


def test_cumprod():
    worst = 0.0
    for n in [1, 2, 9, 100, 1000]:
        rng = np.random.default_rng(n)
        x = np.exp(rng.uniform(-0.3, 0.3, n)) * rng.choice([-1.0, 1.0], n)
        for dtype in (np.float64, np.float32):
            xs = x.astype(dtype)
            got = pyst.cumprod(as_pyst(xs, dtype)).to_numpy()
            running = Fraction(1)
            for k, (v, g) in enumerate(zip(exact(xs), got, strict=True)):
                running *= v
                bound = k * Fraction(U64) * abs(running)
                if dtype == np.float32:
                    bound += Fraction(U32) * abs(running)
                error = abs(Fraction(float(g)) - running)
                worst = max(worst, ratio(error, bound))
    check("cumprod", worst)


# --- Moments -------------------------------------------------------------------------------------


def exact_variance(xs, ddof: int) -> tuple[Fraction, Fraction]:
    """The variance and its condition number sqrt(1 + n mean^2 / S), S the sum of squared
    deviations (Chan, Golub and LeVeque, Algorithms for computing the sample variance, 1983)."""
    values = exact(xs)
    n = len(values)
    mean = sum(values, Fraction(0)) / n
    squares = sum((v - mean) ** 2 for v in values)
    condition = math.sqrt(1 + float(n * mean**2 / squares)) if squares else 1.0
    return squares / (n - ddof), Fraction(condition)


def variance_measure(got: float, reference: Fraction, condition: Fraction, n: int, eps: float):
    """Relative error in units of eps (log2(2n) + eps kappa^2 log2(2n)^2)."""
    log = Fraction(math.log2(2 * n))
    scale = Fraction(eps) * (log + Fraction(eps) * condition**2 * log**2)
    return float(abs(Fraction(float(got)) - reference) / (abs(reference) * scale))


@pytest.mark.parametrize("name", ["var", "std"])
def test_var_and_std(name):
    function = getattr(pyst, name)
    worst = 0.0
    for n, _, x in cases(sizes=[2, 3, 9, 100, 129, 1000, 8193], kinds=["normal", "shifted"]):
        for dtype, eps in ((np.float64, EPS64), (np.float32, EPS32)):
            xs = x.astype(dtype)
            for ddof in (0, 1):
                variance, condition = exact_variance(xs, ddof)
                got = function(as_pyst(xs, dtype), ddof=ddof)
                if name == "std":
                    # std = sqrt(var): compare its square, whose relative error is twice as large.
                    got = float(got) ** 2
                    measure = variance_measure(got, variance, condition, n, eps) / 2
                else:
                    measure = variance_measure(got, variance, condition, n, eps)
                worst = max(worst, measure)
    check(name, worst)


# --- log_sum_exp, softmax, log_softmax -----------------------------------------------------------

mpmath.mp.prec = 160


def lse_reference(xs) -> mpmath.mpf:
    return mpmath.log(mpmath.fsum(mpmath.exp(mpmath.mpf(float(v))) for v in xs))


def soft_cases():
    for n in [1, 2, 9, 100, 129, 2000]:
        rng = np.random.default_rng(n)
        yield n, rng.normal(0, 1, n)
        yield n, rng.normal(0, 30, n)
        yield n, rng.uniform(-700, 700, n)


def test_log_sum_exp():
    worst = 0.0
    for n, x in soft_cases():
        for dtype, eps in ((np.float64, EPS64), (np.float32, EPS32)):
            xs = x.astype(dtype)
            reference = lse_reference(xs)
            got = pyst.log_sum_exp(as_pyst(xs, dtype))
            scale = eps * (abs(float(reference)) + math.log2(2 * n))
            worst = max(worst, float(abs(mpmath.mpf(float(got)) - reference)) / scale)
    check("log_sum_exp", worst)


def test_softmax_and_log_softmax():
    worst_soft = worst_log = 0.0
    for n, x in soft_cases():
        for dtype, eps in ((np.float64, EPS64), (np.float32, EPS32)):
            xs = x.astype(dtype)
            if dtype == np.float32:
                xs = np.clip(xs, -80, 80)
            lse = lse_reference(xs)
            top = float(np.max(xs))
            soft = pyst.softmax(as_pyst(xs, dtype)).to_numpy()
            logs = pyst.log_softmax(as_pyst(xs, dtype)).to_numpy()
            tiny = 2.0**-1022 if dtype == np.float64 else 2.0**-126
            for v, s, ls in zip(xs, soft, logs, strict=True):
                y = mpmath.mpf(float(v)) - lse
                p = mpmath.exp(y)
                if p > tiny:
                    # Relative error over the condition number |x - max x| of exp, plus the sum.
                    scale = eps * (abs(float(v) - top) + math.log2(2 * n))
                    worst_soft = max(worst_soft, float(abs(mpmath.mpf(float(s)) - p) / p) / scale)
                scale = eps * (abs(float(y)) + math.log2(2 * n))
                worst_log = max(worst_log, float(abs(mpmath.mpf(float(ls)) - y)) / scale)
    check("softmax", worst_soft)
    check("log_softmax", worst_log)


# --- linspace and quantiles ----------------------------------------------------------------------


def test_linspace():
    worst = 0.0
    rng = np.random.default_rng(7)
    pairs = [(0.0, 1.0), (-1.0, 1.0), (1e-300, 1.0), (-3.7, 1e10), (1e300, -1e300), (0.1, 0.7)]
    pairs += [tuple(rng.normal(0, 10, 2)) for _ in range(20)]
    for start, stop in pairs:
        for num in [2, 3, 10, 101, 1000]:
            for endpoint in (True, False):
                got = pyst.linspace(float(start), float(stop), num, endpoint=endpoint).to_numpy()
                a, b = Fraction(float(start)), Fraction(float(stop))
                div = num - 1 if endpoint else num
                scale = Fraction(EPS64) * max(abs(a), abs(b))
                for i, g in enumerate(got):
                    reference = a + (b - a) * i / div
                    worst = max(worst, float(abs(Fraction(float(g)) - reference) / scale))
    check("linspace", worst)


CONTINUOUS = {
    "interpolated_inverted_cdf": (0, 1),
    "hazen": (Fraction(1, 2), Fraction(1, 2)),
    "weibull": (0, 0),
    "linear": (1, 1),
    "median_unbiased": (Fraction(1, 3), Fraction(1, 3)),
    "normal_unbiased": (Fraction(3, 8), Fraction(3, 8)),
}


def quantile_reference(sorted_x, p: float, alpha, beta) -> tuple[Fraction, Fraction]:
    """Hyndman and Fan's continuous definitions at the exact p, and the scale max(|lo|, |hi|)."""
    n = len(sorted_x)
    h = (n + 1 - alpha - beta) * Fraction(p) + alpha
    j = math.floor(h)
    if j < 1:
        return Fraction(float(sorted_x[0])), abs(Fraction(float(sorted_x[0])))
    if j >= n:
        return Fraction(float(sorted_x[-1])), abs(Fraction(float(sorted_x[-1])))
    lo, hi = Fraction(float(sorted_x[j - 1])), Fraction(float(sorted_x[j]))
    return lo + (h - j) * (hi - lo), max(abs(lo), abs(hi))


@pytest.mark.parametrize("method", list(CONTINUOUS))
def test_quantile(method):
    alpha, beta = CONTINUOUS[method]
    worst = 0.0
    rng = np.random.default_rng(11)
    for n in [1, 2, 5, 10, 101, 1000, 100000]:
        samples = [rng.normal(0, 1, n), rng.uniform(1, 2, n)]
        # A jump at the interpolation point, where an error in the fraction is not damped.
        jump = np.zeros(n)
        jump[n // 2 :] = 1.0
        samples.append(jump)
        for x in samples:
            s = np.sort(x)
            for p in [0.0, 1.0, 0.5, *rng.uniform(0, 1, 6)]:
                got = Fraction(pyst.quantile(pyst.asarray(x), q=float(p), method=method))
                reference, scale = quantile_reference(s, float(p), alpha, beta)
                error = abs(got - reference)
                worst = max(worst, float(error / (Fraction(EPS64) * scale)) if scale else 0.0)
    check("quantile", worst)


def test_median():
    worst = 0.0
    rng = np.random.default_rng(12)
    for n in [1, 2, 3, 10, 1001, 100000]:
        for x in [rng.normal(0, 1, n), rng.uniform(1, 2, n), rng.normal(0, 1e300, n)]:
            s = np.sort(x)
            got = Fraction(pyst.median(pyst.asarray(x)))
            reference, scale = quantile_reference(s, 0.5, 1, 1)
            worst = max(worst, float(abs(got - reference) / (Fraction(EPS64) * scale)))
    check("median", worst)


def test_linspace_end_points():
    rng = np.random.default_rng(8)
    for start, stop in [(0.0, 1.0), (-3.7, 1e10), (1e300, -1e300), *rng.normal(0, 10, (20, 2))]:
        for num in [1, 2, 3, 10, 1001]:
            got = pyst.linspace(float(start), float(stop), num).to_numpy()
            assert got[0] == float(start)
            if num > 1:
                assert got[-1] == float(stop)
            open_end = pyst.linspace(float(start), float(stop), num, endpoint=False).to_numpy()
            assert open_end[0] == float(start)


# --- arange --------------------------------------------------------------------------------------


def arange_cases():
    rng = np.random.default_rng(9)
    cases = [(0.0, 0.3, 0.1), (1.0, 1.3, 0.1), (0.0, 1.0, 0.1), (1.0, 0.0, -0.25), (0.1, 0.7, 0.2)]
    cases += [(-2.5, 2.5, 0.5), (1e16, 1e16 + 64, 3.0), (5.0, 5.0, 1.0), (0.0, 1.0, 1 / 3)]
    for _ in range(200):
        start = float(rng.normal(0, 10))
        step = float(rng.choice([-1, 1]) * 10.0 ** rng.uniform(-3, 1))
        count = int(rng.integers(0, 500))
        # Stops on and next to the grid, where the count turns on one rounding.
        stop = start + count * step
        cases += [(start, stop, step), (start, math.nextafter(stop, math.inf), step)]
        cases += [(start, math.nextafter(stop, -math.inf), step)]
    return cases


def test_arange():
    worst = 0.0
    for start, stop, step in arange_cases():
        got = pyst.arange(start, stop, step=step).to_numpy()
        sense = 1.0 if step > 0 else -1.0
        assert all(sense * (v - stop) < 0 for v in got)
        assert not sense * (math.fma(float(got.size), step, start) - stop) < 0
        for i, v in enumerate(got):
            exact_value = Fraction(start) + i * Fraction(step)
            error = abs(Fraction(float(v)) - exact_value)
            worst = max(worst, float(error / Fraction(math.ulp(float(v)))) if v else 0.0)
    check("arange", worst)


# --- histogram -----------------------------------------------------------------------------------


def test_histogram_edges_and_bins():
    worst = 0.0
    rng = np.random.default_rng(10)
    for low, high in [
        (0.0, 1.0),
        (-3.7, 1e10),
        (-1e300, 1e300),
        *np.sort(rng.normal(0, 10, (20, 2))),
    ]:
        for bins in [1, 3, 10, 101, 1000]:
            low, high = float(low), float(high)
            x = rng.uniform(low, high, 2000) if math.isfinite(high - low) else rng.normal(0, 1, 9)
            # Values on and next to the edges, where a rounding decides the bin.
            edges = pyst.linspace(low, high, bins + 1).to_numpy()
            near = np.concatenate(
                [edges, np.nextafter(edges, -np.inf), np.nextafter(edges, np.inf)]
            )
            x = np.concatenate([x, near])
            counts, got = pyst.histogram(pyst.asarray(x), bins=bins, range=(low, high))
            got = got.to_numpy()
            scale = Fraction(EPS64) * max(abs(Fraction(low)), abs(Fraction(high)))
            for k, e in enumerate(got):
                reference = Fraction(low) + (Fraction(high) - Fraction(low)) * k / bins
                worst = max(worst, float(abs(Fraction(float(e)) - reference) / scale))
            # Every value in [e_k, e_(k+1)) of the returned edges, the last bin closed.
            expected = np.zeros(bins, dtype=np.int64)
            for v in x:
                if got[0] <= v <= got[-1]:
                    k = min(int(np.searchsorted(got, v, side="right")) - 1, bins - 1)
                    expected[k] += 1
            assert np.array_equal(counts.to_numpy(), expected)
    check("histogram", worst)


def test_histogram_weights():
    worst = 0.0
    rng = np.random.default_rng(11)
    for n in [10, 1000, 30000]:
        x = rng.uniform(0, 1, n)
        w = rng.choice([-1.0, 1.0], n) * 10.0 ** rng.uniform(-5, 5, n)
        counts, edges = pyst.histogram(pyst.asarray(x), bins=7, weights=pyst.asarray(w))
        e = edges.to_numpy()
        index = np.minimum(np.searchsorted(e, x, side="right") - 1, 6)
        for k, got in enumerate(counts.to_numpy()):
            members = w[index == k]
            reference = exact_sum(members)
            bound = max(members.size - 1, 0) * Fraction(U64) * exact_sum(np.abs(members))
            worst = max(worst, ratio(abs(Fraction(float(got)) - reference), bound))
    check("histogram_weighted", worst)


# --- Weighted moments ----------------------------------------------------------------------------


def weighted_cases():
    for n in [1, 2, 9, 100, 129, 1000, 8193]:
        rng = np.random.default_rng(20 + n)
        for k, kind in enumerate(["uniform", "normal", "shifted", "wide"]):
            x = data(kind, n, 77 * n + k)
            w = rng.uniform(0, 3, n)
            w[rng.random(n) < 0.1] = 0.0
            w[0] = max(w[0], 0.5)
            yield n, kind, x, w


def test_weighted_mean():
    worst = 0.0
    for n, _, x, w in weighted_cases():
        for dtype in (np.float64, np.float32):
            xs, ws = narrow(x, dtype), w.astype(dtype)
            got = Fraction(float(pyst.mean(as_pyst(xs, dtype), weights=as_pyst(ws, dtype))))
            ex, ew = exact(xs), exact(ws)
            total = sum(ew, Fraction(0))
            reference = sum((a * b for a, b in zip(ex, ew, strict=True)), Fraction(0)) / total
            absolute = sum((abs(a * b) for a, b in zip(ex, ew, strict=True)), Fraction(0))
            spread = (absolute + abs(reference) * sum(abs(b) for b in ew)) / abs(total)
            bound = Fraction(U64) * (abs(reference) + (sum_depth(n) + 1) * spread)
            if dtype == np.float32:
                bound += Fraction(U32) * abs(reference)
            worst = max(worst, ratio(abs(got - reference), bound))
    check("mean_weighted", worst)


def exact_weighted_variance(xs, ws, ddof: int) -> tuple[Fraction, Fraction]:
    """sum w (x - m)^2 / (sum w - ddof) and the condition number sqrt(1 + W m^2 / S)."""
    ex, ew = exact(xs), exact(ws)
    total = sum(ew, Fraction(0))
    mean = sum((a * b for a, b in zip(ex, ew, strict=True)), Fraction(0)) / total
    squares = sum((b * (a - mean) ** 2 for a, b in zip(ex, ew, strict=True)), Fraction(0))
    condition = math.sqrt(1 + float(total * mean**2 / squares)) if squares else 1.0
    return squares / (total - ddof), Fraction(condition)


@pytest.mark.parametrize("name", ["var", "std"])
def test_weighted_var_and_std(name):
    function = getattr(pyst, name)
    worst = 0.0
    for n, kind, x, w in weighted_cases():
        if n < 2 or kind not in ("normal", "shifted"):
            continue
        for dtype, eps in ((np.float64, EPS64), (np.float32, EPS32)):
            xs, ws = x.astype(dtype), w.astype(dtype)
            for ddof in (0, 1):
                variance, condition = exact_weighted_variance(xs, ws, ddof)
                if variance <= 0:
                    continue
                got = function(as_pyst(xs, dtype), ddof=ddof, weights=as_pyst(ws, dtype))
                if name == "std":
                    measure = variance_measure(float(got) ** 2, variance, condition, n, eps) / 2
                else:
                    measure = variance_measure(got, variance, condition, n, eps)
                worst = max(worst, measure)
    check(f"{name}_weighted", worst)


# --- nan = "omit" --------------------------------------------------------------------------------


def with_nans(x: np.ndarray, seed: int) -> np.ndarray:
    """x with about a tenth of its values replaced by nan."""
    rng = np.random.default_rng(seed)
    y = x.copy()
    y[rng.random(x.size) < 0.1] = np.nan
    return y


def test_sum_and_mean_omit():
    worst_sum = worst_mean = 0.0
    for n, _, x in cases(sizes=[1, 2, 9, 100, 129, 1000, 8193, 30000]):
        for dtype in (np.float64, np.float32):
            xs = with_nans(narrow(x, dtype), n)
            kept = xs[~np.isnan(xs)]
            reference = exact_sum(kept)
            got = Fraction(float(pyst.sum(as_pyst(xs, dtype), nan="omit")))
            bound = sum_depth(n) * Fraction(U64) * exact_sum(np.abs(kept))
            if dtype == np.float32:
                bound += Fraction(U32) * abs(reference)
            worst_sum = max(worst_sum, ratio(abs(got - reference), bound))
            if kept.size == 0:
                continue
            mean = reference / kept.size
            got = Fraction(float(pyst.mean(as_pyst(xs, dtype), nan="omit")))
            bound = Fraction(U64) * (abs(mean) + sum_depth(n) * exact_sum(np.abs(kept)) / kept.size)
            if dtype == np.float32:
                bound += Fraction(U32) * abs(mean)
            worst_mean = max(worst_mean, ratio(abs(got - mean), bound))
    check("sum_omit", worst_sum)
    check("mean_omit", worst_mean)


def test_prod_omit():
    worst = 0.0
    for n in [1, 2, 9, 100, 1000]:
        rng = np.random.default_rng(n)
        x = with_nans(np.exp(rng.uniform(-0.3, 0.3, n)) * rng.choice([-1.0, 1.0], n), n)
        for dtype in (np.float64, np.float32):
            xs = x.astype(dtype)
            kept = xs[~np.isnan(xs)]
            reference = exact_prod(kept)
            got = Fraction(float(pyst.prod(as_pyst(xs, dtype), nan="omit")))
            bound = max(kept.size - 1, 0) * Fraction(U64) * abs(reference)
            if dtype == np.float32:
                bound += Fraction(U32) * abs(reference)
            worst = max(worst, ratio(abs(got - reference), bound))
    check("prod_omit", worst)


@pytest.mark.parametrize("name", ["var", "std"])
def test_var_and_std_omit(name):
    function = getattr(pyst, name)
    worst = 0.0
    for n, _, x in cases(sizes=[3, 9, 100, 129, 1000, 8193], kinds=["normal", "shifted"]):
        for dtype, eps in ((np.float64, EPS64), (np.float32, EPS32)):
            xs = with_nans(x.astype(dtype), n)
            kept = xs[~np.isnan(xs)]
            if kept.size < 3:
                continue
            for ddof in (0, 1):
                variance, condition = exact_variance(kept, ddof)
                got = function(as_pyst(xs, dtype), ddof=ddof, nan="omit")
                if name == "std":
                    got = float(got) ** 2
                    measure = variance_measure(got, variance, condition, n, eps) / 2
                else:
                    measure = variance_measure(got, variance, condition, n, eps)
                worst = max(worst, measure)
    check(f"{name}_omit", worst)


def test_cumsum_and_cumprod_omit():
    worst_sum = worst_prod = 0.0
    for _, _, x in cases(sizes=[1, 2, 9, 100, 3000]):
        for dtype in (np.float64, np.float32):
            xs = with_nans(narrow(x, dtype), x.size)
            got = pyst.cumsum(as_pyst(xs, dtype), nan="omit").to_numpy()
            running, absolute = Fraction(0), Fraction(0)
            for k, (v, g) in enumerate(zip(xs, got, strict=True)):
                if not math.isnan(v):
                    running += Fraction(float(v))
                    absolute += abs(Fraction(float(v)))
                bound = k * Fraction(U64) * absolute
                if dtype == np.float32:
                    bound += Fraction(U32) * abs(running)
                worst_sum = max(worst_sum, ratio(abs(Fraction(float(g)) - running), bound))
    for n in [1, 2, 9, 100, 1000]:
        rng = np.random.default_rng(n)
        x = with_nans(np.exp(rng.uniform(-0.3, 0.3, n)) * rng.choice([-1.0, 1.0], n), n + 1)
        for dtype in (np.float64, np.float32):
            xs = x.astype(dtype)
            got = pyst.cumprod(as_pyst(xs, dtype), nan="omit").to_numpy()
            running = Fraction(1)
            for k, (v, g) in enumerate(zip(xs, got, strict=True)):
                if not math.isnan(v):
                    running *= Fraction(float(v))
                bound = k * Fraction(U64) * abs(running)
                if dtype == np.float32:
                    bound += Fraction(U32) * abs(running)
                worst_prod = max(worst_prod, ratio(abs(Fraction(float(g)) - running), bound))
    check("cumsum_omit", worst_sum)
    check("cumprod_omit", worst_prod)


def test_log_sum_exp_omit():
    worst = 0.0
    for n, x in soft_cases():
        for dtype, eps in ((np.float64, EPS64), (np.float32, EPS32)):
            xs = with_nans(x.astype(dtype), n)
            kept = xs[~np.isnan(xs)]
            if kept.size == 0:
                continue
            reference = lse_reference(kept)
            got = pyst.log_sum_exp(as_pyst(xs, dtype), nan="omit")
            scale = eps * (abs(float(reference)) + math.log2(2 * n))
            worst = max(worst, float(abs(mpmath.mpf(float(got)) - reference)) / scale)
    check("log_sum_exp_omit", worst)


def test_quantile_omit():
    worst = 0.0
    rng = np.random.default_rng(13)
    for n in [2, 5, 10, 101, 1000, 100000]:
        for x in [rng.normal(0, 1, n), rng.uniform(1, 2, n)]:
            xs = with_nans(x, n)
            s = np.sort(xs[~np.isnan(xs)])
            if s.size == 0:
                continue
            for p in [0.0, 1.0, 0.5, *rng.uniform(0, 1, 6)]:
                got = Fraction(pyst.quantile(pyst.asarray(xs), q=float(p), nan="omit"))
                reference, scale = quantile_reference(s, float(p), 1, 1)
                error = abs(got - reference)
                worst = max(worst, float(error / (Fraction(EPS64) * scale)) if scale else 0.0)
    check("quantile_omit", worst)


# --- Matrix products -----------------------------------------------------------------------------


def product_bound(a_row, b_column, u: float) -> tuple[Fraction, Fraction, Fraction]:
    """The exact sum of products (real and imaginary parts) and k u sum |a_p| |b_p|."""
    re = im = Fraction(0)
    scale = 0.0
    for p, q in zip(a_row, b_column, strict=True):
        pr, pi = Fraction(float(p.real)), Fraction(float(p.imag))
        qr, qi = Fraction(float(q.real)), Fraction(float(q.imag))
        re += pr * qr - pi * qi
        im += pr * qi + pi * qr
        scale += abs(complex(p)) * abs(complex(q))
    return re, im, len(a_row) * Fraction(u) * Fraction(scale)


def product_cases():
    for k in [1, 2, 7, 64, 257, 1000]:
        for kind in ["normal", "cancel", "wide"]:
            if kind == "wide" and k > 257:
                continue
            a = data(kind, 3 * k, 31 * k).reshape(3, k)
            b = data(kind, 4 * k, 37 * k).reshape(k, 4)
            yield k, kind, a, b


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.complex128, np.complex64])
def test_matmul(dtype):
    u = U32 if dtype in (np.float32, np.complex64) else U64
    worst = 0.0
    for _, kind, a, b in product_cases():
        if kind == "wide" and dtype in (np.float32, np.complex64):
            continue
        if dtype in (np.complex128, np.complex64):
            a = a + 1j * np.roll(a, 1)
            b = b - 1j * np.roll(b, 1)
        a, b = a.astype(dtype), b.astype(dtype)
        got = (as_pyst(a, dtype) @ as_pyst(b, dtype)).to_numpy()
        for i in range(a.shape[0]):
            for j in range(b.shape[1]):
                re, im, bound = product_bound(a[i], b[:, j], u)
                g = complex(got[i, j])
                worst = max(worst, ratio(abs(Fraction(g.real) - re), bound))
                worst = max(worst, ratio(abs(Fraction(g.imag) - im), bound))
    check("matmul_complex" if dtype in (np.complex128, np.complex64) else "matmul", worst)


def einsum_reference(subscripts: str, operands) -> dict:
    """Exact sums of products by direct enumeration, keyed by output index tuples."""
    inputs, output = subscripts.split("->")
    terms = inputs.split(",")
    letters = sorted(set("".join(terms)))
    extent = {}
    for term, op in zip(terms, operands, strict=True):
        for c, e in zip(term, op.shape, strict=True):
            extent[c] = e
    exact_ops = [np.vectorize(lambda v: Fraction(float(v)), otypes=[object])(op) for op in operands]
    total: dict = {}
    scale: dict = {}
    for values in np.ndindex(*[extent[c] for c in letters]):
        where = dict(zip(letters, values, strict=True))
        product = Fraction(1)
        for term, op in zip(terms, exact_ops, strict=True):
            product *= op[tuple(where[c] for c in term)]
        key = tuple(where[c] for c in output)
        total[key] = total.get(key, Fraction(0)) + product
        scale[key] = scale.get(key, Fraction(0)) + abs(product)
    return total, scale


EINSUM_CASES = [
    ("ij,jk->ik", [(3, 50), (50, 4)]),
    ("i,i->", [(300,)] * 2),
    ("ii->", [(40, 40)]),
    ("ij->j", [(60, 5)]),
    ("ijk,jl,kl->i", [(2, 6, 7), (6, 5), (7, 5)]),
    ("ij,ij,ij->i", [(4, 30)] * 3),
]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_einsum(dtype):
    worst = 0.0
    for index, (subscripts, shapes) in enumerate(EINSUM_CASES):
        for kind in ["normal", "cancel", "wide"]:
            if kind == "wide" and dtype == np.float32:
                continue
            operands = [
                narrow(data(kind, math.prod(s), 41 * index + t), dtype).reshape(s)
                for t, s in enumerate(shapes)
            ]
            got = pyst.einsum(subscripts, [as_pyst(op, dtype) for op in operands])
            got = np.asarray(got.to_numpy() if isinstance(got, pyst.ndarray) else got)
            total, scale = einsum_reference(subscripts, operands)
            count = count_terms(subscripts, shapes) + len(operands) - 1
            for key, reference in total.items():
                value = Fraction(float(got[key] if key else got))
                bound = count * Fraction(U64) * scale[key]
                if dtype == np.float32:
                    bound += Fraction(U32) * abs(reference)
                worst = max(worst, ratio(abs(value - reference), bound))
    check("einsum", worst)


def count_terms(subscripts: str, shapes) -> int:
    """The number of products summed into each output element."""
    inputs, output = subscripts.split("->")
    extent = {}
    for term, shape in zip(inputs.split(","), shapes, strict=True):
        for c, e in zip(term, shape, strict=True):
            extent[c] = e
    return math.prod(e for c, e in extent.items() if c not in output)


@pytest.mark.deep
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_sum_deep(dtype):
    worst = max(sum_measure(x, dtype) for _, _, x in cases(DEEP_SIZES, ["normal", "uniform"]))
    check("sum", worst)
