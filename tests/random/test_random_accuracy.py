# SPDX-License-Identifier: MIT
"""pystat.random against the bounds of contracts/random.toml.

Quasi-random points are compared with their exact values as rationals: the unscrambled and the
scrambled Halton points and the Latin hypercube points are rebuilt from the generator's words
(the Philox block function is exposed for testing), so even the random parts are exact references.
Discrepancies are compared with the closed forms in rational arithmetic, relative to the
condition number of the closed form. The ziggurat tables of the normal and exponential samplers
are checked layer by layer against the area of their construction in mpmath.
"""

import math
import pathlib
import tomllib
from fractions import Fraction

import mpmath
import numpy as np
import pytest

import pystat as pyst

R = pyst.random
CORE = pyst._core.random
ROOT = pathlib.Path(__file__).resolve().parents[2]
CONTRACT = tomllib.loads((ROOT / "contracts" / "random.toml").read_text())
EPS = float(np.finfo(np.float64).eps)


def state(g):
    """The key words and the position of a generator."""
    _, _, key0, key1, position = g.__getstate__()
    return [key0, key1], position


def first_words(key, position, stream, start, count):
    """Word 0 of elements start .. start + count of one stream (four elements to a block)."""
    out = []
    for e in range(start, start + count):
        out.append(CORE._philox([0, e >> 2, position, stream], key)[e & 3])
    return out


def unit(word):
    return Fraction(word >> 11, 1 << 53)


def random_order(key, position, start, count):
    """Elements start .. start + count ordered by (word 0, index): the positions, smallest first."""
    words = first_words(key, position, 0, start, count)
    return sorted(range(count), key=lambda j: (words[j], j))


def ulp_error(value: float, exact: Fraction) -> float:
    """|value - exact| in ULP of the exact value."""
    return float(abs(Fraction(value) - exact)) / math.ulp(float(exact)) if exact else abs(value)


def primes(count):
    out, k = [], 2
    while len(out) < count:
        if all(k % p for p in out if p * p <= k):
            out.append(k)
        k += 1
    return out


def halton_exact(k, base, perm=None):
    """Σ_j π_j(a_j) b^(-j-1) over the digit positions J with b^J >= 2^53, as a rational."""
    digits = 0
    while base**digits < 1 << 53:
        digits += 1
    value = 0
    for j in range(digits):
        a = k % base
        k //= base
        value += (perm[j][a] if perm else a) * base ** (digits - 1 - j)
    return Fraction(value, base**digits)


def halton_errors():
    for dim in (1, 3, 12, 40):
        bases = primes(dim)
        for start in (0, 1, 12345, 2**40 + 7):
            x = np.asarray(R.halton(40, dim, scramble=False, start=start))
            for i in range(40):
                for d in range(dim):
                    yield ulp_error(float(x[i, d]), halton_exact(start + i, bases[d]))
        g = R.Generator(11 + dim)
        key, position = state(g)
        x = np.asarray(R.halton(30, dim, start=99, rng=g))
        # Digit permutations: (d, j) takes b consecutive elements of stream 0.
        element = 0
        for d, b in enumerate(bases):
            digits = 0
            while b**digits < 1 << 53:
                digits += 1
            perm = []
            for _ in range(digits):
                perm.append(random_order(key, position, element, b))
                element += b
            for i in range(30):
                exact = min(halton_exact(99 + i, b, perm), Fraction(1) - Fraction(1, 1 << 53))
                yield ulp_error(float(x[i, d]), exact)


def sobol_errors():
    """Dimension 1 is the van der Corput sequence in Gray-code order; the scrambled points keep
    the 53-bit grid."""
    for start in (0, 5, 2**33 + 3):
        x = np.asarray(R.sobol(64, 2, scramble=False, start=start))
        for i in range(64):
            k = start + i
            gray = k ^ (k >> 1)
            bits = 0
            exact = Fraction(0)
            while gray:
                bits += 1
                if gray & 1:
                    exact += Fraction(1, 1 << bits)
                gray >>= 1
            exact = Fraction(math.floor(exact * (1 << 53)), 1 << 53)
            yield ulp_error(float(x[i, 0]), exact)
    y = np.asarray(R.sobol(256, 8, rng=R.Generator(3)))
    yield 0.0 if np.all(y * 2.0**53 == np.floor(y * 2.0**53)) else math.inf


def latin_errors():
    for n, dim in ((1, 1), (7, 3), (100, 2), (4096, 2)):
        for centered in (False, True):
            g = R.Generator(n + dim)
            key, position = state(g)
            x = np.asarray(R.latin_hypercube(n, dim, centered=centered, rng=g))
            for d in range(dim):
                order = random_order(key, position, d * n, n)
                offsets = first_words(key, position, 1, d * n, n) if not centered else None
                for i in range(n):
                    u = Fraction(1, 2) if centered else unit(offsets[i])
                    exact = (order[i] + u) / n
                    yield ulp_error(float(x[i, d]), exact)


def discrepancy_parts(points, method):
    """The constant, single-sum and double-sum terms of the squared discrepancy, exactly."""
    n, d = len(points), len(points[0])
    x = [[Fraction(v) for v in row] for row in points]
    half = Fraction(1, 2)

    def prod(values):
        out = Fraction(1)
        for v in values:
            out *= v
        return out

    pairs = 0
    for r in x:
        for q in x:
            terms = []
            for a, b in zip(r, q, strict=True):
                delta = abs(a - b)
                if method == "centered":
                    terms.append(1 + abs(a - half) / 2 + abs(b - half) / 2 - delta / 2)
                elif method == "wrap_around":
                    terms.append(Fraction(3, 2) - delta * (1 - delta))
                elif method == "mixture":
                    terms.append(
                        Fraction(15, 8)
                        - abs(a - half) / 4
                        - abs(b - half) / 4
                        - 3 * delta / 4
                        + delta**2 / 2
                    )
                else:
                    terms.append(1 - max(a, b))
            pairs += prod(terms)
    pairs /= n * n
    if method == "centered":
        single = sum(prod(1 + abs(v - half) / 2 - abs(v - half) ** 2 / 2 for v in r) for r in x)
        return Fraction(13, 12) ** d, -2 * single / n, pairs
    if method == "wrap_around":
        return -(Fraction(4, 3) ** d), Fraction(0), pairs
    if method == "mixture":
        single = sum(
            prod(Fraction(5, 3) - abs(v - half) / 4 - abs(v - half) ** 2 / 4 for v in r) for r in x
        )
        return Fraction(19, 12) ** d, -2 * single / n, pairs
    single = sum(prod(1 - v * v for v in r) for r in x)
    return Fraction(1, 3**d), -Fraction(2, 2**d) * single / n, pairs


def discrepancy_errors():
    """|D - D_exact| / (D_exact kappa eps), kappa = (|c| + |s| + |t|) / (2 D²) the condition
    number of D = sqrt(c + s + t) with respect to relative errors of its three terms."""
    sets = []
    for n, dim in ((1, 1), (5, 2), (64, 3), (128, 6)):
        sets.append(R.halton(n, dim, rng=R.Generator(n)))
        sets.append(R.sobol(n, dim, rng=R.Generator(n + 1)))
        sets.append(R.uniform(shape=(n, dim), rng=R.Generator(n + 2)))
        sets.append(R.latin_hypercube(n, dim, rng=R.Generator(n + 3)))
    sets.append(pyst.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]]))
    for x in sets:
        points = np.asarray(x).tolist()
        for method in ("centered", "wrap_around", "mixture", "l2_star"):
            c, s, t = discrepancy_parts(points, method)
            squared = c + s + t
            exact = mpmath.sqrt(mpmath.mpf(squared.numerator) / squared.denominator)
            kappa = float((abs(c) + abs(s) + abs(t)) / (2 * squared))
            got = R.discrepancy(x, method=method)
            yield float(abs(mpmath.mpf(got) - exact) / exact) / (kappa * EPS)


def ziggurat_errors(name):
    """max over layers of |area / v - 1| / eps for the tables in the binary's source: layer i of
    1 .. 255 is x[i] h[i] with the height table h, the base strip x[0] f(r)."""
    import ziggurat_table

    text = (ROOT / "cpp" / "random" / "ziggurat_table.inc").read_text()
    tables = {}
    for part in ("X", "Height"):
        label = f"kZiggurat{name}{part}{{"
        body = text[text.index(label) + len(label) : text.index("};", text.index(label))]
        tables[part] = [
            mpmath.mpf(float.fromhex(v)) for v in body.replace("\n", "").split(",") if v.strip()
        ]
    mpmath.mp.dps = 60
    if name == "Normal":
        f = lambda t: mpmath.exp(-t * t / 2)  # noqa: E731
        inverse = lambda y: mpmath.sqrt(-2 * mpmath.log(y))  # noqa: E731
        tail = lambda r: mpmath.sqrt(mpmath.pi / 2) * mpmath.erfc(r / mpmath.sqrt(2))  # noqa: E731
        start = "3.6541528853610088"
    else:
        f = lambda t: mpmath.exp(-t)  # noqa: E731
        inverse = lambda y: -mpmath.log(y)  # noqa: E731
        tail = lambda r: mpmath.exp(-r)  # noqa: E731
        start = "7.69711747013104972"
    v = ziggurat_table.table(f, inverse, tail, start)[1]
    x, height = tables["X"], tables["Height"]
    yield float(abs(x[0] * f(x[1]) / v - 1)) / EPS
    for i in range(1, 256):
        yield float(abs(x[i] * height[i] / v - 1)) / EPS


def uniform_errors():
    """0 when every value lies on the grid of 2^-53 (2^-24 for float32) in [0, 1)."""
    for dtype, bits in (("float64", 53), ("float32", 24)):
        x = np.asarray(R.uniform(shape=100_000, dtype=dtype, rng=R.Generator(1))).astype(float)
        on_grid = np.all(x * 2.0**bits == np.floor(x * 2.0**bits)) and np.all((0 <= x) & (x < 1))
        yield 0.0 if on_grid else math.inf


MEASURES = {
    "uniform": uniform_errors,
    "halton": halton_errors,
    "sobol": sobol_errors,
    "latin_hypercube": latin_errors,
    "discrepancy": discrepancy_errors,
    "standard_normal": lambda: ziggurat_errors("Normal"),
    "standard_exponential": lambda: ziggurat_errors("Exponential"),
}


def measure(name) -> float:
    return max(MEASURES[name]())


@pytest.mark.parametrize("name", sorted(CONTRACT))
def test_meets_the_contract(name):
    assert measure(name) <= CONTRACT[name]["tolerance"]


if __name__ == "__main__":
    for name in MEASURES:
        print(name, measure(name))


def test_ziggurat_tables_are_generated():
    import ziggurat_table

    assert (ROOT / "cpp" / "random" / "ziggurat_table.inc").read_text() == ziggurat_table.render()
