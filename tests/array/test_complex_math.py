# SPDX-License-Identifier: MIT
"""Complex asin, acos, asinh, acosh, atan and atanh against contracts/array.toml and C99 Annex G.

complex128 is measured on the committed reference set of the contract (ball arithmetic) and on a
separate sweep against mpmath; complex64 on the same reference inputs rounded to float32, against
mpmath. mpmath's precision is doubled until both parts of the float64 result stop changing, since
its atan and atanh lose bits to cancellation near the branch cuts. The measure is normwise
(process section 5.2): max(|error of the real part|, |error of the imaginary part|) in ULP of the
modulus of the reference.
"""

import cmath
import math
import random
import struct

import accuracy
import mpmath
import numpy as np
import pytest

import pystat as pyst
import refs

NAMES = ["asin", "acos", "asinh", "acosh", "atan", "atanh"]
# The complex128 entries of these functions, by function name ("asin") and imaginary part
# ("asin_imag"); their entries are named "asin_complex" and "asin_complex_imag".
CONTRACT = {
    e.name.replace("_complex", "", 1): e
    for e in refs.load_contracts(["array"])
    if e.name.split("_")[0] in NAMES and "_complex" in e.name and "dtype" not in e.table
}
INF, NAN = math.inf, math.nan
PI = math.pi


def mp_reference(name: str, z: complex) -> complex:
    """f(z) rounded to float64 parts, once doubling the precision leaves the rounding unchanged."""
    function = getattr(mpmath, name)
    previous = None
    prec = 128
    while prec <= 16384:
        with mpmath.workprec(prec):
            w = function(mpmath.mpc(z.real, z.imag))
            value = complex(float(w.real), float(w.imag))
        if value == previous:
            return value
        previous = value
        prec *= 2
    raise ArithmeticError(f"{name}({z}) did not settle")


def normwise_ulp(value: complex, reference: complex, dtype) -> float:
    """max(|Δ re|, |Δ im|) in ULP of |reference| in the precision of `dtype`."""
    scale = np.spacing(dtype(abs(reference))).astype(np.float64)
    scale = max(float(scale), float(np.finfo(dtype).smallest_subnormal))
    error = max(abs(value.real - reference.real), abs(value.imag - reference.imag))
    return error / scale


def committed_points(name: str) -> list[complex]:
    (x, y), _ = refs.load("array", CONTRACT[name].name)
    return [complex(a, b) for a, b in zip(x, y, strict=True)]


# --- Accuracy ----------------------------------------------------------------------------------


@pytest.mark.parametrize("entry", list(CONTRACT.values()), ids=list(CONTRACT))
def test_complex128_meets_the_contract_on_the_reference_set(entry):
    inputs, reference = refs.load(entry.module, entry.name)
    envelope = refs.load_envelope(entry.module, entry.name)
    values = accuracy.evaluate_entry(entry, inputs)
    worst = max(
        accuracy.ulp_error(values[i], reference[i], envelope[i]) for i in range(len(reference))
    )
    assert worst <= entry.table["tolerance_ulp"]


def sweep_points(seed: int, count: int) -> list[complex]:
    """|x| and |y| log-uniform in [1e-300, 1e300], every quadrant, plus a share near |z| = 1."""
    rng = random.Random(seed)
    points = []
    for k in range(count):
        if k % 4 == 3:
            t = rng.uniform(-PI, PI)
            r = 1 + rng.choice([-1, 1]) * 10 ** rng.uniform(-16, -1)
            z = cmath.rect(r, t)
        else:
            z = complex(
                rng.choice([-1, 1]) * 10 ** rng.uniform(-300, 300),
                rng.choice([-1, 1]) * 10 ** rng.uniform(-300, 300),
            )
        points.append(z)
    return points


@pytest.mark.parametrize("name", NAMES)
def test_complex128_against_mpmath(name):
    tolerance = CONTRACT[name].table["tolerance_ulp"]
    points = sweep_points(NAMES.index(name), 400)
    values = list(getattr(pyst, name)(pyst.array(points)).to_numpy())
    worst = max(
        normwise_ulp(complex(v), mp_reference(name, z), np.float64)
        for z, v in zip(points, values, strict=True)
    )
    assert worst <= tolerance


def dense_worst(name: str, count: int) -> float:
    """Largest normwise error over `count` uniform points of [-1.2, 1.2] x [-1.6, 1.6], the box
    around the branch points that holds the largest errors of asin, acos, asinh and acosh."""
    rng = random.Random(NAMES.index(name))
    points = [complex(rng.uniform(-1.2, 1.2), rng.uniform(-1.6, 1.6)) for _ in range(count)]
    values = getattr(pyst, name)(pyst.array(points)).to_numpy()
    function = getattr(mpmath, name)
    worst = 0.0
    # 200 bits settle every rounding here: the box keeps |z|, |z +- 1| and |z +- i| away from
    # the cancellation that mp_reference guards against, apart from sets of measure zero.
    with mpmath.workprec(200):
        for z, v in zip(points, values, strict=True):
            w = function(mpmath.mpc(z.real, z.imag))
            reference = complex(float(w.real), float(w.imag))
            worst = max(worst, normwise_ulp(complex(v), reference, np.float64))
    return worst


@pytest.mark.parametrize("name", NAMES[:4])
def test_complex128_dense_box(name):
    assert dense_worst(name, 4000) <= CONTRACT[name].table["tolerance_ulp"]


@pytest.mark.deep
@pytest.mark.parametrize("name", NAMES[:4])
def test_complex128_dense_box_deep(name):
    # The largest errors of the float64 kernel were about one point in 10^5 of the box.
    assert dense_worst(name, 300000) <= CONTRACT[name].table["tolerance_ulp"]


@pytest.mark.parametrize("name", NAMES)
def test_complex64_against_mpmath(name):
    tolerance = CONTRACT[name].table["tolerance_ulp_complex64"]
    z64 = np.array(committed_points(name) + committed_points(f"{name}_imag"), dtype=np.complex128)
    with np.errstate(over="ignore"):
        z32 = z64.astype(np.complex64)
    # Points that leave the float32 range, or round onto a branch cut (a zero part), are left to
    # the special-value and branch-cut tests: mpmath does not carry the sign of zero.
    z32 = z32[np.isfinite(z32) & (z32.real != 0) & (z32.imag != 0)]
    values = getattr(pyst, name)(pyst.asarray(z32)).to_numpy()
    assert values.dtype == np.complex64
    worst = max(
        normwise_ulp(complex(v), mp_reference(name, complex(z)), np.float32)
        for z, v in zip(z32, values, strict=True)
    )
    assert worst <= tolerance


@pytest.mark.parametrize(
    "name, z, expected",
    [
        ("asin", 1e8 + 0j, complex(1.5707963267948966, 19.11382792451231)),
        ("asin", 1e300j, complex(0.0, 691.4686750787737)),
        ("asinh", 1e-300 + 0j, complex(1e-300, 0.0)),
        ("asin", 0.5 + 1e-20j, complex(0.5235987755982989, 1.1547005383792515e-20)),
        ("atan", 1e-20 + 1e-20j, complex(1e-20, 1e-20)),
        ("acos", 1e300 + 1e300j, complex(0.7853981633974483, -691.8152486690536)),
        ("acosh", -1e-300 + 0j, complex(0.0, 1.5707963267948966)),
        ("atanh", 1 + 1e-300j, complex(345.73433753938684, 0.7853981633974483)),
    ],
)
def test_extreme_arguments(name, z, expected):
    value = getattr(pyst, name)(z)
    assert normwise_ulp(value, expected, np.float64) <= 1


# --- Special values and branch cuts --------------------------------------------------------------


def bits(v: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", v))[0]


def same(a: float, b: float, signed: bool = True) -> bool:
    """Equal as floats, with nan equal to nan and the sign of zero significant when `signed`."""
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if not signed:
        return abs(a) == abs(b)
    return a == b and math.copysign(1, a) == math.copysign(1, b)


def same_complex(a: complex, b: complex) -> bool:
    return same(a.real, b.real) and same(a.imag, b.imag)


# C99 Annex G for arguments with non-negative signs; U(v) marks a part whose sign is unspecified.
F = 1.5


class U(float):
    pass


C99 = {
    "asinh": [
        (0.0, 0.0, 0.0, 0.0),
        (F, INF, INF, PI / 2),
        (0.0, INF, INF, PI / 2),
        (F, NAN, NAN, NAN),
        (0.0, NAN, NAN, NAN),
        (INF, F, INF, 0.0),
        (INF, 0.0, INF, 0.0),
        (INF, INF, INF, PI / 4),
        (INF, NAN, INF, NAN),
        (NAN, 0.0, NAN, 0.0),
        (NAN, F, NAN, NAN),
        (NAN, INF, U(INF), NAN),
        (NAN, NAN, NAN, NAN),
    ],
    "acos": [
        (0.0, 0.0, PI / 2, -0.0),
        (-0.0, 0.0, PI / 2, -0.0),
        (0.0, NAN, PI / 2, NAN),
        (-0.0, NAN, PI / 2, NAN),
        (F, INF, PI / 2, -INF),
        (0.0, INF, PI / 2, -INF),
        (F, NAN, NAN, NAN),
        (-INF, F, PI, -INF),
        (INF, F, 0.0, -INF),
        (-INF, INF, 3 * PI / 4, -INF),
        (INF, INF, PI / 4, -INF),
        (INF, NAN, NAN, U(INF)),
        (-INF, NAN, NAN, U(INF)),
        (NAN, F, NAN, NAN),
        (NAN, INF, NAN, -INF),
        (NAN, NAN, NAN, NAN),
    ],
    "acosh": [
        (0.0, 0.0, 0.0, PI / 2),
        (-0.0, 0.0, 0.0, PI / 2),
        (F, INF, INF, PI / 2),
        (0.0, INF, INF, PI / 2),
        (F, NAN, NAN, NAN),
        (0.0, NAN, NAN, NAN),
        (-INF, F, INF, PI),
        (INF, F, INF, 0.0),
        (-INF, INF, INF, 3 * PI / 4),
        (INF, INF, INF, PI / 4),
        (INF, NAN, INF, NAN),
        (-INF, NAN, INF, NAN),
        (NAN, F, NAN, NAN),
        (NAN, INF, INF, NAN),
        (NAN, NAN, NAN, NAN),
    ],
    "atanh": [
        (0.0, 0.0, 0.0, 0.0),
        (0.0, NAN, 0.0, NAN),
        (1.0, 0.0, INF, 0.0),
        (F, INF, 0.0, PI / 2),
        (0.0, INF, 0.0, PI / 2),
        (F, NAN, NAN, NAN),
        (INF, F, 0.0, PI / 2),
        (INF, 0.0, 0.0, PI / 2),
        (INF, INF, 0.0, PI / 2),
        (INF, NAN, 0.0, NAN),
        (NAN, F, NAN, NAN),
        (NAN, INF, U(0.0), PI / 2),
        (NAN, NAN, NAN, NAN),
    ],
}
CASES = [(name, *row) for name, rows in C99.items() for row in rows]


@pytest.mark.parametrize("dtype", [pyst.complex128, pyst.complex64])
@pytest.mark.parametrize("name, x, y, re, im", CASES)
def test_c99_special_values(dtype, name, x, y, re, im):
    w = getattr(pyst, name)(pyst.array([complex(x, y)], dtype=dtype))[0]
    for value, expected in ((w.real, re), (w.imag, im)):
        rounded = float(np.float32(expected)) if dtype is pyst.complex64 else float(expected)
        assert same(value, rounded, signed=not isinstance(expected, U))


SPECIAL = [0.0, -0.0, 1.0, -1.0, F, -F, 1e300, -1e-300, INF, -INF, NAN]
GRID = [complex(x, y) for x in SPECIAL for y in SPECIAL]


@pytest.mark.parametrize("name", NAMES)
def test_conjugate_symmetry(name):
    # f(conj z) = conj f(z) bit for bit, which carries the C99 tables to negative imaginary signs.
    f = getattr(pyst, name)
    for z in GRID:
        a, b = f(z.conjugate()), f(z).conjugate()
        # The imaginary part of a nan result may carry either sign.
        assert same(a.real, b.real) and same(a.imag, b.imag, signed=not math.isnan(b.imag)), z


@pytest.mark.parametrize("name", ["asin", "asinh", "atan", "atanh"])
def test_odd(name):
    f = getattr(pyst, name)
    for z in GRID:
        a, b = f(-z), -f(z)
        assert same(a.real, b.real, signed=not math.isnan(z.real)), z
        assert same(a.imag, b.imag, signed=not math.isnan(b.imag)), z


@pytest.mark.parametrize("trig, hyperbolic", [("asin", "asinh"), ("atan", "atanh")])
def test_trigonometric_from_hyperbolic(trig, hyperbolic):
    # C99 defines casin(z) = -i casinh(iz) and catan(z) = -i catanh(iz), including the special
    # values; with iz = -y + ix and -i(P + iQ) = Q - iP the parts exchange exactly.
    f, g = getattr(pyst, trig), getattr(pyst, hyperbolic)
    for z in GRID:
        h = g(complex(-z.imag, z.real))
        assert same_complex(f(z), complex(h.imag, -h.real)), z


# Branch cuts: the value on a cut is the limit from the side that the sign of the zero part names.
CUTS = [
    ("asin", [complex(s * x, 0.0) for s in (1, -1) for x in (1.5, 1e10, 1e300)]),
    ("acos", [complex(s * x, 0.0) for s in (1, -1) for x in (1.5, 1e10, 1e300)]),
    ("atanh", [complex(s * x, 0.0) for s in (1, -1) for x in (1.5, 1e10, 1e300)]),
    ("acosh", [complex(x, 0.0) for x in (-1e300, -1.5, -0.5, 0.0, 0.5)]),
    ("asinh", [complex(0.0, s * y) for s in (1, -1) for y in (1.5, 1e10, 1e300)]),
    ("atan", [complex(0.0, s * y) for s in (1, -1) for y in (1.5, 1e10, 1e300)]),
]


@pytest.mark.parametrize("name, points", CUTS, ids=[c[0] for c in CUTS])
def test_branch_cuts(name, points):
    f = getattr(pyst, name)
    for z in points:
        for sign in (1.0, -1.0):
            if z.imag == 0:
                arg = complex(z.real, math.copysign(0.0, sign))
                side = mpmath.mpc(z.real, sign * mpmath.mpf("1e-500"))
            else:
                arg = complex(math.copysign(0.0, sign), z.imag)
                side = mpmath.mpc(sign * mpmath.mpf("1e-500"), z.imag)
            with mpmath.workprec(4000):
                w = getattr(mpmath, name)(side)
                expected = complex(float(w.real), float(w.imag))
            value = f(arg)
            assert normwise_ulp(value, expected, np.float64) <= 1, arg
            # The part that is zero on the cut keeps the sign of the zero argument part.
            for part in ("real", "imag"):
                if getattr(expected, part) == 0:
                    assert getattr(value, part) == 0


@pytest.mark.parametrize(
    "name, z, expected",
    [
        ("asin", complex(1, 0.0), complex(PI / 2, 0.0)),
        ("asin", complex(-1, -0.0), complex(-PI / 2, -0.0)),
        ("acos", complex(1, 0.0), complex(0.0, -0.0)),
        ("acos", complex(-1, -0.0), complex(PI, 0.0)),
        ("acosh", complex(1, 0.0), complex(0.0, 0.0)),
        ("acosh", complex(-1, -0.0), complex(0.0, -PI)),
        ("asinh", complex(0.0, 1), complex(0.0, PI / 2)),
        ("asinh", complex(-0.0, -1), complex(-0.0, -PI / 2)),
        ("atan", complex(1, 0.0), complex(PI / 4, 0.0)),
        ("atanh", complex(-0.0, 1), complex(-0.0, PI / 4)),
    ],
)
def test_branch_points(name, z, expected):
    assert same_complex(getattr(pyst, name)(z), expected)


def test_sqrt_infinite_with_nan():
    # C99 G.6.4.2: sqrt(+inf + i nan) = +inf + i nan, sqrt(-inf + i nan) = nan +- i inf.
    for dtype in (pyst.complex128, pyst.complex64):
        w = pyst.sqrt(pyst.array([complex(INF, NAN), complex(-INF, NAN)], dtype=dtype))
        assert w[0].real == INF and math.isnan(w[0].imag)
        assert math.isnan(w[1].real) and math.isinf(w[1].imag)


def test_scalar_matches_array():
    points = sweep_points(99, 64)
    for name in NAMES:
        f = getattr(pyst, name)
        values = f(pyst.array(points)).to_numpy()
        assert all(f(z) == complex(v) for z, v in zip(points, values, strict=True))
