# SPDX-License-Identifier: MIT
"""Operators and element-wise functions: dtype rules, Python's integer and float semantics."""

import cmath
import math
import struct
import warnings

import pytest
from hypothesis import given
from hypothesis import strategies as st

import pystat as pyst

INT32 = st.integers(min_value=-(2**31), max_value=2**31 - 1)
FINITE = st.floats(allow_nan=False, allow_infinity=False, width=64)


def values(x):
    return x.to_numpy().tolist()


@pytest.mark.parametrize(
    "a, b, expected",
    [
        (pyst.uint8, pyst.int32, pyst.int32),
        (pyst.uint8, pyst.float32, pyst.float32),
        (pyst.int32, pyst.float32, pyst.float64),
        (pyst.int64, pyst.float32, pyst.float64),
        (pyst.float32, pyst.float64, pyst.float64),
        (pyst.float32, pyst.complex64, pyst.complex64),
        (pyst.float64, pyst.complex64, pyst.complex128),
        (pyst.bool, pyst.uint8, pyst.uint8),
        (pyst.bool, pyst.bool, pyst.int64),
    ],
)
def test_promotion(a, b, expected):
    assert (pyst.zeros(1, dtype=a) + pyst.zeros(1, dtype=b)).dtype is expected


def test_weak_python_scalars():
    assert (pyst.zeros(1, dtype=pyst.float32) * 2.0).dtype is pyst.float32
    assert (pyst.zeros(1, dtype=pyst.uint8) + 1).dtype is pyst.uint8
    assert (pyst.zeros(1, dtype=pyst.int32) * 2.5).dtype is pyst.float64
    assert (pyst.zeros(1, dtype=pyst.float32) * 1j).dtype is pyst.complex64
    assert (pyst.zeros(1, dtype=pyst.bool) + 1).dtype is pyst.int64
    with pytest.warns(pyst.warnings.CastWarning):
        assert values(pyst.zeros(1, dtype=pyst.uint8) + 300) == [44]


def test_true_division_of_integers_is_float64():
    assert values(pyst.arange(0, 3) / 2) == [0.0, 0.5, 1.0]
    assert (pyst.array([True]) / pyst.array([True])).dtype is pyst.float64


@given(INT32, INT32.filter(lambda v: v != 0))
def test_integer_floor_division_and_remainder_match_python(a, b):
    x, y = pyst.array([a]), pyst.array([b])
    assert (x // y).item() == a // b
    assert (x % y).item() == a % b


@given(FINITE, FINITE.filter(lambda v: v != 0.0))
def test_float_floor_division_and_remainder_match_python(a, b):
    x, y = pyst.array([a]), pyst.array([b])
    q, r = (x // y).item(), (x % y).item()
    expected_q, expected_r = a // b, a % b
    assert q == expected_q or (math.isnan(q) and math.isnan(expected_q))
    assert r == expected_r and math.copysign(1, r) == math.copysign(1, expected_r)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_float_floor_division_of_long_arrays_matches_python(dtype):
    # Quotients next to integers, in chunks without unusual values, where the kernel takes its
    # fast path, and the same with a zero divisor, nan and inf mixed in.
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(4)
    n = 3000
    y = (
        np.ldexp(rng.uniform(0.5, 1, n), rng.integers(-60, 60, n)) * rng.choice([-1, 1], n)
    ).astype(dtype)
    k = np.floor(np.ldexp(rng.uniform(0, 1, n), rng.integers(0, 20, n))) * rng.choice([-1, 1], n)
    x = (k * y).astype(dtype)
    step = rng.integers(-2, 3, n)
    x = np.where(step > 0, np.nextafter(x, np.inf), np.where(step < 0, np.nextafter(x, -np.inf), x))
    for xs, ys in ((x, y), (np.append(x, [1.0, np.nan, np.inf]), np.append(y, [0.0, 1.0, 2.0]))):
        xs, ys = xs.astype(dtype), ys.astype(dtype)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            q = (pyst.asarray(xs) // pyst.asarray(ys)).to_numpy()
            r = (pyst.asarray(xs) % pyst.asarray(ys)).to_numpy()
        for i in range(xs.size):
            a, b = float(xs[i]), float(ys[i])
            if b == 0 or not math.isfinite(a):
                continue
            want_q, want_r = np.array([a // b, a % b], dtype=dtype)
            assert q[i] == want_q and math.copysign(1, q[i]) == math.copysign(1, want_q)
            assert r[i] == want_r and math.copysign(1, r[i]) == math.copysign(1, want_r)


def test_integer_edge_cases():
    big = pyst.array([-(2**63)])
    assert (big // -1).item() == -(2**63)
    assert (big % -1).item() == 0
    assert values(pyst.array([2**62]) * 4) == [0]  # wraps
    with pytest.raises(ZeroDivisionError, match="integer division by zero"):
        pyst.arange(0, 3) // pyst.array([1, 0, 1])
    with pytest.raises(ZeroDivisionError):
        pyst.arange(0, 3) % 0
    with pytest.raises(ValueError, match="negative integer powers"):
        pyst.arange(0, 3) ** -1
    assert values(pyst.array([1.0, -1.0]) / 0.0) == [math.inf, -math.inf]


def test_bool_arithmetic_and_logic():
    t, f = pyst.array([True, True]), pyst.array([True, False])
    assert values(t + f) == [2, 1] and (t + f).dtype is pyst.int64
    assert values(t & f) == [True, False] and (t & f).dtype is pyst.bool
    assert values(~f) == [False, True]


def test_bool_in_unary_functions_is_zero_and_one():
    # Conventions section 3: integer-valued functions give int64, real-valued ones float64; ~ and
    # the floating-point class tests keep bool.
    b = pyst.array([True, False])
    for f in (pyst.floor, pyst.ceil, pyst.trunc, pyst.rint, pyst.sign, pyst.real, pyst.conj):
        assert f(b).dtype is pyst.int64 and values(f(b)) == [1, 0], f
    assert pyst.imag(b).dtype is pyst.int64 and values(pyst.imag(b)) == [0, 0]
    assert pyst.bit_count(b).dtype is pyst.int64 and values(pyst.bit_count(b)) == [1, 0]
    assert abs(b).dtype is pyst.int64 and values(abs(b)) == [1, 0]
    assert values(-b) == [-1, 0] and (-b).dtype is pyst.int64
    assert round(b).dtype is pyst.int64 and round(b, 2).dtype is pyst.int64
    assert pyst.exp(b).dtype is pyst.float64 and values(pyst.exp(b)) == [math.e, 1.0]
    assert pyst.angle(b).dtype is pyst.float64
    assert pyst.isnan(b).dtype is pyst.bool and (~b).dtype is pyst.bool
    assert pyst.floor(True) == 1 and type(pyst.floor(True)) is int
    out = pyst.zeros(2, dtype=pyst.int64)
    assert pyst.sign(b, out=out) is out and values(out) == [1, 0]


def test_comparisons():
    x = pyst.arange(0, 4)
    assert values(x >= 2) == [False, False, True, True]
    assert values(x == 1.0) == [False, True, False, False]
    with pytest.raises(TypeError, match="no order"):
        _ = pyst.array([1j]) < pyst.array([2j])
    assert values(pyst.array([1j]) == pyst.array([1j])) == [True]


def test_bitwise_and_shift_rules():
    with pytest.raises(TypeError):
        pyst.array([1.0]) & pyst.array([1.0])
    assert values(pyst.array([1], dtype=pyst.int32) << 40) == [0]
    assert values(pyst.array([-8]) >> 70) == [-1]
    with pytest.raises(ValueError, match="non-negative"):
        pyst.array([1]) << -1


def test_inplace_operators_cast_into_the_array():
    x = pyst.zeros(2, dtype=pyst.int32)
    x += 3
    assert values(x) == [3, 3] and x.dtype is pyst.int32
    with pytest.warns(pyst.warnings.CastWarning):
        x *= 1.5
    assert values(x) == [4, 4]


@given(FINITE.filter(lambda v: abs(v) < 1e300), st.integers(min_value=-5, max_value=12))
def test_round_matches_python(value, ndigits):
    out = round(pyst.array([value]), ndigits).item()
    expected = round(value, ndigits)
    assert out == expected or abs(out - expected) <= abs(expected) * 1e-15


def test_round_without_digits_ties_to_even():
    assert values(round(pyst.array([0.5, 1.5, 2.5, -0.5]))) == [0.0, 2.0, 2.0, -0.0]


@pytest.mark.parametrize(
    "name, reference",
    [
        ("exp", math.exp),
        ("log1p", math.log1p),
        ("sin", math.sin),
        ("atan", math.atan),
        ("tanh", math.tanh),
        ("cbrt", math.cbrt),
        ("floor", math.floor),
        ("trunc", math.trunc),
    ],
)
def test_real_functions_on_samples(name, reference):
    samples = [0.1, 0.7, 2.5, 10.0]
    out = values(getattr(pyst, name)(pyst.array(samples)))
    assert out == [float(reference(v)) for v in samples]


def test_domain_errors_give_nan_without_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert math.isnan(pyst.log(-1.0))
        assert math.isnan(pyst.sqrt(pyst.array([-4.0]))[0])


def test_complex_sqrt_is_exact_on_axes():
    out = values(pyst.sqrt(pyst.array([-1 + 0j, -4 - 0j, 4 + 0j, 3 + 4j])))
    assert out == [1j, -2j, 2 + 0j, 2 + 1j]
    # Subnormal arguments.
    tiny = values(pyst.sqrt(pyst.array([5e-324 + 0j, -5e-324 + 0j, 3e-320 + 4e-320j])))
    assert tiny == [cmath.sqrt(5e-324 + 0j), cmath.sqrt(-5e-324 + 0j), cmath.sqrt(3e-320 + 4e-320j)]


@given(st.complex_numbers(allow_nan=False, allow_infinity=False, max_magnitude=1e150))
def test_complex_sqrt_matches_cmath(z):
    got = pyst.sqrt(pyst.array([z])).item()
    expected = cmath.sqrt(z)
    assert abs(got - expected) <= 4 * 2.0**-52 * abs(expected)


def test_scalar_in_scalar_out():
    assert isinstance(pyst.exp(1.0), float)
    assert pyst.isnan(math.nan) is True
    assert pyst.maximum(1, 2.5) == 2.5


def test_integer_input_to_real_functions_is_float64():
    assert pyst.sqrt(pyst.arange(0, 3)).dtype is pyst.float64
    assert pyst.sqrt(pyst.zeros(1, dtype=pyst.float32)).dtype is pyst.float32


def test_maximum_nan_policies():
    a = pyst.array([1.0, math.nan, 3.0])
    assert math.isnan(values(pyst.maximum(a, 2.0))[1])
    assert values(pyst.maximum(a, 2.0, nan="omit")) == [2.0, 2.0, 3.0]
    with pytest.raises(ValueError, match='nan="raise"'):
        pyst.minimum(a, 2.0, nan="raise")
    with pytest.raises(ValueError, match="nan must be"):
        pyst.minimum(a, 2.0, nan="skip")


def test_out_argument():
    x = pyst.linspace(0, 1, 4)
    out = pyst.zeros(4)
    assert pyst.exp(x, out=out) is not None
    assert values(out) == values(pyst.exp(x))
    with pytest.raises(ValueError, match="out must have the result's shape and dtype"):
        pyst.exp(x, out=pyst.zeros(3))
    with pytest.raises(ValueError, match="out must have"):
        pyst.exp(x, out=pyst.zeros(4, dtype=pyst.float32))


def test_lists_are_rejected():
    with pytest.raises(TypeError, match="convert with pyst.array"):
        pyst.exp([1.0, 2.0])
    with pytest.raises(TypeError):
        pyst.arange(0, 3) + [1, 2, 3]


def test_complex_parts():
    z = pyst.array([3 + 4j], dtype=pyst.complex64)
    assert values(abs(z)) == [5.0] and abs(z).dtype is pyst.float32
    assert values(pyst.real(z)) == [3.0] and values(pyst.imag(z)) == [4.0]
    assert values(pyst.conj(z)) == [3 - 4j]
    assert values(pyst.angle(pyst.array([-1.0, 1.0]))) == [math.pi, 0.0]


def test_element_wise_keyword_messages():
    with pytest.raises(
        TypeError, match=r"^exp: unknown keyword argument 'ot'; did you mean 'out'\?$"
    ):
        pyst.exp(1.5, ot=None)
    with pytest.raises(
        TypeError,
        match=r"^atan2: unknown keyword argument 'c'; the arguments are 'a', 'b' and 'out'",
    ):
        pyst.atan2(1.0, 2.0, c=3)
    with pytest.raises(TypeError, match=r"^exp: takes 1 positional argument, got 2"):
        pyst.exp(1.5, None)
    with pytest.raises(TypeError, match=r"^exp: got two values for 'x'"):
        pyst.exp(1.5, x=1.5)
    with pytest.raises(TypeError, match=r"^hypot: missing argument 'b'"):
        pyst.hypot(1.0)
    assert pyst.exp(x=0.0) == 1.0
    assert pyst.atan2(a=0.0, b=1.0) == 0.0
    x = pyst.array([0.0, 1.0])
    out = pyst.zeros(2)
    assert pyst.exp(x, out=out) is out


def test_scalar_fast_paths_match_the_array_path():
    for f in (pyst.exp, pyst.sin, pyst.sqrt, pyst.log1p, pyst.tanh, pyst.cbrt):
        for v in (0.5, -0.0, 3.75, float("inf"), float("nan"), 1e-310):
            got, want = f(v), f(pyst.array([v]))[0]
            assert struct.pack("<d", got) == struct.pack("<d", want)
    for v in (0.5 + 2j, -1.5 - 0.25j, complex(float("inf"), 1.0)):
        got, want = pyst.exp(v), pyst.exp(pyst.array([v]))[0]
        assert struct.pack("<dd", got.real, got.imag) == struct.pack("<dd", want.real, want.imag)
    got, want = pyst.atan2(0.5, -2.0), pyst.atan2(pyst.array([0.5]), pyst.array([-2.0]))[0]
    assert got == want
