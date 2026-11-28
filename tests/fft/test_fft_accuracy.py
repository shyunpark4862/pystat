# SPDX-License-Identifier: MIT
"""pystat.fft against the error bounds of contracts/fft.toml.

Each transform measure is the normwise error ||y - y_ref||_2 / ||y_ref||_2 in units of
ε log2(2n) of the computation dtype, for every norm option. The reference is the defining sum
in double-double arithmetic with twiddles from mpmath, summed pairwise, so it is exact to far
below the float64 rounding level; above 8192 points it is a double-double FFT (radix 2, or
Bluestein's convolution) that agrees with the sum to about 1e-31. The scale of a norm and the
weights of the orthonormal
DCT and DST are applied in double-double too. The helpers are measured against their exact
values: correctly rounded frequencies (exact rationals), permutations and integer lengths.
"""

import functools
import math
import pathlib
import tomllib
from fractions import Fraction

import mpmath
import numpy as np
import pytest

import pystat as pyst

F = pyst.fft
CONTRACT = tomllib.loads(
    (pathlib.Path(__file__).resolve().parents[2] / "contracts" / "fft.toml").read_text()
)
# Lengths: every small length, powers of 2, 3, 5 and 7, mixed radices, primes above 61
# (Bluestein's algorithm), and longer transforms of each kind.
SIZES = [*range(1, 34), 37, 41, 43, 47, 49, 53, 59, 61, 64, 67, 81, 100, 121, 122, 125, 127, 128]
SIZES += [169, 243, 256, 343, 509, 1000, 1031]
LONG = [2048, 3375, 4096, 4199, 8191]
# Long transforms of each kind (powers of 2, 3 and 5, a mixed radix, Bluestein's algorithm with a
# Fermat prime and a prime above 10^5), measured against the reference in O(n log n).
HUGE = [59049, 65536, 65537, 78125, 100000, 100003]
HUGE_TRIG = [65536, 65537]
# Up to this length the reference is the defining sum, above it a double-double FFT.
DIRECT = 8192
DTYPES = [np.float64, np.float32]
NORMS = ["backward", "ortho", "forward"]

_SPLIT = 134217729.0  # 2^27 + 1
_BLOCK = 1 << 21  # values of one block of the reference sum


def _two_sum(a, b):
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def _split(a):
    h = _SPLIT * a
    h = h - (h - a)
    return h, a - h


def _two_prod(a, b):
    p = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _dd_mul(hi, lo, c_hi, c_lo):
    """(hi + lo) (c_hi + c_lo) in double-double."""
    p, e = _two_prod(hi, c_hi)
    e = e + (hi * c_lo + lo * c_hi)
    return _two_sum(p, e)


@functools.cache
def _roots(period: int):
    """cos and sin of 2π t / period for t < period, as double-double (hi, lo) pairs."""
    mpmath.mp.dps = 40
    c_hi, c_lo, s_hi, s_lo = (np.empty(period) for _ in range(4))
    for t in range(period):
        a = 2 * mpmath.pi * t / period
        c, s = mpmath.cos(a), mpmath.sin(a)
        c_hi[t] = float(c)
        c_lo[t] = float(c - c_hi[t])
        s_hi[t] = float(s)
        s_lo[t] = float(s - s_hi[t])
    return c_hi, c_lo, s_hi, s_lo


@functools.cache
def _constant(expression: str):
    """A constant as a double-double pair, from mpmath."""
    mpmath.mp.dps = 40
    v = mpmath.mpf(eval(expression, {"sqrt": mpmath.sqrt, "mpf": mpmath.mpf}))  # noqa: S307
    hi = float(v)
    return hi, float(v - hi)


def _sum_rows(hi, lo):
    """Pairwise double-double sum over axis 0."""
    while hi.shape[0] > 1:
        if hi.shape[0] % 2:
            hi = np.vstack([hi, np.zeros_like(hi[:1])])
            lo = np.vstack([lo, np.zeros_like(lo[:1])])
        s, e = _two_sum(hi[0::2], hi[1::2])
        e = e + lo[0::2] + lo[1::2]
        hi, lo = _two_sum(s, e)
    return hi[0], lo[0]


def _J(j):
    return j


def _K(k):
    return k


def _ODD(j):
    return 2 * j + 1


def _NEXT(j):
    return j + 1


def reference_sum(x, p, q, count, period, kind="exp", sign=-1, weights=None):
    """y_k = sum_j w_j x_j r(p(j) q(k)) for k < count as double-double pairs (re_hi, re_lo,
    im_hi, im_lo), with r(t) = exp(sign 2πi t/period) (kind "exp"), cos(2π t/period) or
    sin(2π t/period). The weights w_j are (hi, lo) pairs or None; x is exact in float64. Long
    inputs go through `fast_reference_sum`."""
    x = np.asarray(x, dtype=np.complex128)
    n = x.size
    if n > DIRECT:
        return fast_reference_sum(x, p, q, count, period, kind, sign, weights)

    def index(j, k):
        return p(j) * q(k)

    j = np.arange(n)
    # Each term is a value in float64: a weight splits x_j w_j exactly into two terms.
    terms_j, terms_r, terms_i = j, x.real, x.imag
    if weights is not None:
        w_hi, w_lo = weights
        rh, rl = _two_prod(x.real, w_hi)
        ih, il = _two_prod(x.imag, w_hi)
        extra = (rl != 0) | (il != 0) | (w_lo != 0)
        terms_j = np.concatenate([j, j[extra], j[extra]])
        terms_r = np.concatenate([rh, rl[extra], (x.real * w_lo)[extra]])
        terms_i = np.concatenate([ih, il[extra], (x.imag * w_lo)[extra]])
    c_hi, c_lo, s_hi, s_lo = _roots(period)
    out = [np.empty(count) for _ in range(4)]
    step = max(1, _BLOCK // max(1, terms_j.size))
    for k0 in range(0, count, step):
        k = np.arange(k0, min(count, k0 + step))
        t = np.mod(index(terms_j[:, None], k[None, :]), period)
        xr = terms_r[:, None]
        xi = terms_i[:, None]
        if kind == "exp":
            ch, cl, sh, sl = c_hi[t], c_lo[t], sign * s_hi[t], sign * s_lo[t]
            parts_re = [(xr, ch, cl), (-xi, sh, sl)]
            parts_im = [(xr, sh, sl), (xi, ch, cl)]
        else:
            h, lo = (c_hi[t], c_lo[t]) if kind == "cos" else (s_hi[t], s_lo[t])
            parts_re = [(xr, h, lo)]
            parts_im = [(xi, h, lo)]
        for slot, parts in ((0, parts_re), (2, parts_im)):
            his, los = [], []
            for v, h, lo in parts:
                prod, e = _two_prod(np.broadcast_to(v, h.shape), h)
                his.append(prod)
                los.append(e + v * lo)
            hi, lo = _sum_rows(np.vstack(his), np.vstack(los))
            out[slot][k] = hi
            out[slot + 1][k] = lo
    return tuple(out)


# --- reference in O(n log n): double-double FFT ----------------------------------------------


def _dd_add(a, b):
    """(hi, lo) + (hi, lo)."""
    s, e = _two_sum(a[0], b[0])
    return _two_sum(s, e + (a[1] + b[1]))


def _dd_neg(a):
    return -a[0], -a[1]


def _cdd_add(a, b):
    return (*_dd_add(a[:2], b[:2]), *_dd_add(a[2:], b[2:]))


def _cdd_sub(a, b):
    return _cdd_add(a, (*_dd_neg(a=b[:2]), *_dd_neg(a=b[2:])))


def _cdd_mul(a, b):
    """Complex double-double product: a and b are (re_hi, re_lo, im_hi, im_lo)."""
    rr = _dd_mul(a[0], a[1], b[0], b[1])
    ii = _dd_mul(a[2], a[3], b[2], b[3])
    ri = _dd_mul(a[0], a[1], b[2], b[3])
    ir = _dd_mul(a[2], a[3], b[0], b[1])
    return (*_dd_add(rr, _dd_neg(ii)), *_dd_add(ri, ir))


def _cdd_conj(a):
    return a[0], a[1], -a[2], -a[3]


@functools.cache
def _root_table(period: int):
    """exp(-2πi t/period) for t < period as complex double-double, from two mpmath tables of
    about sqrt(period) entries joined by one double-double product (error near 2^-104)."""
    block = 1 << max(1, (period.bit_length() + 1) // 2)
    coarse = _roots_of(period, range(0, period, block))
    fine = _roots_of(period, range(block))
    t = np.arange(period)
    a = tuple(v[t // block] for v in coarse)
    b = tuple(v[t % block] for v in fine)
    return _cdd_mul(a, b)


def _roots_of(period, ts):
    mpmath.mp.dps = 40
    out = [[], [], [], []]
    for t in ts:
        angle = -2 * mpmath.pi * t / period
        c, s = mpmath.cos(angle), mpmath.sin(angle)
        for slot, v in ((0, c), (2, s)):
            hi = float(v)
            out[slot].append(hi)
            out[slot + 1].append(float(v - hi))
    return tuple(np.array(v) for v in out)


def _fft_pow2(x):
    """Forward DFT of a complex double-double vector whose length is a power of two (radix 2,
    decimation in time on columns)."""
    n = x[0].size
    roots = _root_table(n)
    cur = tuple(v.reshape(1, n) for v in x)
    while cur[0].shape[0] < n:
        rows, cols = cur[0].shape
        even = tuple(v[:, : cols // 2] for v in cur)
        odd = tuple(v[:, cols // 2 :] for v in cur)
        step = n // (2 * rows)
        w = tuple(r[np.arange(rows) * step][:, None] for r in roots)
        w = tuple(np.broadcast_to(v, odd[0].shape) for v in w)
        t = _cdd_mul(w, odd)
        top, bottom = _cdd_add(even, t), _cdd_sub(even, t)
        cur = tuple(np.vstack([a, b]) for a, b in zip(top, bottom, strict=True))
    return tuple(v.ravel() for v in cur)


def fast_dft(x):
    """Forward DFT of a complex double-double vector of any length: radix 2 for powers of two,
    Bluestein's chirp convolution otherwise (the chirp exact as exp(-2πi (t² mod 2n)/(2n)))."""
    n = x[0].size
    if n & (n - 1) == 0:
        return _fft_pow2(x)
    m = 1 << (2 * n - 1).bit_length()
    k = np.arange(n)
    chirp = tuple(v[(k * k) % (2 * n)] for v in _root_table(2 * n))
    a = tuple(np.concatenate([v, np.zeros(m - n)]) for v in _cdd_mul(x, chirp))
    conj = _cdd_conj(chirp)
    b = tuple(np.concatenate([v, np.zeros(m - 2 * n + 1), v[1:][::-1]]) for v in conj)
    product = _cdd_mul(_fft_pow2(a), _fft_pow2(b))
    # The inverse transform of length m is conj(fft(conj(.))) / m, and 1/m is exact.
    conv = _cdd_conj(_fft_pow2(_cdd_conj(product)))
    conv = tuple(v[:n] / m for v in conv)
    return _cdd_mul(conv, chirp)


def fast_reference_sum(x, p, q, count, period, kind, sign, weights):
    """reference_sum by one double-double DFT of length `period`: the terms w_j x_j are placed at
    p(j) mod period and the result is read at q(k) mod period."""
    x = np.asarray(x, dtype=np.complex128)
    n = x.size
    j = np.arange(n)
    if weights is None:
        terms = (x.real, np.zeros(n), x.imag, np.zeros(n))
    else:
        w_hi, w_lo = weights
        zeros = np.zeros(n)
        terms = _cdd_mul((x.real, zeros, x.imag, zeros), (w_hi, w_lo, zeros, zeros))
    # The positions p(j) mod period are distinct for every transform measured here.
    position = np.mod(p(j), period)
    assert np.unique(position).size == n
    placed = [np.zeros(period) for _ in range(4)]
    for slot in range(4):
        placed[slot][position] = terms[slot]
    at = np.mod(q(np.arange(count)), period)
    zeros = np.zeros(period)
    if kind == "exp":
        v = tuple(placed)
        y = _cdd_conj(fast_dft(_cdd_conj(v))) if sign > 0 else fast_dft(v)
        return tuple(c[at] for c in y)
    # cos(2π t/P) is the real part of exp(-2πi t/P) and sin(2π t/P) the negated imaginary part;
    # the real and imaginary parts of the input are transformed separately.
    re_x = tuple(c[at] for c in fast_dft((placed[0], placed[1], zeros, zeros)))
    im_x = tuple(c[at] for c in fast_dft((placed[2], placed[3], zeros, zeros)))
    if kind == "cos":
        return re_x[0], re_x[1], im_x[0], im_x[1]
    return -re_x[2], -re_x[3], -im_x[2], -im_x[3]


def scaled(ref, constant):
    """The reference times a constant given as an mpmath expression."""
    c_hi, c_lo = _constant(constant)
    rh, rl = _dd_mul(ref[0], ref[1], c_hi, c_lo)
    ih, il = _dd_mul(ref[2], ref[3], c_hi, c_lo)
    return rh, rl, ih, il


def error(y, ref, n, dtype) -> float:
    """||y - ref|| / ||ref|| in units of ε log2(2n), with the difference formed in
    double-double so that the reference is not rounded first."""
    y = np.asarray(y, dtype=np.complex128)
    re_hi, re_lo, im_hi, im_lo = ref
    dr = (y.real - re_hi) - re_lo
    di = (y.imag - im_hi) - im_lo
    scale = math.hypot(np.linalg.norm(re_hi), np.linalg.norm(im_hi))
    diff = math.hypot(np.linalg.norm(dr), np.linalg.norm(di))
    if scale == 0:
        return 0.0 if diff == 0 else math.inf
    eps = float(np.finfo(dtype).eps)
    return diff / scale / (eps * math.log2(2 * n))


def inputs(n, dtype, complex_input):
    rng = np.random.default_rng(1000 + n)
    x = rng.standard_normal(n)
    if complex_input:
        x = x + 1j * rng.standard_normal(n)
    if dtype == np.float32:
        x = x.astype(np.complex64 if complex_input else np.float32)
    return x


def dft(x, inverse=False):
    n = x.size
    return reference_sum(x, _J, _K, n, n, sign=1 if inverse else -1)


def norm_constant(norm, n, inverse):
    """The factor of a transform of length n under `norm`, as an mpmath expression."""
    if norm == "ortho":
        return f"1 / sqrt(mpf({n}))"
    if (norm == "backward") == inverse:
        return f"1 / mpf({n})"
    return "mpf(1)"


def _fft_errors(inverse, sizes):
    for dtype in DTYPES:
        for complex_input in (True, False):
            for n in sizes:
                x = inputs(n, dtype, complex_input)
                ref = dft(x.astype(np.complex128), inverse)
                f = F.ifft if inverse else F.fft
                for norm in NORMS:
                    y = f(pyst.asarray(x), norm=norm).to_numpy()
                    yield error(y, scaled(ref, norm_constant(norm, n, inverse)), n, dtype)


def _rfft_errors(sizes):
    for dtype in DTYPES:
        for n in sizes:
            x = inputs(n, dtype, False)
            ref = reference_sum(x.astype(np.complex128), _J, _K, n // 2 + 1, n)
            for norm in NORMS:
                y = F.rfft(pyst.asarray(x), norm=norm).to_numpy()
                yield error(y, scaled(ref, norm_constant(norm, n, False)), n, dtype)


def _irfft_errors(sizes):
    for dtype in DTYPES:
        for n in sizes:
            if n == 1:
                continue
            h = n // 2 + 1
            spectrum = inputs(h, dtype, True)
            full = np.zeros(n, dtype=np.complex128)
            s = spectrum.astype(np.complex128)
            s[0] = s[0].real
            if n % 2 == 0:
                s[-1] = s[-1].real
            full[:h] = s
            full[h:] = np.conj(s[1 : n - h + 1][::-1])
            ref = dft(full, inverse=True)
            ref = (ref[0], ref[1], np.zeros(n), np.zeros(n))
            for norm in NORMS:
                y = F.irfft(pyst.asarray(spectrum), n=n, norm=norm).to_numpy()
                yield error(y, scaled(ref, norm_constant(norm, n, True)), n, dtype)


def _ends(sine, kind, n):
    """The weighted entries of the orthonormal matrix of a transform: input indices multiplied
    by √2 and output indices divided by √2."""
    if not sine:
        return {1: ([0, n - 1], [0, n - 1]), 2: ([], [0]), 3: ([0], []), 4: ([], [])}[kind]
    return {1: ([], []), 2: ([], [n - 1]), 3: ([n - 1], []), 4: ([], [])}[kind]


@functools.cache
def _trig_sum(n, kind, sine, dtype, ortho):
    """scipy's unnormalized DCT/DST of type `kind` (factor 2 included) of inputs(n, dtype), with
    the input weights of the orthonormal matrix when `ortho`."""
    x = inputs(n, dtype, False).astype(np.float64)
    j = np.arange(n)

    def weighted(base):
        hi, lo = np.array(base[0], dtype=float), np.array(base[1], dtype=float)
        if ortho:
            r_hi, r_lo = _constant("sqrt(mpf(2))")
            for i in _ends(sine, kind, n)[0]:
                hi[i], lo[i] = _dd_mul(hi[i], lo[i], r_hi, r_lo)
        return hi, lo

    if not sine:
        if kind == 1:
            w = weighted((np.where((j == 0) | (j == n - 1), 1.0, 2.0), np.zeros(n)))
            return reference_sum(x, _J, _K, n, 2 * (n - 1), "cos", weights=w)
        if kind == 2:
            w = weighted((np.full(n, 2.0), np.zeros(n)))
            return reference_sum(x, _ODD, _K, n, 4 * n, "cos", weights=w)
        if kind == 3:
            w = weighted((np.where(j == 0, 1.0, 2.0), np.zeros(n)))
            return reference_sum(x, _J, _ODD, n, 4 * n, "cos", weights=w)
        w = weighted((np.full(n, 2.0), np.zeros(n)))
        return reference_sum(x, _ODD, _ODD, n, 8 * n, "cos", weights=w)
    if kind == 1:
        w = weighted((np.full(n, 2.0), np.zeros(n)))
        return reference_sum(x, _NEXT, _NEXT, n, 2 * (n + 1), "sin", weights=w)
    if kind == 2:
        w = weighted((np.full(n, 2.0), np.zeros(n)))
        return reference_sum(x, _ODD, _NEXT, n, 4 * n, "sin", weights=w)
    if kind == 3:
        w = weighted((np.where(j == n - 1, 1.0, 2.0), np.zeros(n)))
        return reference_sum(x, _NEXT, _ODD, n, 4 * n, "sin", weights=w)
    w = weighted((np.full(n, 2.0), np.zeros(n)))
    return reference_sum(x, _ODD, _ODD, n, 8 * n, "sin", weights=w)


def trig_reference(n, kind, sine, dtype, norm, inverse):
    """The reference of dct/dst (or the inverses) of type `kind` under `norm`."""
    k2 = {2: 3, 3: 2}.get(kind, kind) if inverse else kind
    ortho = norm == "ortho"
    ref = _trig_sum(n, k2, sine, dtype, ortho)
    logical = (n + 1 if sine else n - 1) if kind == 1 else n
    if ortho:
        ref = scaled(ref, f"1 / sqrt(mpf({2 * logical}))")
        r_hi, r_lo = _constant("1 / sqrt(mpf(2))")
        hi, lo = ref[0].copy(), ref[1].copy()
        for i in _ends(sine, k2, n)[1]:
            hi[i], lo[i] = _dd_mul(hi[i], lo[i], r_hi, r_lo)
        return hi, lo, ref[2], ref[3]
    if (norm == "backward") == inverse:
        return scaled(ref, f"1 / mpf({2 * logical})")
    return ref


def _trig_errors(sine, inverse, sizes):
    f = (F.idst if inverse else F.dst) if sine else (F.idct if inverse else F.dct)
    for dtype in DTYPES:
        for n in sizes:
            x = inputs(n, dtype, False)
            for kind in (1, 2, 3, 4):
                if kind == 1 and not sine and n < 2:
                    continue
                for norm in NORMS:
                    y = f(pyst.asarray(x), type=kind, norm=norm).to_numpy()
                    yield error(y, trig_reference(n, kind, sine, dtype, norm, inverse), n, dtype)


def _frequency_errors(real):
    """0 when every value is the correctly rounded k / (n spacing), else the largest error in
    ULP of the exact value."""
    f = F.rfft_frequencies if real else F.fft_frequencies
    rng = np.random.default_rng(5)
    spacings = [1.0, 0.1, 0.25, 1 / 3, 3.0, *10.0 ** rng.uniform(-30, 30, 20)]
    for n in [1, 2, 3, 7, 10, 99, 1000, 1001, 4096, 12345]:
        for spacing in spacings:
            for dtype in ("float64", "float32"):
                y = f(n, spacing=float(spacing), dtype=dtype).to_numpy()
                count = n // 2 + 1 if real else n
                worst = 0.0
                for k in range(count):
                    j = k if real or k < (n - 1) // 2 + 1 else k - n
                    exact = Fraction(j) / (Fraction(n) * Fraction(float(spacing)))
                    want = _round(exact, dtype)
                    if y[k] != want:
                        ulp = np.spacing(np.abs(np.array(want, dtype=dtype)))
                        worst = max(worst, abs(float(Fraction(float(y[k])) - exact)) / ulp)
                yield worst


def _round(exact: Fraction, dtype: str) -> float:
    """exact rounded to the nearest value of dtype, ties to even."""
    if dtype == "float64":
        return float(exact)
    f = np.float32(float(exact))
    candidates = [np.nextafter(f, np.float32(-np.inf)), f, np.nextafter(f, np.float32(np.inf))]

    def key(c):
        return abs(Fraction(float(c)) - exact), int(np.float32(c).view(np.uint32)) & 1

    return float(min(candidates, key=key))


def _shift_errors(inverse):
    f = F.ifft_shift if inverse else F.fft_shift
    for shape in [(1,), (2,), (7,), (8,), (3, 4, 5), (6, 1, 9)]:
        x = np.arange(math.prod(shape), dtype=float).reshape(shape)
        for axis in [-1, 0, tuple(range(len(shape)))]:
            want = np.fft.ifftshift(x, axes=axis) if inverse else np.fft.fftshift(x, axes=axis)
            yield 0.0 if np.array_equal(f(pyst.asarray(x), axis=axis).to_numpy(), want) else 1.0


def _next_fast_len_errors():
    def smooth(m, real):
        if real and m % 2:
            return False
        for p in (2, 3, 5, 7):
            while m % p == 0:
                m //= p
        return m == 1

    for n in range(1, 3000):
        for real in (False, True):
            want = n
            while n > 1 and not smooth(want, real):
                want += 1
            yield 0.0 if F.next_fast_len(n, real=real) == want else 1.0


MEASURES = {
    "fft": lambda sizes: _fft_errors(False, sizes),
    "ifft": lambda sizes: _fft_errors(True, sizes),
    "rfft": _rfft_errors,
    "irfft": _irfft_errors,
    "dct": lambda sizes: _trig_errors(False, False, sizes),
    "idct": lambda sizes: _trig_errors(False, True, sizes),
    "dst": lambda sizes: _trig_errors(True, False, sizes),
    "idst": lambda sizes: _trig_errors(True, True, sizes),
    "fft_frequencies": lambda sizes: _frequency_errors(False),
    "rfft_frequencies": lambda sizes: _frequency_errors(True),
    "fft_shift": lambda sizes: _shift_errors(False),
    "ifft_shift": lambda sizes: _shift_errors(True),
    "next_fast_len": lambda sizes: _next_fast_len_errors(),
}
EXACT = {"fft_frequencies", "rfft_frequencies", "fft_shift", "ifft_shift", "next_fast_len"}


def measure(name, sizes=SIZES) -> float:
    return max(MEASURES[name](sizes))


@pytest.mark.parametrize("name", sorted(CONTRACT))
def test_meets_the_contract(name):
    assert measure(name) <= CONTRACT[name]["tolerance"]


@pytest.mark.deep
@pytest.mark.parametrize("name", sorted(set(CONTRACT) - EXACT))
def test_long_transforms_meet_the_contract(name):
    assert measure(name, LONG) <= CONTRACT[name]["tolerance"]


@pytest.mark.deep
@pytest.mark.parametrize("name", sorted(set(CONTRACT) - EXACT))
def test_huge_transforms_meet_the_contract(name):
    # A trigonometric transform of length n is a DFT of length up to 8n in the reference.
    sizes = HUGE if name in ("fft", "ifft", "rfft", "irfft") else HUGE_TRIG
    assert measure(name, sizes) <= CONTRACT[name]["tolerance"]


if __name__ == "__main__":
    for name in MEASURES:
        print(name, measure(name), "" if name in EXACT else measure(name, LONG))
