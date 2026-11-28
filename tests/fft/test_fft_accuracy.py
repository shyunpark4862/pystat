# SPDX-License-Identifier: MIT
"""pystat.fft against the error bounds of contracts/fft.toml.

Each measure is the normwise error ||y - y_ref||_2 / ||y_ref||_2 in units of ε log2(2n) of the
computation dtype. The reference is the defining sum evaluated in double-double arithmetic with
twiddles from mpmath, so it is exact to far below the float64 rounding level.
"""

import functools
import math
import pathlib
import tomllib

import mpmath
import numpy as np
import pytest

import pystat as pyst

F = pyst.fft
CONTRACT = tomllib.loads(
    (pathlib.Path(__file__).resolve().parents[2] / "contracts" / "fft.toml").read_text()
)
# Lengths: every small length, powers of 2, 3, 5 and 7, mixed radices, and primes above 61
# (Bluestein's algorithm).
SIZES = [*range(1, 34), 49, 64, 81, 100, 121, 125, 127, 128, 169, 243, 256, 343, 509, 1000, 1031]
DTYPES = [np.float64, np.float32]

_SPLIT = 134217729.0  # 2^27 + 1


def _two_sum(a, b):
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def _two_prod(a, b):
    p = a * b
    ah = _SPLIT * a
    ah = ah - (ah - a)
    al = a - ah
    bh = _SPLIT * b
    bh = bh - (bh - b)
    bl = b - bh
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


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


def _accumulate(acc, x, w_hi, w_lo):
    """acc += x w in double-double, with x a float64 vector and w = w_hi + w_lo."""
    p, e = _two_prod(x, w_hi)
    e = e + x * w_lo
    hi, lo = acc
    s, t = _two_sum(hi, p)
    t = t + lo + e
    return _two_sum(s, t)


def reference_sum(x, rows, period, weights=None, kind="exp", sign=-1):
    """y_k = sum_j weights_j x_j r(index(j, k)) for k < rows, with r(t) = exp(sign 2πi t/period)
    (kind "exp"), cos(2π t/period) or sin(2π t/period); index is given by `rows` as a callable
    (j, k array) -> integer array."""
    x = np.asarray(x, dtype=np.complex128)
    n = x.size
    if weights is not None:
        x = x * weights
    index, count = rows
    k = np.arange(count)
    c_hi, c_lo, s_hi, s_lo = _roots(period)
    zero = np.zeros(count)
    re = (zero.copy(), zero.copy())
    im = (zero.copy(), zero.copy())
    for j in range(n):
        t = np.mod(index(j, k), period)
        xr, xi = np.full(count, x[j].real), np.full(count, x[j].imag)
        if kind == "exp":
            sr, sl = sign * s_hi[t], sign * s_lo[t]
            re = _accumulate(re, xr, c_hi[t], c_lo[t])
            re = _accumulate(re, -xi, sr, sl)
            im = _accumulate(im, xr, sr, sl)
            im = _accumulate(im, xi, c_hi[t], c_lo[t])
        else:
            hi, lo = (c_hi[t], c_lo[t]) if kind == "cos" else (s_hi[t], s_lo[t])
            re = _accumulate(re, xr, hi, lo)
            im = _accumulate(im, xi, hi, lo)
    return (re[0] + re[1]) + 1j * (im[0] + im[1])


def error(y, ref, n, dtype) -> float:
    y = np.asarray(y, dtype=np.complex128)
    scale = np.linalg.norm(ref)
    if scale == 0:
        return 0.0 if np.linalg.norm(y) == 0 else math.inf
    eps = float(np.finfo(dtype).eps)
    return float(np.linalg.norm(y - ref) / scale) / (eps * math.log2(2 * n))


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
    return reference_sum(x, (lambda j, k: j * k, n), n, sign=1 if inverse else -1)


def trig_reference(x, kind, sine):
    """scipy's unnormalized DCT/DST of type `kind` (factor 2 included)."""
    n = x.size
    j = np.arange(n)
    if not sine:
        if kind == 1:
            w = np.where((j == 0) | (j == n - 1), 1.0, 2.0)
            return reference_sum(x, (lambda j, k: j * k, n), 2 * (n - 1), w, "cos")
        if kind == 2:
            return 2 * reference_sum(x, (lambda j, k: k * (2 * j + 1), n), 4 * n, None, "cos")
        if kind == 3:
            w = np.where(j == 0, 1.0, 2.0)
            return reference_sum(x, (lambda j, k: j * (2 * k + 1), n), 4 * n, w, "cos")
        return 2 * reference_sum(x, (lambda j, k: (2 * k + 1) * (2 * j + 1), n), 8 * n, None, "cos")
    if kind == 1:
        return 2 * reference_sum(x, (lambda j, k: (j + 1) * (k + 1), n), 2 * (n + 1), None, "sin")
    if kind == 2:
        return 2 * reference_sum(x, (lambda j, k: (k + 1) * (2 * j + 1), n), 4 * n, None, "sin")
    if kind == 3:
        w = np.where(j == n - 1, 1.0, 2.0)
        y = reference_sum(x, (lambda j, k: (2 * k + 1) * (j + 1), n), 4 * n, w, "sin")
        return y
    return 2 * reference_sum(x, (lambda j, k: (2 * k + 1) * (2 * j + 1), n), 8 * n, None, "sin")


def _fft_errors(inverse):
    for dtype in DTYPES:
        for complex_input in (True, False):
            for n in SIZES:
                x = inputs(n, dtype, complex_input)
                f = F.ifft if inverse else F.fft
                y = f(pyst.asarray(x)).to_numpy()
                ref = dft(x.astype(np.complex128), inverse)
                if inverse:
                    ref = ref / n
                yield error(y, ref, n, dtype)


def _rfft_errors():
    for dtype in DTYPES:
        for n in SIZES:
            x = inputs(n, dtype, False)
            y = F.rfft(pyst.asarray(x)).to_numpy()
            ref = dft(x.astype(np.complex128))[: n // 2 + 1]
            yield error(y, ref, n, dtype)


def _irfft_errors():
    for dtype in DTYPES:
        for n in SIZES:
            if n == 1:
                continue
            h = n // 2 + 1
            spectrum = inputs(h, dtype, True)
            y = F.irfft(pyst.asarray(spectrum), n=n).to_numpy()
            full = np.zeros(n, dtype=np.complex128)
            s = spectrum.astype(np.complex128)
            s[0] = s[0].real
            if n % 2 == 0:
                s[-1] = s[-1].real
            full[:h] = s
            full[h:] = np.conj(s[1 : n - h + 1][::-1])
            ref = (dft(full, inverse=True) / n).real
            yield error(y, ref, n, dtype)


def _trig_errors(sine, inverse):
    f = (F.idst if inverse else F.dst) if sine else (F.idct if inverse else F.dct)
    for dtype in DTYPES:
        for n in SIZES:
            x = inputs(n, dtype, False)
            for kind in (1, 2, 3, 4):
                if kind == 1 and not sine and n < 2:
                    continue
                y = f(pyst.asarray(x), type=kind).to_numpy()
                xd = x.astype(np.float64)
                if inverse:
                    # The inverse of type 2 is type 3 and the reverse, divided by 2 N'.
                    k2 = {2: 3, 3: 2}.get(kind, kind)
                    logical = (n + 1 if sine else n - 1) if kind == 1 else n
                    ref = trig_reference(xd, k2, sine).real / (2 * logical)
                else:
                    ref = trig_reference(xd, kind, sine).real
                yield error(y, ref, n, dtype)


MEASURES = {
    "fft": lambda: _fft_errors(False),
    "ifft": lambda: _fft_errors(True),
    "rfft": _rfft_errors,
    "irfft": _irfft_errors,
    "dct": lambda: _trig_errors(False, False),
    "idct": lambda: _trig_errors(False, True),
    "dst": lambda: _trig_errors(True, False),
    "idst": lambda: _trig_errors(True, True),
}


def measure(name) -> float:
    return max(MEASURES[name]())


@pytest.mark.parametrize("name", sorted(CONTRACT))
def test_meets_the_contract(name):
    assert measure(name) <= CONTRACT[name]["tolerance"]


if __name__ == "__main__":
    for name in MEASURES:
        print(name, measure(name))
