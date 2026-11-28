# SPDX-License-Identifier: MIT
"""Discrete Fourier and trigonometric transforms.

Every transform takes `axes=` (an int or a tuple) and `n=` (an int, or a tuple with one length
per axis, for zero padding or truncation); a 2-D FFT is `fft(x, axes=(-2, -1))`. `norm` is
"backward" (the inverse divides by N), "ortho" (both directions by sqrt(N)) or "forward".
float32 and complex64 are transformed in single precision; integer and bool input becomes
float64. Results do not depend on the thread count.
"""

from pystat import _core

_impl = _core.fft

fft = _impl.fft
ifft = _impl.ifft
rfft = _impl.rfft
irfft = _impl.irfft
dct = _impl.dct
idct = _impl.idct
dst = _impl.dst
idst = _impl.idst
fftfreq = _impl.fftfreq
rfftfreq = _impl.rfftfreq
fftshift = _impl.fftshift
ifftshift = _impl.ifftshift
next_fast_len = _impl.next_fast_len

__all__ = [
    "dct",
    "dst",
    "fft",
    "fftfreq",
    "fftshift",
    "idct",
    "idst",
    "ifft",
    "ifftshift",
    "irfft",
    "next_fast_len",
    "rfft",
    "rfftfreq",
]
