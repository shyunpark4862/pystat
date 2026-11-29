# SPDX-License-Identifier: MIT
"""Benchmarks of pystat.fft.

The comparators are scipy.fft (pocketfft in C++, with `workers` set to the condition's thread
count, its fastest mode) and numpy.fft (pocketfft in C, single-threaded), the two widely used FFT
libraries. Multi-dimensional transforms use pystat's tuple `axis`.
"""

import numpy as np
import scipy.fft as sf
from benchkit import Case, own, threads

import pystat as pyst

T = pyst.fft
POWERS = [16, 1024, 2**16, 2**20]
SCIPY = "scipy.fft with workers matched to the condition, the fastest widely used FFT"
NUMPY = "numpy.fft, the most widely used FFT interface"
REASONS = {"scipy": SCIPY, "numpy": NUMPY}


def _rng():
    return np.random.default_rng(19)


def _complex(dtype="complex128", shape=None):
    def setup(n):
        g = _rng()
        s = shape(n) if shape else n
        a = (g.standard_normal(s) + 1j * g.standard_normal(s)).astype(dtype)
        return a, own(a)

    return setup


def _real(dtype="float64", shape=None):
    def setup(n):
        s = shape(n) if shape else n
        a = _rng().standard_normal(s).astype(dtype)
        return a, own(a)

    return setup


def _half_spectrum(n):
    x = _rng().standard_normal(n)
    a = np.fft.rfft(x)
    return a, own(a), n


def _case(name, sizes, setup, ours, scipy, numpy=None):
    impls = {"pystat": ours, "scipy": scipy}
    if numpy is not None:
        impls["numpy"] = numpy
    return Case(name=name, sizes=sizes, setup=setup, impls=impls, reasons=REASONS)


def _one_dimensional_cases():
    w = threads()
    return [
        _case(
            "fft complex128",
            POWERS,
            _complex(),
            lambda d: lambda: T.fft(d[1]),
            lambda d: lambda: sf.fft(d[0], workers=w),
            lambda d: lambda: np.fft.fft(d[0]),
        ),
        _case(
            "fft complex128 composite",
            [12, 1000, 3**10, 10**6],
            _complex(),
            lambda d: lambda: T.fft(d[1]),
            lambda d: lambda: sf.fft(d[0], workers=w),
            lambda d: lambda: np.fft.fft(d[0]),
        ),
        _case(
            "fft complex128 prime",
            [17, 1009, 65537, 1000003],
            _complex(),
            lambda d: lambda: T.fft(d[1]),
            lambda d: lambda: sf.fft(d[0], workers=w),
            lambda d: lambda: np.fft.fft(d[0]),
        ),
        _case(
            "fft complex64",
            POWERS,
            _complex("complex64"),
            lambda d: lambda: T.fft(d[1]),
            lambda d: lambda: sf.fft(d[0], workers=w),
            lambda d: lambda: np.fft.fft(d[0]),
        ),
        _case(
            "ifft complex128",
            POWERS,
            _complex(),
            lambda d: lambda: T.ifft(d[1]),
            lambda d: lambda: sf.ifft(d[0], workers=w),
            lambda d: lambda: np.fft.ifft(d[0]),
        ),
        _case(
            "rfft float64",
            POWERS,
            _real(),
            lambda d: lambda: T.rfft(d[1]),
            lambda d: lambda: sf.rfft(d[0], workers=w),
            lambda d: lambda: np.fft.rfft(d[0]),
        ),
        _case(
            "rfft float32",
            POWERS,
            _real("float32"),
            lambda d: lambda: T.rfft(d[1]),
            lambda d: lambda: sf.rfft(d[0], workers=w),
            lambda d: lambda: np.fft.rfft(d[0]),
        ),
        _case(
            "irfft float64",
            POWERS,
            _half_spectrum,
            lambda d: lambda: T.irfft(d[1], n=d[2]),
            lambda d: lambda: sf.irfft(d[0], n=d[2], workers=w),
            lambda d: lambda: np.fft.irfft(d[0], n=d[2]),
        ),
        _case(
            "fft of real input",
            POWERS,
            _real(),
            lambda d: lambda: T.fft(d[1]),
            lambda d: lambda: sf.fft(d[0], workers=w),
            lambda d: lambda: np.fft.fft(d[0]),
        ),
    ]


LONG = [2**16, 2**20, 2**22]


def _long_cases():
    # One long row: the transform itself has to run in parallel at the default thread count.
    w = threads()
    return [
        _case(
            "fft complex128 long",
            LONG,
            _complex(),
            lambda d: lambda: T.fft(d[1]),
            lambda d: lambda: sf.fft(d[0], workers=w),
            lambda d: lambda: np.fft.fft(d[0]),
        ),
        _case(
            "ifft complex128 long",
            LONG,
            _complex(),
            lambda d: lambda: T.ifft(d[1]),
            lambda d: lambda: sf.ifft(d[0], workers=w),
            lambda d: lambda: np.fft.ifft(d[0]),
        ),
        _case(
            "rfft float64 long",
            LONG,
            _real(),
            lambda d: lambda: T.rfft(d[1]),
            lambda d: lambda: sf.rfft(d[0], workers=w),
            lambda d: lambda: np.fft.rfft(d[0]),
        ),
    ]


def _trigonometric_cases():
    w = threads()
    result = []
    for kind in ("dct", "dst"):
        for t in (1, 2, 3, 4):
            ours = getattr(T, kind)
            theirs = getattr(sf, kind)
            sizes = [17, 1025, 2**16 + 1, 2**20 + 1] if t == 1 else POWERS
            result.append(
                Case(
                    name=f"{kind} type {t}",
                    sizes=sizes,
                    setup=_real(),
                    impls={
                        "pystat": lambda d, f=ours, t=t: lambda: f(d[1], type=t),
                        "scipy": lambda d, f=theirs, t=t: lambda: f(d[0], type=t, workers=w),
                    },
                    reasons={"scipy": SCIPY + "; NumPy has no DCT or DST"},
                )
            )
    result.append(
        Case(
            name="idct type 2",
            sizes=POWERS,
            setup=_real(),
            impls={
                "pystat": lambda d: lambda: T.idct(d[1]),
                "scipy": lambda d: lambda: sf.idct(d[0], workers=w),
            },
            reasons={"scipy": SCIPY + "; NumPy has no DCT or DST"},
        )
    )
    result.append(
        Case(
            name="dct type 2 float32",
            sizes=POWERS,
            setup=_real("float32"),
            impls={
                "pystat": lambda d: lambda: T.dct(d[1]),
                "scipy": lambda d: lambda: sf.dct(d[0], workers=w),
            },
            reasons={"scipy": SCIPY + "; NumPy has no DCT or DST"},
        )
    )
    return result


def _square(n):
    return (n, n)


def _rows(n):
    return (n, 1024)


SIDES = [16, 128, 1024, 2048]
ROWS = [4, 64, 1024, 8192]


def _multi_dimensional_cases():
    w = threads()
    return [
        _case(
            "fft complex128 rows",
            ROWS,
            _complex(shape=_rows),
            lambda d: lambda: T.fft(d[1]),
            lambda d: lambda: sf.fft(d[0], workers=w),
            lambda d: lambda: np.fft.fft(d[0]),
        ),
        _case(
            "fft complex128 axis 0",
            ROWS,
            _complex(shape=_rows),
            lambda d: lambda: T.fft(d[1], axis=0),
            lambda d: lambda: sf.fft(d[0], axis=0, workers=w),
            lambda d: lambda: np.fft.fft(d[0], axis=0),
        ),
        _case(
            "rfft float64 axis 0",
            ROWS,
            _real(shape=_rows),
            lambda d: lambda: T.rfft(d[1], axis=0),
            lambda d: lambda: sf.rfft(d[0], axis=0, workers=w),
            lambda d: lambda: np.fft.rfft(d[0], axis=0),
        ),
        Case(
            name="dct type 2 axis 0",
            sizes=ROWS,
            setup=_real(shape=_rows),
            impls={
                "pystat": lambda d: lambda: T.dct(d[1], axis=0),
                "scipy": lambda d: lambda: sf.dct(d[0], axis=0, workers=w),
            },
            reasons={"scipy": SCIPY + "; NumPy has no DCT or DST"},
        ),
        _case(
            "fft complex128 2-D",
            SIDES,
            _complex(shape=_square),
            lambda d: lambda: T.fft(d[1], axis=(0, 1)),
            lambda d: lambda: sf.fft2(d[0], workers=w),
            lambda d: lambda: np.fft.fft2(d[0]),
        ),
        _case(
            "fft complex128 2-D odd",
            [15, 125, 1000, 1500],
            _complex(shape=_square),
            lambda d: lambda: T.fft(d[1], axis=(0, 1)),
            lambda d: lambda: sf.fft2(d[0], workers=w),
            lambda d: lambda: np.fft.fft2(d[0]),
        ),
        _case(
            "rfft float64 2-D",
            SIDES,
            _real(shape=_square),
            lambda d: lambda: T.rfft(d[1], axis=(0, 1)),
            lambda d: lambda: sf.rfft2(d[0], workers=w),
            lambda d: lambda: np.fft.rfft2(d[0]),
        ),
        _case(
            "fft complex128 3-D",
            [8, 32, 128, 256],
            _complex(shape=lambda n: (n, n, n)),
            lambda d: lambda: T.fft(d[1], axis=(0, 1, 2)),
            lambda d: lambda: sf.fftn(d[0], workers=w),
            lambda d: lambda: np.fft.fftn(d[0]),
        ),
        _case(
            "fft_shift 2-D",
            SIDES,
            _complex(shape=_square),
            lambda d: lambda: T.fft_shift(d[1], axis=(0, 1)),
            lambda d: lambda: sf.fftshift(d[0]),
            lambda d: lambda: np.fft.fftshift(d[0]),
        ),
    ]


def cases() -> list[Case]:
    return (
        _one_dimensional_cases()
        + _long_cases()
        + _trigonometric_cases()
        + _multi_dimensional_cases()
    )
