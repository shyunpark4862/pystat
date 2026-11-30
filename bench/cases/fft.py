# SPDX-License-Identifier: MIT
"""Benchmarks of pystat.fft.

The comparators are scipy.fft (pocketfft in C++, with `workers` set to the condition's thread
count, its fastest mode) and numpy.fft (pocketfft in C, single-threaded), the two widely used FFT
libraries. Multi-dimensional transforms use pystat's tuple `axis`.
"""

import numpy as np
import scipy.fft as sf
from benchkit import Case, own, same_shape_and_dtype, threads

import pystat as pyst

T = pyst.fft
POWERS = [16, 1024, 2**16, 2**20, 2**23]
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
    for kind in ("dct", "dst", "idct", "idst"):
        for t in (1, 2, 3, 4):
            ours = getattr(T, kind)
            theirs = getattr(sf, kind)
            sizes = [17, 1025, 2**16 + 1, 2**20 + 1, 2**23 + 1] if t == 1 else POWERS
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
# Up to 8192 rows of 1024: 2**23 elements.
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
        _case(
            "ifft_shift 2-D",
            SIDES,
            _complex(shape=_square),
            lambda d: lambda: T.ifft_shift(d[1], axis=(0, 1)),
            lambda d: lambda: sf.ifftshift(d[0]),
            lambda d: lambda: np.fft.ifftshift(d[0]),
        ),
        _case(
            "irfft float64 2-D",
            SIDES,
            _half_spectrum_2d,
            lambda d: lambda: T.irfft(d[1], axis=(0, 1)),
            lambda d: lambda: sf.irfft2(d[0], workers=w),
            lambda d: lambda: np.fft.irfft2(d[0]),
        ),
    ]


def _half_spectrum_2d(n):
    a = np.fft.rfft2(_rng().standard_normal((n, n)))
    return a, own(a)


# Lengths whose prime factors are neither small nor a single large prime.
MEDIUM_PRIMES = [437, 10403, 87381, 1398101]  # 19*23, 101*103, 3^2*7*19*73, 23*89*683
PADDED = [2**10, 2**14, 2**17, 2**20]
FREQUENCIES = [10, 10**3, 10**4, 10**5, 10**6, 10**7]
# Inputs to next_fast_len that are not 11-smooth, so that both sides search.
LENGTHS = [13, 1001, 100003, 10000019]
# scipy.fft.next_fast_len caches its results; the function it wraps does the search every call,
# as pystat's does.
_GOOD_SIZE = sf.next_fast_len.__wrapped__
NEXT_FAST_LEN = (
    "scipy.fft.next_fast_len without its result cache, so that both sides search on every call;"
    " it searches 11-smooth"
    " lengths and pystat 7-smooth ones, which agree at these inputs"
)
NEXT_FAST_LEN_REAL = (
    "scipy.fft.next_fast_len without its result cache; with real=True it searches"
    " 5-smooth lengths and pystat 7-smooth ones, so the results differ (1024 and 1008 for 1001)"
    " while the searches cost about the same"
)
FREQUENCIES_REASON = "NumPy's fftfreq and rfftfreq, the most widely used functions"


def _strided(n):
    a, _ = _complex()(2 * n)
    return a[::2], own(a)[::2]


def _transposed(n):
    a, o = _complex(shape=lambda n: (1024, n))(n)
    return a.T, o.T


def _padded(numerator, denominator):
    def setup(m):
        a, o = _complex()(m)
        return a, o, m * numerator // denominator

    return setup


def _other_cases():
    w = threads()
    return [
        _case(
            "fft complex128 padded to 2m",
            PADDED,
            _padded(2, 1),
            lambda d: lambda: T.fft(d[1], n=d[2]),
            lambda d: lambda: sf.fft(d[0], n=d[2], workers=w),
            lambda d: lambda: np.fft.fft(d[0], n=d[2]),
        ),
        _case(
            "fft complex128 padded to 4m/3",
            PADDED,
            _padded(4, 3),
            lambda d: lambda: T.fft(d[1], n=d[2]),
            lambda d: lambda: sf.fft(d[0], n=d[2], workers=w),
            lambda d: lambda: np.fft.fft(d[0], n=d[2]),
        ),
        _case(
            "fft complex128 medium primes",
            MEDIUM_PRIMES,
            _complex(),
            lambda d: lambda: T.fft(d[1]),
            lambda d: lambda: sf.fft(d[0], workers=w),
            lambda d: lambda: np.fft.fft(d[0]),
        ),
        _case(
            "fft complex128 rows of 16",
            [16, 1024, 2**16, 2**19],
            _complex(shape=lambda n: (n, 16)),
            lambda d: lambda: T.fft(d[1]),
            lambda d: lambda: sf.fft(d[0], workers=w),
            lambda d: lambda: np.fft.fft(d[0]),
        ),
        _case(
            "rfft float64 rows of 64",
            [16, 1024, 2**14, 2**17],
            _real(shape=lambda n: (n, 64)),
            lambda d: lambda: T.rfft(d[1]),
            lambda d: lambda: sf.rfft(d[0], workers=w),
            lambda d: lambda: np.fft.rfft(d[0]),
        ),
        _case(
            "fft complex128 transposed",
            ROWS,
            _transposed,
            lambda d: lambda: T.fft(d[1]),
            lambda d: lambda: sf.fft(d[0], workers=w),
            lambda d: lambda: np.fft.fft(d[0]),
        ),
        _case(
            "fft complex128 strided",
            POWERS,
            _strided,
            lambda d: lambda: T.fft(d[1]),
            lambda d: lambda: sf.fft(d[0], workers=w),
            lambda d: lambda: np.fft.fft(d[0]),
        ),
        _case(
            "fft complex128 ortho",
            POWERS,
            _complex(),
            lambda d: lambda: T.fft(d[1], norm="ortho"),
            lambda d: lambda: sf.fft(d[0], norm="ortho", workers=w),
            lambda d: lambda: np.fft.fft(d[0], norm="ortho"),
        ),
        _case(
            "rfft float64 ortho",
            POWERS,
            _real(),
            lambda d: lambda: T.rfft(d[1], norm="ortho"),
            lambda d: lambda: sf.rfft(d[0], norm="ortho", workers=w),
            lambda d: lambda: np.fft.rfft(d[0], norm="ortho"),
        ),
        Case(
            name="fft_frequencies",
            sizes=FREQUENCIES,
            setup=lambda n: n,
            impls={
                "pystat": lambda n: lambda: T.fft_frequencies(n),
                "numpy": lambda n: lambda: np.fft.fftfreq(n),
            },
            reasons={"numpy": FREQUENCIES_REASON},
        ),
        Case(
            name="rfft_frequencies",
            sizes=FREQUENCIES,
            setup=lambda n: n,
            impls={
                "pystat": lambda n: lambda: T.rfft_frequencies(n),
                "numpy": lambda n: lambda: np.fft.rfftfreq(n),
            },
            reasons={"numpy": FREQUENCIES_REASON},
        ),
        Case(
            name="next_fast_len",
            sizes=LENGTHS,
            setup=lambda n: n,
            impls={
                "pystat": lambda n: lambda: T.next_fast_len(n),
                "scipy": lambda n: lambda: _GOOD_SIZE(n),
            },
            reasons={"scipy": NEXT_FAST_LEN},
        ),
        Case(
            name="next_fast_len real",
            sizes=LENGTHS,
            setup=lambda n: n,
            impls={
                "pystat": lambda n: lambda: T.next_fast_len(n, real=True),
                "scipy": lambda n: lambda: _GOOD_SIZE(n, True),
            },
            reasons={"scipy": NEXT_FAST_LEN_REAL},
            compare=same_shape_and_dtype,
            compare_reason="the lengths differ by design (5-smooth against 7-smooth)",
        ),
    ]


# Single-precision transforms agree to a few float32 ulps of the largest value, not of each
# value: an element far below the norm carries the rounding error of the whole sum.
SINGLE = {"fft complex64", "rfft float32", "dct type 2 float32"}
SINGLE_REASON = (
    "float32 transforms agree normwise: largest difference within 1e-5 of the largest value"
)


def _normwise(ours, theirs):
    problem = same_shape_and_dtype(ours, theirs)
    if problem is not None:
        return problem
    a, b = np.asarray(ours), np.asarray(theirs)
    error = float(np.max(np.abs(a - b)) / np.max(np.abs(b)))
    return None if error <= 1e-5 else f"normwise error {error:.3g}"


def cases() -> list[Case]:
    result = (
        _one_dimensional_cases()
        + _long_cases()
        + _trigonometric_cases()
        + _multi_dimensional_cases()
        + _other_cases()
    )
    for case in result:
        if case.name in SINGLE:
            case.compare = _normwise
            case.compare_reason = SINGLE_REASON
    return result
