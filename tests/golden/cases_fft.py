# SPDX-License-Identifier: MIT
"""Golden cases of pystat.fft: bits of every transform on fixed random batches."""

import pystat as pyst

F = pyst.fft


def _batch(shape, seed, dtype=pyst.float64):
    rng = pyst.random.Generator(seed)
    return (pyst.random.uniform(shape=shape, rng=rng) - 0.5).astype(dtype)


def cases():
    # Batches large enough to be split over threads; lengths covering every kernel.
    r = _batch((64, 1000), 1)
    z = (_batch((64, 1000), 2) + 1j * _batch((64, 1000), 3)).astype(pyst.complex128)
    cube = _batch((24, 30, 40), 4)
    for n in (1024, 5040, 1009, 7**4, 13 * 64):
        yield f"fft n={n}", lambda n=n: F.fft(z, n=n)
    yield "fft float32", lambda: F.fft(z.astype(pyst.complex64), n=4096)
    yield "fft real input", lambda: F.fft(r)
    yield "ifft ortho", lambda: F.ifft(z, norm="ortho")
    yield "fft axis", lambda: F.fft(cube, axis=(0, 2))
    yield "rfft", lambda: F.rfft(r)
    yield "rfft odd", lambda: F.rfft(r, n=999)
    yield "rfft float32", lambda: F.rfft(r.astype(pyst.float32))
    yield "rfft axis", lambda: F.rfft(cube, axis=(2, 0))
    yield "irfft", lambda: F.irfft(z, n=1998)
    yield "irfft odd", lambda: F.irfft(z, n=1999)
    yield "irfft axis", lambda: F.irfft(F.rfft(cube, axis=(1, 2)), axis=(1, 2), n=(30, 40))
    for t in (1, 2, 3, 4):
        yield f"dct type {t}", lambda t=t: F.dct(r, type=t)
        yield f"dst type {t}", lambda t=t: F.dst(r, type=t, norm="ortho")
        yield f"idct type {t} odd", lambda t=t: F.idct(r, type=t, n=999)
        yield f"idst type {t} complex", lambda t=t: F.idst(z, type=t)
    yield "dct float32 axis", lambda: F.dct(cube.astype(pyst.float32), axis=(0, 1))
    yield "fft_frequencies", lambda: F.fft_frequencies(1001, spacing=0.1)
    yield "rfft_frequencies float32", lambda: F.rfft_frequencies(1000, dtype="float32")
    yield "fft_shift", lambda: F.fft_shift(cube, axis=(0, 1))
    yield "ifft_shift", lambda: F.ifft_shift(cube, axis=(1, 2))
    # Axes other than the last: strided lines.
    yield "fft axis 0", lambda: F.fft(z, axis=0)
    yield "fft axis 0 padded", lambda: F.fft(z, axis=0, n=97)
    yield "ifft axis 0 float32", lambda: F.ifft(z.astype(pyst.complex64), axis=0, norm="forward")
    yield "fft real input axis 0", lambda: F.fft(r, axis=0)
    yield "rfft axis 0", lambda: F.rfft(r, axis=0)
    yield "irfft axis 0", lambda: F.irfft(z, axis=0, n=127)
    yield "dct axis 0", lambda: F.dct(r, axis=0, norm="ortho")
    yield "dst type 4 axis 0 complex", lambda: F.dst(z, type=4, axis=0)
    yield (
        "next_fast_len",
        lambda: [
            F.next_fast_len(n, real=real)
            for n in (1, 2, 97, 1009, 2**40 + 1, 2**62 + 1, 9223372036854775807 // 2)
            for real in (False, True)
        ],
    )
