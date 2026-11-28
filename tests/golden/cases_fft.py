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
    yield "fft axes", lambda: F.fft(cube, axes=(0, 2))
    yield "rfft", lambda: F.rfft(r)
    yield "rfft odd", lambda: F.rfft(r, n=999)
    yield "rfft float32", lambda: F.rfft(r.astype(pyst.float32))
    yield "rfft axes", lambda: F.rfft(cube, axes=(2, 0))
    yield "irfft", lambda: F.irfft(z, n=1998)
    yield "irfft odd", lambda: F.irfft(z, n=1999)
    yield "irfft axes", lambda: F.irfft(F.rfft(cube, axes=(1, 2)), axes=(1, 2), n=(30, 40))
    for t in (1, 2, 3, 4):
        yield f"dct type {t}", lambda t=t: F.dct(r, type=t)
        yield f"dst type {t}", lambda t=t: F.dst(r, type=t, norm="ortho")
        yield f"idct type {t} odd", lambda t=t: F.idct(r, type=t, n=999)
        yield f"idst type {t} complex", lambda t=t: F.idst(z, type=t)
    yield "dct float32 axes", lambda: F.dct(cube.astype(pyst.float32), axes=(0, 1))
    yield "fftfreq", lambda: F.fftfreq(1001, spacing=0.1)
    yield "rfftfreq float32", lambda: F.rfftfreq(1000, dtype="float32")
    yield "fftshift", lambda: F.fftshift(cube, axes=(0, 1))
    yield "ifftshift", lambda: F.ifftshift(cube, axes=(1, 2))
