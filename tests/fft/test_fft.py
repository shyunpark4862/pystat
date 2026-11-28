# SPDX-License-Identifier: MIT
"""pystat.fft: options, shapes, dtypes and errors, checked against scipy.fft."""

import numpy as np
import pytest
import scipy.fft as sf

import pystat as pyst

F = pyst.fft
NORMS = ["backward", "ortho", "forward"]


def close(got, want, tol=1e-12):
    got = got.to_numpy() if isinstance(got, pyst.ndarray) else got
    assert got.shape == want.shape
    scale = max(np.abs(want).max(), 1.0) if want.size else 1.0
    assert np.abs(got - want).max(initial=0.0) <= tol * scale


@pytest.fixture
def rng():
    return np.random.default_rng(7)


@pytest.mark.parametrize("n", [1, 2, 3, 7, 16, 60, 97, 128, 210, 1009])
@pytest.mark.parametrize("norm", NORMS)
def test_fft_and_ifft_match_scipy(rng, n, norm):
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    close(F.fft(pyst.asarray(x), norm=norm), sf.fft(x, norm=norm))
    close(F.ifft(pyst.asarray(x), norm=norm), sf.ifft(x, norm=norm))
    close(F.ifft(F.fft(pyst.asarray(x), norm=norm), norm=norm), x)


@pytest.mark.parametrize("n", [1, 2, 5, 8, 9, 64, 101])
def test_real_input_takes_the_real_path(rng, n):
    x = rng.standard_normal(n)
    close(F.fft(pyst.asarray(x)), sf.fft(x))
    close(F.ifft(pyst.asarray(x)), sf.ifft(x))
    assert F.fft(pyst.asarray(x.astype(np.float32))).dtype == pyst.complex64
    assert F.fft(pyst.asarray(np.arange(6))).dtype == pyst.complex128


def test_axes_and_lengths(rng):
    x = rng.standard_normal((4, 6, 10)) + 1j * rng.standard_normal((4, 6, 10))
    a = pyst.asarray(x)
    close(F.fft(a, axes=0), sf.fft(x, axis=0))
    close(F.fft(a, axes=(0, 2)), sf.fftn(x, axes=(0, 2)))
    close(F.fft(a, axes=(2, 0), n=(7, 3)), sf.fftn(x, s=(7, 3), axes=(2, 0)))
    close(F.fft(a, n=13), sf.fft(x, n=13))
    close(F.fft(a, n=4), sf.fft(x, n=4))
    close(F.fft(a[:, ::2, ::3], axes=(1, 2)), sf.fftn(x[:, ::2, ::3], axes=(1, 2)))
    close(F.fft(a, axes=()), x)


def test_input_is_not_modified(rng):
    x = rng.standard_normal((3, 16)) + 1j * rng.standard_normal((3, 16))
    a = pyst.asarray(x.copy())
    F.fft(a)
    F.ifft(a, axes=0)
    assert np.array_equal(a.to_numpy(), x)


@pytest.mark.parametrize("n", [1, 2, 3, 8, 15, 64, 127, 1000])
@pytest.mark.parametrize("norm", NORMS)
def test_rfft_and_irfft_match_scipy(rng, n, norm):
    x = rng.standard_normal(n)
    close(F.rfft(pyst.asarray(x), norm=norm), sf.rfft(x, norm=norm))
    if n > 1:
        s = sf.rfft(x)
        close(F.irfft(pyst.asarray(s), n=n, norm=norm), sf.irfft(s, n=n, norm=norm))
        close(F.irfft(F.rfft(pyst.asarray(x), norm=norm), n=n, norm=norm), x)


def test_rfft_axes_and_shapes(rng):
    x = rng.standard_normal((5, 6, 9))
    a = pyst.asarray(x)
    close(F.rfft(a, axes=(0, 2)), sf.rfftn(x, axes=(0, 2)))
    close(F.rfft(a, axes=(2, 0), n=(5, 4)), sf.rfftn(x, s=(5, 4), axes=(2, 0)))
    s = sf.rfftn(x, axes=(1, 2))
    close(F.irfft(pyst.asarray(s), axes=(1, 2)), sf.irfftn(s, axes=(1, 2)))
    close(F.irfft(pyst.asarray(s), axes=(1, 2), n=(6, 9)), sf.irfftn(s, s=(6, 9), axes=(1, 2)))
    assert F.rfft(a, n=8).shape == (5, 6, 5)
    assert F.irfft(a).shape == (5, 6, 16)
    assert F.rfft(a.astype(pyst.float32)).dtype == pyst.complex64
    assert F.irfft(pyst.asarray(s.astype(np.complex64))).dtype == pyst.float32


def test_irfft_ignores_imaginary_parts_of_the_end_values(rng):
    s = rng.standard_normal(5) + 1j * rng.standard_normal(5)
    close(F.irfft(pyst.asarray(s)), sf.irfft(s))
    close(F.irfft(pyst.asarray(s), n=9), sf.irfft(s, n=9))


@pytest.mark.parametrize("sine", [False, True])
@pytest.mark.parametrize("kind", [1, 2, 3, 4])
@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("n", [1, 2, 3, 8, 9, 64, 101])
def test_dct_and_dst_match_scipy(rng, sine, kind, norm, n):
    if not sine and kind == 1 and n < 2:
        return
    x = rng.standard_normal(n)
    a = pyst.asarray(x)
    f, fi = (F.dst, F.idst) if sine else (F.dct, F.idct)
    g, gi = (sf.dst, sf.idst) if sine else (sf.dct, sf.idct)
    close(f(a, type=kind, norm=norm), g(x, type=kind, norm=norm))
    close(fi(a, type=kind, norm=norm), gi(x, type=kind, norm=norm))
    close(fi(f(a, type=kind, norm=norm), type=kind, norm=norm), x)


def test_trig_axes_complex_and_dtypes(rng):
    x = rng.standard_normal((4, 5, 6)) + 1j * rng.standard_normal((4, 5, 6))
    a = pyst.asarray(x)
    close(F.dct(a, type=3, axes=(0, 2), norm="ortho"), sf.dctn(x, 3, axes=(0, 2), norm="ortho"))
    close(F.dst(a, type=1, n=8), sf.dst(x, 1, n=8))
    close(F.idct(pyst.asarray(x.real), n=3), sf.idct(x.real, n=3))
    assert F.dct(pyst.asarray(x.real.astype(np.float32))).dtype == pyst.float32
    assert F.dst(a.astype(pyst.complex64)).dtype == pyst.complex64
    assert F.dct(pyst.asarray(np.arange(4))).dtype == pyst.float64


def test_ortho_trig_matrices_are_orthogonal():
    n = 7
    eye = pyst.eye(n)
    for sine in (False, True):
        for kind in (1, 2, 3, 4):
            f = F.dst if sine else F.dct
            m = f(eye, type=kind, norm="ortho", axes=0).to_numpy()
            assert np.abs(m.T @ m - np.eye(n)).max() < 1e-14


@pytest.mark.parametrize("n", [1, 2, 7, 10])
def test_frequencies(n):
    close(F.fftfreq(n, spacing=0.25), np.fft.fftfreq(n, 0.25), 1e-15)
    close(F.rfftfreq(n, spacing=3.0), np.fft.rfftfreq(n, 3.0), 1e-15)
    assert F.fftfreq(n, dtype=pyst.float32).dtype == pyst.float32
    assert F.rfftfreq(n, dtype="float32").shape == (n // 2 + 1,)


def test_shifts():
    x = np.arange(60.0).reshape(3, 4, 5)
    a = pyst.asarray(x)
    for axes in (-1, 0, (0, 2), (2, 1, 0)):
        assert np.array_equal(F.fftshift(a, axes=axes).to_numpy(), np.fft.fftshift(x, axes=axes))
        assert np.array_equal(F.ifftshift(a, axes=axes).to_numpy(), np.fft.ifftshift(x, axes=axes))
        assert np.array_equal(F.ifftshift(F.fftshift(a, axes=axes), axes=axes).to_numpy(), x)


def test_next_fast_len():
    assert F.next_fast_len(1) == 1
    assert F.next_fast_len(97) == 98
    assert F.next_fast_len(97, real=True) == 98
    assert F.next_fast_len(11) == 12
    assert F.next_fast_len(15, real=True) == 16
    assert F.next_fast_len(1009) == sf.next_fast_len(1009)


def test_errors():
    a = pyst.asarray(np.ones((3, 4)))
    with pytest.raises(TypeError, match="pystat.ndarray"):
        F.fft(np.ones(3))
    with pytest.raises(TypeError, match="must be real"):
        F.rfft(a.astype(pyst.complex128))
    with pytest.raises(ValueError, match="out of range"):
        F.fft(a, axes=2)
    with pytest.raises(ValueError, match="repeat"):
        F.fft(a, axes=(0, -2))
    with pytest.raises(ValueError, match="positive"):
        F.fft(a, n=0)
    with pytest.raises(ValueError, match="one entry per axis"):
        F.fft(a, axes=(0, 1), n=(3,))
    with pytest.raises(ValueError, match="norm"):
        F.fft(a, norm="none")
    with pytest.raises(ValueError, match="type"):
        F.dct(a, type=5)
    with pytest.raises(ValueError, match="at least 2"):
        F.dct(pyst.asarray(np.ones(1)), type=1)
    with pytest.raises(ValueError, match="give n"):
        F.irfft(pyst.asarray(np.ones(1)))
    with pytest.raises(ValueError, match="empty"):
        F.rfft(a, axes=())
    with pytest.raises(ValueError, match="spacing"):
        F.fftfreq(4, spacing=0.0)
    with pytest.raises(TypeError, match="float32 or float64"):
        F.fftfreq(4, dtype="int64")
    with pytest.raises(TypeError, match="strings"):
        F.fft(pyst.array(["a"]))


def test_results_do_not_depend_on_the_thread_count(rng):
    x = pyst.asarray(rng.standard_normal((200, 1000)))
    threads = pyst.get_num_threads()
    try:
        pyst.set_num_threads(1)
        one = [F.fft(x).to_numpy(), F.rfft(x).to_numpy(), F.dct(x, type=4).to_numpy()]
        pyst.set_num_threads(threads)
        many = [F.fft(x).to_numpy(), F.rfft(x).to_numpy(), F.dct(x, type=4).to_numpy()]
    finally:
        pyst.set_num_threads(threads)
    for p, q in zip(one, many, strict=True):
        assert np.array_equal(p, q)
