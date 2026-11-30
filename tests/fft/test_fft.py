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
    close(F.fft(a, axis=0), sf.fft(x, axis=0))
    close(F.fft(a, axis=(0, 2)), sf.fftn(x, axes=(0, 2)))
    close(F.fft(a, axis=(2, 0), n=(7, 3)), sf.fftn(x, s=(7, 3), axes=(2, 0)))
    close(F.fft(a, n=13), sf.fft(x, n=13))
    close(F.fft(a, n=4), sf.fft(x, n=4))
    close(F.fft(a[:, ::2, ::3], axis=(1, 2)), sf.fftn(x[:, ::2, ::3], axes=(1, 2)))
    close(F.fft(a, axis=()), x)


def test_input_is_not_modified(rng):
    x = rng.standard_normal((3, 16)) + 1j * rng.standard_normal((3, 16))
    a = pyst.asarray(x.copy())
    F.fft(a)
    F.ifft(a, axis=0)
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
    close(F.rfft(a, axis=(0, 2)), sf.rfftn(x, axes=(0, 2)))
    close(F.rfft(a, axis=(2, 0), n=(5, 4)), sf.rfftn(x, s=(5, 4), axes=(2, 0)))
    s = sf.rfftn(x, axes=(1, 2))
    close(F.irfft(pyst.asarray(s), axis=(1, 2)), sf.irfftn(s, axes=(1, 2)))
    close(F.irfft(pyst.asarray(s), axis=(1, 2), n=(6, 9)), sf.irfftn(s, s=(6, 9), axes=(1, 2)))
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
    close(F.dct(a, type=3, axis=(0, 2), norm="ortho"), sf.dctn(x, 3, axes=(0, 2), norm="ortho"))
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
            m = f(eye, type=kind, norm="ortho", axis=0).to_numpy()
            assert np.abs(m.T @ m - np.eye(n)).max() < 1e-14


@pytest.mark.parametrize("n", [1, 2, 7, 10])
def test_frequencies(n):
    close(F.fft_frequencies(n, spacing=0.25), np.fft.fftfreq(n, 0.25), 1e-15)
    close(F.rfft_frequencies(n, spacing=3.0), np.fft.rfftfreq(n, 3.0), 1e-15)
    assert F.fft_frequencies(n, dtype=pyst.float32).dtype == pyst.float32
    assert F.fft_frequencies(n, dtype=None).dtype == F.rfft_frequencies(n).dtype == pyst.float64
    assert F.rfft_frequencies(n, dtype="float32").shape == (n // 2 + 1,)


def test_frequencies_are_correctly_rounded():
    # 1 / (7 * 0.1) lies 2^-107 above a midpoint: dividing by the rounded 7 * 0.1 misses it.
    assert F.fft_frequencies(7, spacing=0.1).to_numpy()[1] == 1.4285714285714286
    assert F.fft_frequencies(7, spacing=0.1).to_numpy()[6] == -1.4285714285714286
    assert F.rfft_frequencies(7, spacing=0.1).to_numpy()[2] == 2.857142857142857


def test_shifts():
    x = np.arange(60.0).reshape(3, 4, 5)
    a = pyst.asarray(x)
    for axis in (-1, 0, (0, 2), (2, 1, 0)):
        assert np.array_equal(F.fft_shift(a, axis=axis).to_numpy(), np.fft.fftshift(x, axes=axis))
        assert np.array_equal(F.ifft_shift(a, axis=axis).to_numpy(), np.fft.ifftshift(x, axes=axis))
        assert np.array_equal(F.ifft_shift(F.fft_shift(a, axis=axis), axis=axis).to_numpy(), x)


def _smooth(m, real):
    if real and m % 2:
        return False
    for p in (2, 3, 5, 7):
        while m % p == 0:
            m //= p
    return m == 1


def test_next_fast_len():
    assert F.next_fast_len(1) == 1
    assert F.next_fast_len(97) == 98
    assert F.next_fast_len(11) == 12
    assert F.next_fast_len(15, real=True) == 16
    for n in [*range(2, 400), 1009, 4097, 65537, 999_983]:
        for real in (False, True):
            m = F.next_fast_len(n, real=real)
            assert m >= n and _smooth(m, real)
            assert not any(_smooth(k, real) for k in range(n, m))


def test_next_fast_len_of_large_lengths():
    # Lengths far beyond any array: the answer is found by enumeration, not by search.
    assert F.next_fast_len(2**40 + 1) == 1_100_753_141_760
    assert F.next_fast_len(2**62 + 1) == 4_611_840_800_000_000_000
    assert F.next_fast_len(2**62, real=True) == 2**62
    largest = 2**63 - 1
    with pytest.raises(ValueError, match="fits in int64; give n of at most"):
        F.next_fast_len(largest)
    m = F.next_fast_len(9_000_000_000_000_000_000, real=True)
    assert m <= largest and _smooth(m, True)


def test_zero_length_axes():
    z = pyst.asarray(np.ones((3, 0)))
    for f in (F.fft, F.ifft, F.dct, F.idct, F.dst, F.idst):
        assert f(z).shape == (3, 0)
        assert f(z, axis=0).shape == (3, 0)
    assert F.rfft(z).shape == (3, 0)
    assert F.rfft(z, axis=0).shape == (2, 0)
    assert F.fft(z.astype(pyst.complex128)).shape == (3, 0)
    assert F.fft_shift(z).shape == (3, 0)
    # A zero-length axis padded by n is all zeros.
    close(F.fft(z, n=4), np.zeros((3, 4), dtype=complex))
    close(F.irfft(z, n=6), np.zeros((3, 6)))
    with pytest.raises(ValueError, match="input of length 0 along the axis; give n"):
        F.irfft(z)


def test_lengths_over_several_axes(rng):
    # n pads some axes and truncates others in one call.
    x = rng.standard_normal((6, 5, 7))
    z = x + 1j * rng.standard_normal((6, 5, 7))
    a, c = pyst.asarray(x), pyst.asarray(z)
    close(F.fft(c, axis=(0, 2), n=(9, 4)), sf.fftn(z, s=(9, 4), axes=(0, 2)))
    close(F.ifft(c, axis=(2, 1), n=(3, 8)), sf.ifftn(z, s=(3, 8), axes=(2, 1)))
    close(F.fft(a, axis=(1, 0), n=(8, 2)), sf.fftn(x, s=(8, 2), axes=(1, 0)))
    close(F.rfft(a, axis=(0, 1), n=(4, 9)), sf.rfftn(x, s=(4, 9), axes=(0, 1)))
    close(F.irfft(c, axis=(0, 1), n=(3, 10)), sf.irfftn(z, s=(3, 10), axes=(0, 1)))
    for t in (1, 2, 3, 4):
        close(F.dct(a, type=t, axis=(0, 2), n=(4, 11)), sf.dctn(x, t, s=(4, 11), axes=(0, 2)))
        close(F.dst(a, type=t, axis=(2, 1), n=(5, 3)), sf.dstn(x, t, s=(5, 3), axes=(2, 1)))
        close(F.idct(a, type=t, axis=(1, 0), n=(9, 3)), sf.idctn(x, t, s=(9, 3), axes=(1, 0)))
        close(F.idst(c, type=t, axis=(0, 1), n=(2, 8)), sf.idstn(z, t, s=(2, 8), axes=(0, 1)))


@pytest.mark.parametrize("kind", [1, 2, 3, 4])
@pytest.mark.parametrize("norm", NORMS)
def test_idst(rng, kind, norm):
    x = rng.standard_normal((5, 12))
    z = x + 1j * rng.standard_normal((5, 12))
    a, c = pyst.asarray(x), pyst.asarray(z)
    close(F.idst(a, type=kind, norm=norm), sf.idst(x, type=kind, norm=norm))
    close(F.idst(a, type=kind, norm=norm, axis=0), sf.idst(x, type=kind, norm=norm, axis=0))
    close(F.idst(c, type=kind, norm=norm), sf.idst(z, type=kind, norm=norm))
    close(F.idst(a, type=kind, norm=norm, n=17), sf.idst(x, type=kind, norm=norm, n=17))
    close(F.idst(a, type=kind, norm=norm, n=7), sf.idst(x, type=kind, norm=norm, n=7))
    close(F.dst(F.idst(c, type=kind, norm=norm), type=kind, norm=norm), z)
    assert F.idst(a.astype(pyst.float32), type=kind).dtype == pyst.float32
    assert F.idst(c.astype(pyst.complex64), type=kind).dtype == pyst.complex64


def test_every_axis_gives_the_bits_of_the_last(rng):
    # A line is transformed alone whatever its layout: along axis 0 (strided lines in blocks) it
    # has the bits of the same line along the last axis.
    for n in (1, 7, 16, 61, 97, 128, 210, 1031):
        x = rng.standard_normal((n, 19))
        z = x + 1j * rng.standard_normal((n, 19))
        for data in (x, z, x.astype(np.float32), z.astype(np.complex64)):
            a = pyst.asarray(data)
            t = pyst.asarray(np.ascontiguousarray(data.T))
            calls = [
                lambda v, **k: F.fft(v, **k),
                lambda v, n=n, **k: F.ifft(v, n=n + 3, norm="ortho", **k),
                lambda v, **k: F.dct(v, type=2, **k),
                lambda v, **k: F.dst(v, type=3, norm="ortho", **k),
                lambda v, **k: F.idct(v, type=4, **k),
                lambda v, **k: F.dst(v, type=1, **k),
            ]
            if np.isrealobj(data):
                calls.append(lambda v, **k: F.rfft(v, **k))
            else:
                calls.append(lambda v, n=n, **k: F.irfft(v, n=2 * n + 1, **k))
            for f in calls:
                along = f(a, axis=0).to_numpy()
                last = f(t, axis=-1).to_numpy().T
                assert np.array_equal(along, last)


def test_transposed_rows_give_the_bits_of_contiguous_rows(rng):
    # Rows that are columns in memory are read in place, in blocks of neighbouring rows.
    for rows, n in ((2, 16), (5, 61), (37, 97), (64, 1024), (9, 1031), (3, 2**15)):
        z = rng.standard_normal((n, rows)) + 1j * rng.standard_normal((n, rows))
        for data in (z, z.astype(np.complex64)):
            t = pyst.asarray(data).T
            c = pyst.asarray(np.ascontiguousarray(data.T))
            for inverse in (False, True):
                f = F.ifft if inverse else F.fft
                assert np.array_equal(f(t, norm="ortho").to_numpy(), f(c, norm="ortho").to_numpy())


def test_short_rows_in_blocks_give_the_bits_of_one_row(rng):
    # Many short rows are transformed as blocks of interleaved lines, a single row alone.
    for n in (2, 5, 16, 31, 32):
        z = rng.standard_normal((37, n)) + 1j * rng.standard_normal((37, n))
        for data in (z, z.astype(np.complex64)):
            for f in (F.fft, F.ifft):
                rows = f(pyst.asarray(data), norm="ortho").to_numpy()
                for r in (0, 17, 36):
                    one = f(pyst.asarray(data[r : r + 1]), norm="ortho").to_numpy()
                    assert np.array_equal(rows[r : r + 1], one)


def test_trailing_unit_axes(rng):
    z = rng.standard_normal((3, 16, 1)) + 1j * rng.standard_normal((3, 16, 1))
    x = z.real.copy()
    for axis in (0, 1, 2):
        close(F.fft(pyst.asarray(z), axis=axis), sf.fft(z, axis=axis))
        close(F.rfft(pyst.asarray(x), axis=axis), sf.rfft(x, axis=axis))
        close(F.dct(pyst.asarray(x), axis=axis), sf.dct(x, axis=axis))
        close(F.irfft(pyst.asarray(z), axis=axis, n=8), sf.irfft(z, axis=axis, n=8))


def test_inputs_of_several_axes_are_not_modified(rng):
    x = rng.standard_normal((6, 8, 5))
    z = x + 1j * x
    a, c = pyst.asarray(x.copy()), pyst.asarray(z.copy())
    F.fft(c, axis=(0, 1, 2))
    F.ifft(c, axis=(2, 0))
    F.fft(a, axis=(0, 1))
    F.rfft(a, axis=(1, 0))
    F.dct(a, axis=(0, 1, 2))
    F.idst(c, axis=(1, 0))
    assert np.array_equal(a.to_numpy(), x)
    assert np.array_equal(c.to_numpy(), z)


def test_real_input_near_overflow():
    # The real-input path halves before adding, so finite spectra stay finite.
    x = np.array([1e308, 1e308, 0.0, 0.0])
    want = F.fft(pyst.asarray(x.astype(complex))).to_numpy()
    got = F.fft(pyst.asarray(x)).to_numpy()
    assert np.array_equal(got[1:], want[1:])
    assert np.isfinite(F.rfft(pyst.asarray(x)).to_numpy()[1])


def test_errors():
    a = pyst.asarray(np.ones((3, 4)))
    with pytest.raises(TypeError, match="pystat.ndarray"):
        F.fft(np.ones(3))
    with pytest.raises(TypeError, match="must be real"):
        F.rfft(a.astype(pyst.complex128))
    with pytest.raises(ValueError, match="out of range for 2 dimensions; pass"):
        F.fft(a, axis=2)
    with pytest.raises(ValueError, match="more than once"):
        F.fft(a, axis=(0, -2))
    with pytest.raises(TypeError, match="'axis', got NoneType; pass"):
        F.fft_shift(a, axis=None)
    with pytest.raises(TypeError, match="'axis', got float"):
        F.fft(a, axis=1.0)
    with pytest.raises(ValueError, match="positive"):
        F.fft(a, n=0)
    with pytest.raises(TypeError, match="'n', got float"):
        F.rfft(a, n=4.0)
    with pytest.raises(ValueError, match="one length per axis"):
        F.fft(a, axis=(0, 1), n=(3,))
    with pytest.raises(ValueError, match="one length per axis"):
        F.dct(a, axis=(0, 1), n=3)
    with pytest.raises(
        ValueError, match='norm must be "backward", "ortho" or "forward", got "none"; pass'
    ):
        F.fft(a, norm="none")
    with pytest.raises(TypeError, match="'norm', got int"):
        F.ifft(a, norm=1)
    with pytest.raises(ValueError, match="unknown type 5; use 1, 2, 3 or 4"):
        F.dct(a, type=5)
    with pytest.raises(TypeError, match="'type', got float"):
        F.dst(a, type=2.0)
    with pytest.raises(ValueError, match="at least 2"):
        F.dct(pyst.asarray(np.ones(1)), type=1)
    with pytest.raises(ValueError, match="give n"):
        F.irfft(pyst.asarray(np.ones(1)))
    with pytest.raises(ValueError, match="empty"):
        F.rfft(a, axis=())
    with pytest.raises(ValueError, match="spacing"):
        F.fft_frequencies(4, spacing=0.0)
    with pytest.raises(TypeError, match="'spacing', got str"):
        F.rfft_frequencies(4, spacing="1")
    with pytest.raises(TypeError, match="'n', got float"):
        F.fft_frequencies(4.0)
    # A dtype outside the option's set is a ValueError; an object that is no dtype a TypeError.
    with pytest.raises(ValueError, match="float32 or float64"):
        F.fft_frequencies(4, dtype="int64")
    with pytest.raises(ValueError, match="float32 or float64"):
        F.rfft_frequencies(4, dtype=pyst.complex128)
    with pytest.raises(TypeError, match="dtype"):
        F.fft_frequencies(4, dtype=3)
    with pytest.raises(TypeError, match="'n', got float; pass"):
        F.next_fast_len(5.0)
    with pytest.raises(TypeError, match="'real'"):
        F.next_fast_len(5, real=1)
    with pytest.raises(ValueError, match="positive"):
        F.next_fast_len(0)
    with pytest.raises(TypeError, match="strings"):
        F.fft(pyst.array(["a"]))


def test_options_are_keyword_only():
    a = pyst.asarray(np.ones(4))
    for f in (F.fft, F.ifft, F.rfft, F.irfft, F.dct, F.idct, F.dst, F.idst, F.fft_shift):
        with pytest.raises(TypeError):
            f(a, -1)
    for f in (F.fft_frequencies, F.rfft_frequencies, F.next_fast_len):
        with pytest.raises(TypeError):
            f(4, 1.0)


def test_concurrent_calls_from_python_threads():
    # Large transforms run without the GIL; calls from several threads at once are safe.
    import threading

    x = pyst.asarray(np.ones((64, 4096)))
    want = F.fft(x).to_numpy()
    results = []

    def work():
        results.append(np.array_equal(F.fft(x).to_numpy(), want))

    workers = [threading.Thread(target=work) for _ in range(4)]
    for t in workers:
        t.start()
    for t in workers:
        t.join()
    assert results == [True] * 4


def test_results_do_not_depend_on_the_thread_count(rng):
    x = pyst.asarray(rng.standard_normal((200, 1000)))
    threads = pyst.get_num_threads()
    calls = [
        lambda: F.fft(x),
        lambda: F.rfft(x),
        lambda: F.dct(x, type=4),
        lambda: F.fft(x, axis=0),
        lambda: F.dst(x, axis=(0, 1)),
    ]
    try:
        pyst.set_num_threads(1)
        one = [f().to_numpy() for f in calls]
        pyst.set_num_threads(threads)
        many = [f().to_numpy() for f in calls]
    finally:
        pyst.set_num_threads(threads)
    for p, q in zip(one, many, strict=True):
        assert np.array_equal(p, q)


@pytest.mark.parametrize("n", [3 * 131, 2 * 1031, 30 * 331, 263 * 269, 16 * 4099, 23 * 89 * 683])
def test_stages_of_bluestein_plans(rng, n):
    # Large prime factors take stages of Bluestein plans: right values, and the same bits at any
    # thread count and for a row alone or among others.
    z = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    threads = pyst.get_num_threads()
    try:
        pyst.set_num_threads(1)
        one = F.fft(pyst.asarray(z)).to_numpy()
        pyst.set_num_threads(threads)
        many = F.fft(pyst.asarray(z)).to_numpy()
    finally:
        pyst.set_num_threads(threads)
    want = sf.fft(z)
    assert np.abs(one - want).max() <= 1e-14 * np.abs(want).max()
    assert np.array_equal(one, many)
    if n < 10**5:
        rows = F.ifft(pyst.asarray(np.stack([z, 2 * z]))).to_numpy()
        assert np.array_equal(rows[0], F.ifft(pyst.asarray(z)).to_numpy())


@pytest.mark.parametrize("n", [2**15, 2**16 * 3, 5**7, 3**10 * 4, 2 * 65537])
def test_long_rows_have_the_bits_of_lines_in_blocks(rng, n):
    # A single long row runs in two passes over blocks of groups (split inside the plan): it has
    # the bits of the same line in a block along axis 0, at every thread count.
    z = rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2))
    x = z.real.copy()
    threads = pyst.get_num_threads()
    try:
        for data in (z, z.astype(np.complex64), x, x.astype(np.float32)):
            a = pyst.asarray(data)
            row = pyst.asarray(np.ascontiguousarray(data[:, 0]))
            calls = [lambda v, **k: F.fft(v, **k), lambda v, **k: F.ifft(v, **k)]
            if np.isrealobj(data):
                calls.append(lambda v, **k: F.rfft(v, **k))
            for f in calls:
                along = f(a, axis=0).to_numpy()[:, 0]
                for t in (1, 3, threads):
                    pyst.set_num_threads(t)
                    assert np.array_equal(f(row).to_numpy(), along)
                pyst.set_num_threads(threads)
                want = np.fft.fft(data[:, 0].astype(np.complex128))
                got = f(row).to_numpy()
                if f is calls[1]:
                    want = np.fft.ifft(data[:, 0].astype(np.complex128))
                elif len(calls) == 3 and f is calls[2]:
                    want = want[: n // 2 + 1]
                tol = 1e-5 if data.dtype in (np.complex64, np.float32) else 1e-13
                close(got, want, tol)
    finally:
        pyst.set_num_threads(threads)
