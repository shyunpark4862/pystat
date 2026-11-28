# fft scope

`pyst.fft` computes discrete Fourier transforms and the real trigonometric transforms: complex
FFT, real-input FFT and its inverse, DCT and DST of types I–IV, and the helpers that go with them
(frequency grids, spectrum shifting, fast lengths). Everything built from transforms belongs to
the modules that use it: convolution and correlation, spectral estimation, Hilbert transform,
chirp-z and resampling are in `pyst.signal` (L2); FFT-based density estimation is in
`pyst.smooth` (L3).

**Rules for this module.**
- **One name per transform, any number of axes.** A transform takes `axis=` (an integer or a
  tuple of integers) and `n=` (an integer, or a tuple of the same length as `axis`, for zero
  padding or truncation). There are no separate 2-D and n-D names: a 2-D FFT is
  `fft(x, axis=(-2, -1))`. Every function in the module defaults to `axis=-1`.
- **Forward and inverse are separate names** (`fft`/`ifft`, `rfft`/`irfft`, `dct`/`idct`,
  `dst`/`idst`, `fft_shift`/`ifft_shift`): each pair is a map and its exact inverse under the same
  `norm`, `n` and `type`, so `ifft(fft(x)) == x` up to rounding for every option setting.
- **`norm=`** is `"backward"` (default: forward unscaled, inverse divided by N), `"ortho"`
  (both scaled by 1/√N, the transform is unitary; for DCT and DST this includes the first and
  last term weights that make the matrix orthogonal) or `"forward"`.
- **dtypes**: `float32` and `complex64` are computed in single precision; integer and `bool`
  input becomes `float64`. `fft`/`ifft` of real input take the real-input path and return
  complex. `rfft` rejects complex input with `TypeError`. DCT and DST accept complex input and
  transform real and imaginary parts (they are linear).
- **Plans are internal.** Twiddle tables and factorisations are cached per (length, dtype,
  kind) in a thread-safe cache; there are no public plan or workspace objects.
- **Determinism.** A batch of transforms is split over threads by slice, each 1-D transform runs
  on one thread with a fixed algorithm chosen by length and dtype, and a very long single
  transform uses a four-step decomposition whose factors depend on the length only, so the result
  is the same for any thread count.
- **Apple Accelerate.** vDSP's DFT and DCT routines cover lengths of the form f·2ᵏ (f = 1, 3, 5,
  15) and DCT types II, III and IV, in single and double precision depending on the routine. They
  are candidate kernels for those lengths in the design step, chosen when the benchmarks favour
  them; per conventions section 8 they are called outside pystat's parallel regions, so batched
  transforms inside a parallel loop use pystat's own kernels. Other lengths (mixed radix 2, 3, 5,
  7, 11, 13 and Bluestein for large prime factors), DCT type I and all DST types need
  pystat's own kernels.

## Functions

| Name | Decision | Reason | Cost | Depends on | Frames |
|---|---|---|---|---|---|
| `fft(x, *, n=None, axis=-1, norm="backward")` | include | The discrete Fourier transform over one or several axes: spectra, fast convolution, solving circulant and periodic problems. Any length (mixed radix, Bluestein for large primes) | L | complex arithmetic, thread pool | no |
| `ifft(x, *, n=None, axis=-1, norm="backward")` | include | Exact inverse of `fft`: back to the time or space domain after filtering or multiplication of spectra | S | fft | no |
| `rfft(x, *, n=None, axis=-1, norm="backward")` | include | Transform of real input returning the non-redundant half (`n//2 + 1` values along the last of `axis`): half the time and memory of `fft` on real data, which is almost all measured data | M | fft | no |
| `irfft(x, *, n=None, axis=-1, norm="backward")` | include | Inverse of `rfft` giving real output; `n` fixes the output length along the last axis (needed because even and odd lengths share the half-spectrum size) | M | rfft | no |
| `dct(x, *, type=2, n=None, axis=-1, norm="backward")` | include | Discrete cosine transform, types I–IV: spectral methods with even boundary conditions, Chebyshev coefficients from samples (`pyst.poly`), energy compaction for smoothing and compression, cepstral features | M | rfft | no |
| `idct(x, *, type=2, n=None, axis=-1, norm="backward")` | include | Exact inverse of `dct` of the same type; avoids the user having to know the type duality and its scaling | S | dct | no |
| `dst(x, *, type=2, n=None, axis=-1, norm="backward")` | include | Discrete sine transform, types I–IV: Dirichlet boundary problems (fast Poisson solvers), odd extensions | M | rfft | no |
| `idst(x, *, type=2, n=None, axis=-1, norm="backward")` | include | Exact inverse of `dst` of the same type | S | dst | no |
| `fft_frequencies(n, *, spacing=1.0, dtype="float64")` | include | The sample frequencies of an `fft` of length `n` in the transform's output order; needed to label any spectrum and to build frequency-domain filters | S | — | no |
| `rfft_frequencies(n, *, spacing=1.0, dtype="float64")` | include | The frequencies of an `rfft` output (`n//2 + 1` non-negative values); the even/odd-length rule is easy to get wrong by hand | S | — | no |
| `fft_shift(x, *, axis=-1)` | include | Moves the zero frequency to the centre for display and for centred frequency-domain masks; the correct shift differs for odd lengths, which makes it a common source of errors | S | roll | no |
| `ifft_shift(x, *, axis=-1)` | include | Exact inverse of `fft_shift` (differs from it for odd lengths); needed to put centred data into transform order | S | roll | no |
| `next_fast_len(n, *, real=False)` | include | The smallest length ≥ `n` that the fast kernels handle well (products of small primes; even for `real=True`); padding to it speeds up convolution and spectral estimation | S | — | no |
| `fft2`, `fftn`, `rfft2`, `rfftn` and inverses (separate names per dimension) | exclude | Near-duplicates of the 1-D names with `axis=` given; one feature, one name | — | — | no |
| `hfft`, `ihfft` (Hermitian-input transforms) | exclude | `hfft(x)` is `irfft(pyst.conj(x))` with the opposite `norm`, and `ihfft` the conjugate of `rfft` with the opposite `norm`: a renaming of existing transforms rather than a new map | S | — | no |
| `prev_fast_len(n)` | exclude | Truncating to a fast length is rare compared with padding; the fast kernels handle any length anyway | S | — | no |
| DCT and DST types V–VIII | exclude | Little use outside specialised spectral methods; types I–IV cover the common boundary conditions | M | — | no |
| `orthogonalize=` option for DCT/DST | exclude | `norm="ortho"` always gives the orthogonal matrix; a second option controlling half of that scaling adds a near-duplicate setting | S | — | no |
| Public plan and workspace objects | exclude | The internal cache gives the same speed for repeated lengths without a second API for every transform; `pyst.signal` uses the C++ plan interface directly | M | — | no |
| `workers=`, `out=`, `overwrite_x=` options | exclude | Threads come from the global pool; in-place output and input overwriting are not used elsewhere in pystat | S | — | no |
| Backend selection | exclude | One implementation per length and dtype keeps results reproducible | M | — | no |
| `fht`, `ifht` (fast Hankel transform, FFTLog) and its offset helper | exclude | Used for Hankel transforms of radial functions on logarithmic grids (mainly cosmology and radial Fourier transforms); narrow use for the cost of complex-gamma kernels and their accuracy work | M | special | no |
| Chirp-z transform, zoom FFT | exclude | Spectra on arbitrary frequency ranges are a signal-analysis feature; Bluestein's algorithm stays internal to `fft` for prime lengths | M | — | no |
| Non-uniform FFT | exclude | Large implementation (spreading kernels, accuracy control) for imaging and irregular-sampling uses that are outside the planned modules | L | — | no |
| Fractional Fourier transform | exclude | Rare in statistical and numerical work | M | — | no |
| Modified DCT (MDCT) | exclude | An audio-coding transform with windows and overlap, outside the module's use | S | — | no |
| Walsh–Hadamard transform | exclude | Its main use here would be structured random projections, which `pyst.embed` covers with dense and sparse random matrices | S | — | no |
| FFT convolution and correlation | exclude | Convolution belongs to `pyst.signal`, which builds it on `rfft`/`irfft` | — | — | no |
| Number-theoretic transform | exclude | Exact integer convolution has no use among the planned modules | M | — | no |

## Needed by upper layers

- **L2 `pyst.signal`** (convolution via FFT, spectral estimation, STFT): `rfft`/`irfft` with
  `n=` padding and `next_fast_len(..., real=True)`; batched transforms along any axis with the
  other axes left alone; fast repeated transforms of one short length (STFT and Welch segments),
  which needs a C++ plan interface and a cache that is cheap to look up; `fft_frequencies` and
  `rfft_frequencies`; `float32`/`complex64` paths for audio; Bluestein inside `fft` for prime lengths.
- **L2 `pyst.poly`**: `dct` type I (Chebyshev coefficients from Chebyshev-extrema samples) and
  type II (from Chebyshev roots), with `norm` settings documented in terms of the coefficient
  scaling.
- **L2 `pyst.interp`, `pyst.image`, `pyst.ode`**: multi-axis `fft`/`rfft` (frequency-domain
  filtering and Fourier shifts of images), `dst`/`dct` type I and II for fast Poisson solvers.
- **L2 `pyst.calculus`**: none for quasi-Monte Carlo (that comes from `pyst.random`);
  Clenshaw–Curtis weights use `dct` type I.
- **L3 `pyst.smooth`, `pyst.ts`, `pyst.stats`**: FFT-based binned kernel density estimation
  (`rfft`/`irfft` through `pyst.signal` convolution), periodograms and autocorrelation of long
  series (`rfft` with padding to `next_fast_len` of `2n - 1`).
- **L3 `pyst.dist`**: characteristic-function inversion for distribution of sums (`fft` of
  real-input sequences, `ifft`).
- **L4 `pyst.learn`, `pyst.text`**: none directly; random-feature methods use `pyst.random` and
  `pyst.dist`.
- **Internal**: a C++ entry point "transform this strided batch with this cached plan,
  single-threaded" that higher-layer kernels can call inside their own parallel loops without
  breaking thread-count independence.

## Rows to review

**Decided**

- One name per transform with `axis=`; no `fft2`, `fftn` and related names.
- Forward and inverse transforms are separate names; no `inverse=` option.
- `hfft`, `ihfft`: excluded.
- `fft_shift`, `ifft_shift`: included.
- Fast Hankel transform (FFTLog): excluded.
- Public plans: excluded.
- `fft_shift` defaults to `axis=-1`, like every function of the module.
- Helper names follow the Names rule of the conventions (section 7): `fft_frequencies`,
  `rfft_frequencies`, `fft_shift`, `ifft_shift`; the transform names and `next_fast_len` stay.
