# Design of `pyst.fft`

The scope is [docs/scope/fft.md](../scope/fft.md). This file fixes the call path shared by the
transforms and the algorithm of each kernel.

## 1. Call path

- **Operands.** `x` is a `pyst.ndarray` of any numeric dtype; strings are a `TypeError`. `axes` is
  an integer or a tuple of distinct integers (negative values count from the end); `n` is
  `None`, a positive integer (one axis only) or a tuple with one length per axis. A length
  shorter than the axis truncates, a longer one pads with zeros.
- **Dtypes.** `float32` and `complex64` are computed in single precision, everything else in
  double; `bool` and integers become `float64`. The result dtype follows from the input dtype and
  the transform alone: complex for `fft`, `ifft` and `rfft`, real for `irfft`, and the input's
  kind (real or complex) for DCT and DST, which transform real and imaginary parts separately.
- **Axes.** The transform runs over the axes in the order given, one axis at a time. For each
  axis the data is brought into contiguous rows along that axis (the axis moved last, cast to the
  computation dtype, padded or truncated); a contiguous input that already has that layout is
  read in place. The result rows are moved back with one copy unless the axis is the last one.
  `rfft` transforms the last of `axes` first (real to half spectrum) and the others as complex
  FFTs; `irfft` does the complex inverses first and the real inverse along the last axis last.
- **Threads.** The rows are independent and each is transformed on one thread, so blocks of rows
  can follow the thread count (about four blocks per thread, at most 2¹⁶ values each) without
  changing any result: every result is bit-identical for any thread count.
- **Norms.** `"backward"` scales the inverse by 1/N, `"forward"` the forward transform, `"ortho"`
  both by 1/√N; for DCT and DST, N is 2(n − 1) for DCT-I, 2(n + 1) for DST-I and 2n otherwise,
  and `"ortho"` also applies the end weights that make the matrix orthogonal (√2 on the first
  input of DCT-III, 1/√2 on the first output of DCT-II, both ends of DCT-I, the last entry for
  DST-II and DST-III). The scale is applied to each row as it is written.
- **Plans.** Each kernel caches a plan per length and precision behind a mutex: the
  factorization, the twiddle tables (computed in double-double and rounded once, so each twiddle
  is correctly rounded) and the inner plans. Executing a plan takes a caller-supplied workspace
  and never locks, which is the C++ entry point for `pyst.signal` and other upper layers.

## 2. Complex FFT

- **Stockham autosort.** A length n = r₁ r₂ ⋯ r_k is transformed in k passes between the output
  and one workspace, without a bit-reversal pass. Pass i, of radix r with stride s = r₁ ⋯ r_(i−1)
  and m = n / (s r), reads the r values `src[q + s (p + t m)]`, transforms them and writes them
  times the twiddles ω_(m r)^(p u) to `dst[q + s (r p + u)]`. The first pass reads the input
  directly; the last has no twiddles (m = 1) and skips the products.
- **Radices.** Hard-coded butterflies for 2, 3, 4, 5, 7 and 8 (radix 8 is two radix-4 butterflies
  joined by the eighth roots of unity); 11 and 13 by a butterfly generated at compile time from
  the symmetric pairs a_t ± a_(r−t), which needs about r²/2 real multiplications per point instead
  of 2r²; other primes up to 61 by the same pairs at run time. Factors are taken as 8s, then 4,
  2, then odd primes in increasing order.
- **Vectorization.** The butterflies operate on clang vector types: one complex value per 128-bit
  register in double precision, two in single precision when the stride s is even. A twiddle is
  broadcast as (re w, re w) and (−im w, im w), so a complex product is two multiply-adds and one
  lane swap.
- **Bluestein.** A length with a prime factor above 61 becomes a cyclic convolution with the chirp
  w_k = exp(−πi k²/n) (k² reduced modulo 2n exactly): three transforms of a length m ≥ 2n − 1 with
  factors 2, 3 and 5 only, chosen by an estimated cost per radix pass (relative pass times
  measured on the reference machine), with the power of two at or above 2n − 1 as the upper
  bound. The transform of the conjugate chirp is part of the plan.
- **Accelerate.** vDSP's DFT (lengths f·2ᵏ) was measured and is slower than the kernels above
  (4096 points: 21.6 µs against 7.9 µs, double precision), so it is not used.

## 3. Real transforms

- **Even lengths.** A real row of even length n is read as n/2 complex values z_j = x_(2j) +
  i x_(2j+1) (no copy), transformed with the complex plan of length n/2, and separated:
  E_k = (Z_k + conj Z_(n/2−k)) / 2, O_k = (Z_k − conj Z_(n/2−k)) / 2i, X_k = E_k + ω_n^k O_k,
  with k and n/2 − k computed together in place. The inverse runs the same steps backwards:
  Z_k = (X_k + conj X_(n/2−k)) + i (X_k − conj X_(n/2−k)) conj(ω_n^k), whose inverse transform of
  length n/2 is n (x_(2j) + i x_(2j+1)), written straight into the real output.
- **Odd lengths** use a complex transform of length n (forward: of the real row; inverse: of the
  Hermitian extension). The imaginary parts of X_0 and, for even n, X_(n/2) are ignored by
  `irfft`.
- **`fft` and `ifft` of real input** compute the half spectrum with the real plan and fill the
  rest by conjugate symmetry; `ifft` of real x is conj(fft(x)) / n.

## 4. DCT and DST

All kernels are scipy's unnormalized definitions (with the factor 2) computed by one FFT and
O(n) twiddles:

- **DCT-II** reorders v = (x₀, x₂, …, then the odd entries reversed), takes its real FFT of length
  n and y_k = 2 Re(ω_(4n)^k V_k) (Makhoul); for k > n/2, V_k = conj V_(n−k).
- **DCT-III** runs the DCT-II steps backwards: V_k = conj(ω_(4n)^k) (x_k − i x_(n−k)) for k ≤ n/2,
  the inverse real FFT of length n, and the even/odd reordering.
- **DCT-IV** for even n: t_j = (x_(2j) + i x_(n−1−2j)) ω_(8n)^(4j+1), a complex FFT of length n/2,
  u_k = T_k ω_(2n)^k, y_(2k) = 2 Re u_k, y_(n−1−2k) = −2 Im u_k. For odd n: the complex FFT of
  length 2n of the zero-padded x_j ω_(4n)^j, times ω_(8n)^(2k+1).
- **DCT-I** is the real FFT of length 2(n − 1) of the even extension, **DST-I** the real FFT of
  length 2(n + 1) of the odd extension (0, x, 0, −x reversed).
- **DST-II, III and IV** are DCTs of reordered data: DST-II(x)_k = DCT-II((−1)^j x_j)_(n−1−k),
  DST-III(x)_k = (−1)^k DCT-III(x reversed)_k, and the same for type IV.
- **Inverses.** `idct` and `idst` of type t are the transforms of the inverse type (II ↔ III, I and
  IV are their own inverses) with the scaling of the inverse direction; under `"ortho"` the
  matrices are orthogonal and the inverse is the transpose.

## 5. Helpers

- `fftfreq(n, spacing=, dtype=)` returns k / (n · spacing) with one rounding per value (k = 0 ..
  ⌈n/2⌉ − 1, then −⌊n/2⌋ .. −1), `rfftfreq` the values for k ≤ n/2; `spacing` must be positive
  and finite, `dtype` float32 or float64.
- `fftshift` and `ifftshift` move each axis by ⌊n/2⌋ and n − ⌊n/2⌋ in one pass: every
  combination of the two blocks per axis is one strided copy.
- `next_fast_len(n, real=)` is the smallest length ≥ n with prime factors 2, 3, 5 and 7 (even for
  `real=True`).

## 6. Accuracy

The contracts (contracts/fft.toml) bound the normwise error ‖y − y_ref‖₂ / ‖y_ref‖₂ in units of
ε log₂(2n), against the defining sums in double-double arithmetic with twiddles from mpmath
(tests/fft/test_fft_accuracy.py), over every length up to 33, powers of 2, 3, 5, 7, 11 and 13,
mixed radices and the primes 127, 509 and 1031 (Bluestein), in single and double precision. The
measured maximum is below 0.6 for every transform; each tolerance is 1.
