# Design of `pyst.fft`

The scope is [docs/scope/fft.md](../scope/fft.md). This file fixes the call path shared by the
transforms and the algorithm of each kernel.

## 1. Call path

- **Operands.** `x` is a `pyst.ndarray` of any numeric dtype; strings are a `TypeError`. `axis`
  is an integer or a tuple of distinct integers (negative values count from the end; conventions
  section 7, Axes); `n` is `None`, a positive integer (one axis only) or a tuple with one length
  per axis. A length shorter than the axis truncates, a longer one pads with zeros. Options are
  keyword-only; none of them depends on the value of another, so there are no options of one
  mode. Values of the wrong type are a `TypeError` and values outside an option's set a
  `ValueError`, both in the form `<function>: <what is wrong>; <how to fix it>`.
- **Dtypes.** `float32` and `complex64` are computed in single precision, everything else in
  double; `bool` and integers become `float64`. The result dtype follows from the input dtype and
  the transform alone: complex for `fft`, `ifft` and `rfft`, real for `irfft`, and the input's
  kind (real or complex) for DCT and DST, which transform real and imaginary parts separately.
- **Axes.** The transform runs over the axes one axis at a time, the last axis of the array
  first and then the others from the end, whatever order `axis` lists them in (transforms along
  different axes commute; the contiguous rows first read the caller's array once in order and
  leave only in-place passes over the result: a 256³ complex `fft` takes about 88 against 95 ms
  at one thread and 13.5 against 14.5 ms at ten), on a C-contiguous array of the computation dtype (the input itself when it already is one, else one
  cast copy); nothing is transposed. Along the last axis each row is transformed in place of its
  memory, except complex rows of at most 32 values, eight or more of them: those go through
  blocks of interleaved lines like the other axes (one call per row costs more than the
  transform), in buffers of 4 kB (16 rows of 16 values: 10 against 18 ms for 2¹⁹ rows with
  32), gathered and scattered one row at a time. Along any other axis the lines of one outer block that follow each other in memory are
  taken up to 32 at a time, as many as fill 2 MB of buffer at one thread; when threads share the
  second-level cache, as many as fill 128 kB but at least one 128-byte cache line per value
  position (ten threads, 8192 rows of 1024 along axis 0: complex FFT 5.4 against 9.4 ms with 8
  lines rather than 32), which also makes the blocks many enough to balance across the threads
  (the width changes no bits). A plan executes such a block as interleaved columns, value j of
  column b at j·inner + b, so its first Stockham stage reads the array and its last writes the
  result directly, with one or two interleaved buffers in between (section 2). Padding, the real
  and the trigonometric kernels go through a buffer of the block instead, whose pre- and
  post-twiddles run across the lines of the block. A matrix whose rows are columns in memory (a
  transposed C-contiguous array) is transformed along its rows the same way, without a copy: the
  first stage reads blocks of 4 to 32 neighbouring rows in place (narrow blocks whose buffers
  stay in the first-level cache), and the interleaved result is stored row by row. Temporaries of a multi-axis call and copies
  are transformed in place; along an axis other than the last, the caller's array is copied
  into the result first and transformed there in place at one thread, or at any thread count
  when its lines are 2¹⁶ or more values apart: the blocks of lines would otherwise fault in the
  fresh pages of the result a few values at a time, which costs more than the copy. `rfft` transforms the last of `axis` first (real to half spectrum)
  and the others as complex FFTs, last axis first; `irfft` does the complex inverses first and
  the real inverse along the last of `axis` last.
- **Threads.** Lines are independent and every line gets the bits of a transform of that line
  alone, whatever its layout, block width or position in a block (the lane operations of a
  stage are the same for one and for many lines), so blocks of rows or lines can follow the
  thread count (about four blocks per thread, at most 2¹⁶ values each) without changing any
  result: every result is bit-identical for any thread count and along any axis. A single long
  row is split inside its plan (section 2, Long transforms), and the elementwise passes over it
  (separation of the real transforms, scaling, conjugate symmetry) run in parallel ranges. Calls
  on more than 2¹⁴ values release the GIL.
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
- **Columns.** `count` interleaved columns (value j of column b at j·count + b) are one
  transform whose every stride is `count` times larger: a stage of stride s runs s·count lanes of
  stride 1, the same lane operations as for one row. Columns of a strided array (values `stride`
  apart, the columns next to each other) keep the first stage reading the array and the last
  writing the result at their strides, and alternate between two interleaved buffers in between;
  Bluestein's chirp products read and write at the strides likewise.
- **Radices.** Hard-coded butterflies for 2, 3, 4, 5, 7 and 8 (radix 8 is two radix-4 butterflies
  joined by the eighth roots of unity); 11 and 13 by a butterfly generated at compile time from
  the symmetric pairs a_t ± a_(r−t), which needs about r²/2 real multiplications per point instead
  of 2r²; other primes up to 127 by the same pairs at run time, four outputs at a time so that
  their chains of multiply-adds overlap (each output still sums its terms in order: twice as fast
  as one output at a time from radix 31 on). The power of two 2^e is taken as
  8s and then a 4 or a 2, except that a trailing 8 · 2 becomes 4 · 4 with one radix-4 stage
  first (4 · 8^(e/3 − 1) · 4: 7 to 16 % faster at 128, 1024, 8192 and 2¹⁹ points, up to 27 % for
  the real transform of 2¹⁷; moving the 4 first for e mod 3 = 2 gave 0 to 10 % at short lengths
  but lost 9 % at 2²⁰, so it is not done); then odd primes in increasing order.
- **Short rows.** A single row of radices 2, 4 and 8 only, up to 256 points, runs its stages
  with their strides and lengths as constants, so that the loops unroll (the same operations).
- **Vectorization.** The butterflies operate on clang vector types: one complex value per 128-bit
  register in double precision, two in single precision when the stride s is even. A twiddle is
  broadcast as (re w, re w) and (−im w, im w), so a complex product is two multiply-adds and one
  lane swap.
- **Long transforms.** A single row of at least 2¹⁵ values runs in two passes. With S the
  product of the first radices and M = n / S (the split whose larger part is smallest), the first
  stages are M independent groups: group g reads x_(g + M t) for t < S, touches the values
  q + s (g + M a) of every stage's buffer (s that stage's stride, q < s) and ends in the S values
  from S g on; the remaining stages are S independent columns of length M of the M × S matrix
  those form. Blocks of groups and then blocks of columns run in parallel, each through all of
  its stages in buffers of its own (a block of w groups keeps value q + s (g₀ + c + M a) at
  q + s (c + w a)), so the row is read and written twice instead of once per stage. Every value
  goes through the operations of the stage-by-stage transform, so the blocks (up to 256 groups
  and 32 columns, about four per thread) follow the thread count without changing any bit. At one thread the two passes take half the
  time of the stage-by-stage row from 2¹⁸ points on (2.6 against 5.7 ms at 2²⁰, 14 against 24
  ms at 2²²); at ten threads 2²⁰ points take 0.45 ms.
- **Scale.** The last stage multiplies its outputs by the scale of the norm, the rounding of a
  pass over the result without the pass; this holds for rows, strided lines and the real
  transforms, whose separation (forward) or packed inverse carries it. Bluestein's lengths
  multiply by it in their last pass over the chirp, after the division by the inner length.
- **Bluestein.** Bluestein's algorithm turns a transform of length n into a cyclic convolution
  with the chirp w_k = exp(−πi k²/n) (k² reduced modulo 2n exactly): three transforms of a length
  m ≥ 2n − 1 (one of them, of the conjugate chirp, part of the plan). Below 2¹⁶, m has factors 2,
  3 and 5 only, chosen by an estimated cost per radix pass (relative pass times measured on the
  reference machine) with the power of two at or above 2n − 1 as the upper bound; from 2¹⁶ on,
  where the cost per point varies less with the factors than that estimate says, m is the
  shortest length with factors 2, 3, 5 and 7. Its elementwise passes over a single row run in
  parallel ranges.
- **Large prime factors.** A prime factor p from 17 on becomes a generic stage (p ≤ 127, about
  p/4 radix-2 passes per point) or a stage of Bluestein plans of length p, whichever is
  estimated cheaper: for each p and q of the stage, the r values of its lanes are columns that
  the plan of length p transforms in groups of eight, each with the bits of a transform of that
  column alone, and the twiddles (or the scale, in the last stage) follow. The whole length
  goes to Bluestein's algorithm instead when that is estimated cheaper still (its transforms of
  2¹⁸ points or more counted 1.5 times, as they leave the caches), when n is itself such a
  prime, or when a prime factor exceeds 2¹⁶. 1398101 = 23 · 89 · 683 takes generic stages for 23
  and 89 and Bluestein plans of 683 points: 31 ms at one thread and 4.3 ms at ten, against 46
  and 9 ms for Bluestein's algorithm on the whole length.
- **Accelerate.** vDSP's DFT (lengths f·2ᵏ) was measured and is slower than the kernels above
  (4096 points: 21.6 µs against 7.9 µs, double precision), so it is not used.

## 3. Real transforms

- **Even lengths.** A real row of even length n is read as n/2 complex values z_j = x_(2j) +
  i x_(2j+1) (no copy; interleaved columns are packed into pairs first), transformed with the
  complex plan of length n/2, and separated:
  E_k = Z_k/2 + conj Z_(n/2−k)/2, O_k = (Z_k/2 − conj Z_(n/2−k)/2) / i, X_k = E_k + ω_n^k O_k
  (halved before adding, so that finite spectra up to the largest double do not overflow),
  with k and n/2 − k computed together in place. The inverse runs the same steps backwards:
  Z_k = (X_k + conj X_(n/2−k)) + i (X_k − conj X_(n/2−k)) conj(ω_n^k), whose inverse transform of
  length n/2 is n (x_(2j) + i x_(2j+1)), written straight into the real output.
- **Groups of short rows.** Real rows of an even length from 4 to 512 whose half length has
  radices 2, 4 and 8 only go through `rfft` two at a time in double precision and four in single,
  one row per vector lane with real and imaginary parts in separate registers. Each part goes
  through the operations the interleaved kernels apply to it (rotations as exact negations), so
  every row keeps the bits of its own transform; the rows left over run alone. 1024 rows of 64
  values take 42 against 75 µs at one thread.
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

- `fft_frequencies(n, spacing=, dtype=)` returns k / (n · spacing) correctly rounded (ties to
  even) to `dtype` (k = 0 .. ⌈n/2⌉ − 1, then −⌊n/2⌋ .. −1), `rfft_frequencies` the values for
  k ≤ n/2: n · spacing is split exactly into two doubles by a fused multiply-add; when the second is zero
  the division by the first is the correctly rounded quotient (vectorized, in parallel blocks from
  2¹⁸ values; for float32 a quotient on a float midpoint goes the exact way), otherwise the
  quotient is corrected by its exact remainder, and a quotient next to a midpoint is settled by the exact sign
  of the residual at that midpoint (an expansion sum). `spacing` must be positive and finite;
  `dtype` is float32 or float64 (another dtype is a `ValueError`, as a value outside the option's
  set).
- `fft_shift` and `ifft_shift` move each axis by ⌊n/2⌋ and n − ⌊n/2⌋ in one pass: when the
  last axis is contiguous every row of the result is one or two copies of a row of the input
  (in parallel blocks of rows), otherwise every combination of the two blocks per axis is one
  strided copy.
- `next_fast_len(n, real=)` is the smallest length ≥ n with prime factors 2, 3, 5 and 7 (even for
  `real=True`, twice the answer for ⌈n/2⌉; 1 for n = 1): a table of all about 80000 such lengths
  below 2⁶³, built on first use and indexed by bit width, is searched by a branchless binary
  search within the bit width of n − 1 (the power of two at or above n bounds the answer), so a
  call costs tens of nanoseconds. An n whose answer would not fit in int64 is a `ValueError` that
  names the largest accepted n.

## 6. Accuracy

The contracts (contracts/fft.toml) bound the normwise error ‖y − y_ref‖₂ / ‖y_ref‖₂ in units of
ε log₂(2n), against the defining sums in double-double arithmetic with twiddles from mpmath,
summed pairwise (tests/fft/test_fft_accuracy.py), for the three norms (the scale and the
orthonormal end weights applied in double-double), over every length up to 33, the primes 37 to
61 and 67, powers of 2, 3, 5, 7, 11 and 13, mixed radices and the primes 127 (generic
stage), 509 and 1031 (Bluestein), in single and double precision; the deep tier adds 2048, 3375, 4096, 4199 and 8191,
and lengths from 59049 to 100003 against a double-double FFT (radix 2, or Bluestein's convolution
for other lengths) that agrees with the defining sum to about 1e-31. The measured maximum is
0.35 for the complex and real FFTs (0.2 at the long lengths) and 1.07 for DCT and DST (length 1
under `"ortho"`, whose scale and end weight are two roundings of one ε); the tolerances are 1
and 2. Along other axes every line has the bits of the same line along the last axis
(tests/fft/test_fft.py), so the bounds hold there too. The helpers are exact: correctly rounded
frequencies, permutations and integer lengths.

Non-finite input gives non-finite output in the affected values, without a promise about which
ones become `nan`: a separation step adds and subtracts values that may both be infinite, in the
complex and in the real path.

## 7. Measured speed

Against numpy.fft and scipy.fft (scipy with as many workers as threads; bench/cases/fft.py,
ratios of comparator time over pystat time against the faster comparator, baselines in
bench/baselines/fft.json): one-dimensional complex, real and trigonometric transforms along the
last axis 2.1 to 3.3 at one thread and 2.3 to 3.8 at ten, prime (Bluestein) lengths 2.9 and 3.8,
single long rows 1.45 to 2; batches of rows 1.3, transforms along axis 0 1.25 to 2.0, two- and
three-dimensional transforms 1.5 to 1.6.
