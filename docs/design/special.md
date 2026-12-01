# Design of `pyst.special`

The scope is [docs/scope/special.md](../scope/special.md). This file fixes the call path shared by
every function of the module, the source of polynomial coefficients, and the algorithm of each
function. Functions are added in dependency order; each section is written when its group lands.

## 1. Call path

- Every function is element-wise over 1 to 4 real arguments that broadcast together.
- **Result dtype.** The arguments promote as in arithmetic (conventions section 2, with weak Python
  scalars). An integer or bool result widens to `float64`; `float32` stays `float32`; complex
  arguments raise `TypeError` except where a function's section allows them (section 15): there a
  complex argument gives a complex result of the same complex dtype, evaluated in `complex128`
  and rounded once, and the guaranteed domain is a union of boxes over the real and imaginary
  parts. Integer functions
  (`gcd`, `lcm`) are the exception: they take integers and `bool` only (arrays or Python
  numbers), which promote and cast like the arithmetic operators (conventions section 3): a
  Python int takes the array's dtype weakly and wraps with a `CastWarning` when it does not fit,
  two `bool` operands give `int64`, and the result has the dtype `a + b` would have.
- **Evaluation.** Kernels are written for `float64`. By default a `float32` result is the
  `float64` value rounded once, so it is within 0.5 float32 ULP plus the `float64` error. A
  function may instead have `float32` kernels of its own (section 3): float32 elements in and
  out, approximations of float32 accuracy in `float64` arithmetic, and no branches, table lookups
  or calls, so that their loops vectorize with the domain count fused in (its bounds rounded
  inward to float32). The driver takes them when every argument and result is `float32`; their
  contract entries carry `tolerance_ulp_float32`, the largest error measured in float32 ULP,
  rounded up, at most 2.
- **Kernels.** Every function has batched C++ kernels in `cpp/special/special.hpp`, the API for
  upper layers: the same name and argument order as the Python function, contiguous `float64`
  inputs and outputs, the element count, the options, and a `DomainCount` for AccuracyWarning.
  Multi-result functions (`fresnel`, `jacobi_elliptic`, `log_gamma(return_sign=True)`) evaluate
  their kernel once per element for all results and return the named tuples `Fresnel(S, C)`,
  `JacobiElliptic(sn, cn, dn)` and `LogGamma(sign, log_abs_gamma)` of `pyst.special.results`;
  with `out=` they return the given tuple of arrays. Each batched kernel is defined next to its
  scalar kernel so that the scalar kernel inlines into the loop; the interface leaves room for
  vectorized loops. Scalar kernels stay callable for code with loops of its own.
- **Scalars.** When every argument is a Python number, the binding calls the batched kernel on one
  element and returns a Python float (a named tuple for several results), without creating
  arrays.
- **Arrays.** The drivers of `cpp/special/driver.hpp` evaluate a batched kernel over the broadcast
  shape in the deterministic blocks of `strided_loop`. Runs of contiguous `float64` (`float32`
  for a float32 kernel) go to the kernel directly; other dtypes, strides and broadcast arguments are converted on load into
  buffers of 256 elements (foundation section 3), and `float32` results are stored rounded once,
  so no full temporary is built. An argument that overlaps a result other than element for
  element is copied first. The bindings release the GIL above 2¹⁴ elements
  (`maybe_without_gil`).
- **Call entries.** Every function is registered by the shared call layer (foundation section
  6): a CPython built-in with the fast-call convention whose arguments are read by the one
  argument reader, with the signature and defaults of its annotations. `erf` carries a fast path
  that evaluates a Python float inside its guaranteed domain on the kernel directly and leaves
  every other call to the general path.
- **Small calls.** Arrays are borrowed from their Python objects and numbers enter as
  zero-dimensional arrays over stack elements. When every operand is contiguous or a single
  element and the work is serial, the driver hands the operands to the kernel in place (single
  elements repeated in a buffer, other dtypes converted per chunk) without building the geometry
  of the general loop.
- **Parallel blocks.** Each binding states the measured time of one element on its benchmark
  arguments (in units of one addition, 0.2 ns, as for `strided_loop`). A loop that coalesces to
  one dimension is cut into blocks of about 2¹⁶ / cost elements, at least 64, and runs in
  parallel above 2¹⁸ units of work (about 50 µs; handing blocks to the pool costs 10 to 20 µs),
  so that kernels of microseconds spread over the threads from a few hundred elements on; other
  shapes go to `strided_loop` with the cost. Elements are evaluated alone, so the blocks never
  change a result.
- **Building blocks** (`kernels.hpp`): piecewise polynomials are evaluated branch-free (the piece
  is the count of break points below the argument, or for five pieces and more the piece of the
  argument's cell in a grid of the smallest gap between break points, corrected by one comparison
  with each of its break points, both comparisons evaluated; breaks uniform from 0 with a
  power-of-two width need neither the grid nor the correction) by Horner's rule, or Estrin's
  where the error budget has room; `sincos_shifted(x, m)` gives
  `sin` and `cos` of `x − mπ/4` within about one ULP by Cody and Waite's reduction with the shift
  inside it, and `sincos_modulus` the same reduction without the double-double remainder, within
  about one ulp of 1, for terms measured against a modulus or added to larger ones; both have a
  branch-free form below 2¹⁸π; `log_ext` and `exp_ext` carry about 70 bits (an 8-bit reciprocal
  table that makes the reduced argument of the logarithm exact; the 2^(j/64) table of `exp_dd`),
  enough for a float64 result within 0.51 ULP where the full double-double is not needed;
  `exp_inline` is a float64 exponential within about 0.52 ULP for |t| ≤ 708 that inlines into the
  loops. The domain test of AccuracyWarning is always inlined.
- **Branches.** With random arguments a mispredicted branch costs about the whole latency of a
  kernel, since the next elements cannot overlap it. Kernels whose forms are cheap evaluate both
  and select (erf, erfc, logistic); kernels with expensive forms split the elements of a block
  by their branch first, without a branch, and run each part in a loop of its own (erfc_inv, whose
  tails then take the logarithm for the whole part before the fit); and a kernel built around one library call evaluates its polynomials for a block first and the calls
  afterwards (`batch_two_pass`), since the call clobbers the registers that hold their constants;
  the same two passes let the long dependency chains of the gamma ratios and of the beta_inc plans
  overlap across elements. Kernels that combine fits in t = 1/x with a sine and cosine (J and Y of
  orders 0 and 1, Si, Ci) form t, the piece of t and the sine and cosine for a block first, in a
  loop without branches that vectorizes, and the fits afterwards, whose coefficient loads then no
  longer wait on the division and the piece.
- **`out=`** (exact shape and dtype, writeable) receives the result; for several results it is a
  tuple of arrays, one per result, that do not share memory.
- **Outside the mathematical domain** a kernel returns `nan`, with no warning.
- **AccuracyWarning.** Each function has a guaranteed domain: the union of the boxes of its entries
  in `contracts/special.toml`, converted to C++ at build time (`tools/contract_domains.py`), so the
  contract is the single source of the domain. An element is counted when all its arguments are
  finite, its result is not `nan`, and it lies in no box; an element of a multi-result function is
  counted once when some result lies outside its own domain. Infinite results count like finite
  ones, so an overflow outside the guaranteed domain warns. Exact infinite limits (poles and
  limits such as `logit(0)`, `gamma(0)`, `bessel_k(nu, 0)`) are boxes of entries with
  `reference = "exact"`, which have no reference values; tests check that they are infinite and
  silent. Results that underflow to zero or to subnormal numbers warn outside the domain. The
  check is one comparison per bound and argument, fused into the kernel loop.
- Options with a default are keyword-only (conventions section 1), including the amplitude `phi`
  of the elliptic integrals and the Hurwitz parameter `q` of `zeta`: a default makes them options,
  and their absence selects another mode (the complete integral, the Riemann function). Their
  contract entries name them in `keyword_inputs`, and the accuracy tools pass them by keyword.

## 2. Polynomial coefficients

- Coefficients are generated with ball arithmetic by `tools/approx.py` from
  `cpp/special/approx.toml` into the committed file `cpp/special/approx.inc` (the constants of the
  shared double-double arithmetic come from `cpp/base/approx.toml` the same way); no coefficient
  comes from another library. Each entry is a piecewise polynomial in `s = (t − mid) · scale` on
  `[−1, 1]` per interval: the Chebyshev interpolant of the smallest degree whose relative error is
  below 1e-18 before rounding, written in the monomial basis and evaluated by Horner's rule with
  fused multiply-adds.
- Interval end points are dyadic numbers, so `mid` and `scale` are exact.

## 3. Numerically stable helpers

| Function | Algorithm |
|---|---|
| `logistic(x)` | `1 / (1 + e)` for x ≥ 0, `e / (1 + e)` otherwise, with `e = exp(−|x|)` (`exp_inline` up to |x| = 708) and the numerator selected without a branch |
| `logit(p)` | `log(r_hi) + d` for `r = p / (1 − p) = r_hi (1 + d)`, with `1 − p` exact as a pair and d from the exact residual; near p = 1/2 the logarithm of r_hi keeps its relative accuracy, so no branch is needed; `nan` outside [0, 1] |
| `softplus(x)` | `x + log1p(exp(−x))` for x > 0, `log1p(exp(x))` otherwise |
| `log_add_exp(x, y)` | `m + log1p(exp(−|x − y|))` with `m = max(x, y)`; equal infinities return themselves. For finite arguments at most 708 apart, `exp_inline` and `log1p_ext` (below), the sum with m formed exactly and rounded once; the library's functions elsewhere |
| `log_sub_exp(x, y)` | `x + log w` with `w = 1 − e^d`, `d = y − x`; `−inf` for x = y, `nan` for x < y. For −708 ≤ d ≤ −2⁻¹⁰⁰⁰, inline and without a branch: `e^d = 2^n (T + c)` with the reduction of `exp_inline`, `w = (1 − 2^n T) − 2^n c` as a double-double with the first difference split exactly (about 2⁻⁶⁰ relative where w is not small; where it is, |log w| > 4 absorbs its 2⁻⁵³), `log w` by `log1p_ext`'s steps applied to w, or for `e^d < 2⁻⁹` its series of `log1p(u)`, `u = w − 1` exact, and the sum with x rounded once; two elements at a time in NEON lanes. Elsewhere `x + log(−expm1(d))` when `d > −log 2`, `x + log1p(−exp(d))` otherwise |
| `x_log_y(x, y)`, `x_log1p_y(x, y)` | `0` when x = 0 and y is not `nan`, otherwise `x · log(y)` and `x · log1p(y)`: for finite x and normal y (−1 < y < 2¹⁰²³ for log1p), the double-double of `log_ext` (`log1p_ext`) times x, rounded once by a fused multiply-add; the library's functions elsewhere |
| `gcd(a, b)`, `lcm(a, b)` | Integers and `bool`, cast like the operators (section 1). Arrays: Euclid's algorithm on the absolute values of eight pairs at once, in one loop whose only branch is its shared exit (the division of this machine finishes early on small quotients, and the eight chains overlap; a finished pair divides a by `a | 1`, a quotient finished at once). Single values: Stein's binary steps; where they are 4 or more bits apart, or the smaller u is at most 64, one Euclidean step first (the larger modulo u), then a table for u ≤ 64 and a loop of fixed length `bit_width(u)` up to 16 bits. `lcm = |a / gcd · b|`, `0` when either is 0. Results wrap like integer arithmetic (conventions section 3), so `gcd(INT64_MIN, 0)` is `INT64_MIN` |

- **float32 kernels.** `logistic`, `logit`, `softplus`, `gamma` and `log_gamma` (section 5) have
  their own, within 1 float32 ULP:
  `exp_short` (e^t by t = k log 2 + r and Taylor's series to r^8, 2^k from its exponent bits) and
  `log_short` (u = 2^k m with m in [sqrt(1/2), sqrt(2)) from the bits of u, and
  log m = 2 atanh((m − 1) / (m + 1)) to the 13th power), both with relative errors below 1e-9;
  `logit` takes the logarithm of the ratio p / (1 − p), whose denominator is exact for float32 p,
  and `softplus` adds the rounding of 1 + e to `log_short(1 + e)` to first order.
- `log1p_ext(u)`: `1 + u = s + d` exactly, log_ext's reduction of s and d / s to first order;
  for |u| < 2⁻⁹, where log_ext's absolute error would not be small against the result, the
  reduction is replaced without a branch by r = u with no exponent or table term, so that the same
  polynomial is the series of log1p. `log_add_exp`, `log_sub_exp`, `x_log_y` and `x_log1p_y` evaluate two
  elements at a time in the lanes of NEON vectors (`log_ext_pair`, `log1p_ext_pair`, with the
  scalar bits) where both lie in the inline range.
- Contracts: `log_add_exp` and `log_sub_exp` are guaranteed on the whole plane; where the result
  crosses zero the error is divided by the condition number (process section 5.2).

## 4. Error functions

- `erf(x)`: `x · P(x²)` for |x| < 0.5, otherwise `±(1 − erfc(|x|))`.
- `erfc(x)`: `1 − erf(x)` for |x| < 0.5. For x ≥ 0.5, `exp(−x²) · erfcx(x)` with `x²` split
  exactly into `h + l` by a fused multiply-add and `exp(−x²) = exp(−h) · (1 − l)`. For x ≤ −0.5,
  `2 − erfc(−x)`.
- `erfcx(x) = exp(x²) erfc(x)` (`erfc(x, scaled=True)`): piecewise polynomials on [0.5, 12), the
  asymptotic series `1 / (x√π) · Σ (−1)ⁿ (2n − 1)!! / (2x²)ⁿ` (14 terms) from 12 on, and
  `exp(x²) (1 − erf(x))` below 0.5. For x < 0, `2 exp(x²) − erfcx(−x)`, which overflows to `inf`
  below about −26.6.
- `dawson(x)`: `x · P(x²)` for |x| < 1, piecewise polynomials on [1, 16), and the asymptotic series
  `1 / (2x) · Σ (2n − 1)!! / (2x²)ⁿ` from 16 on; odd.
- `erf_inv(y)`: `y · P(w)` with `w = −log1p(−y²)` for |y| < 7/8; otherwise `±erfc_inv(1 − |y|)`
  (`1 − |y|` is exact). `±1` give `±inf`; outside [−1, 1] `nan`.
- `erfc_inv(q)`: for q ≤ 1/8 a piecewise polynomial in `u = sqrt(−log(q (2 − q)))`, valid down to
  the smallest subnormal; for q ≥ 15/8, `−erfc_inv(2 − q)` (exact difference). In between,
  `erf_inv(1 − q)` with `1 − q = y + e` split exactly and `e` applied to first order through the
  derivative `√π/2 · exp(x²)`. `0` and `2` give `±inf`; outside [0, 2] `nan`.
- `erfc(x)` for x ≥ 0.5 fuses the factor `1 − l` into `erfcx(x) · (1 − l)` with one fused
  multiply-add. `exp(−h)` is `exp_inline` (`exp_inline_times` for erfc, whose tail reaches the
  subnormal range and is scaled in two halves so that it rounds once), which inlines and overlaps
  the fit of erfcx; erf evaluates that fit by Estrin's scheme, erfc by Horner's rule on the lower
  and upper halves of the coefficients, the upper half times `s⁸` added last (`Scheme::Split`: half
  the dependency chain, within the 3 ULP of erfc, which Estrin's scheme exceeds). Arrays evaluate
  both forms and select; a single value branches on |x| < 1/2, with the same bits. erfc's arrays
  take two elements per NEON vector where every element of a block lies below 12 in magnitude,
  each lane reading the coefficients of its own piece, in the operations of the scalar form.

## 5. Gamma family

- **Double-double kernels.** `exp_dd` reduces by `k log 2 / 2048` and multiplies the
  double-double tables of `2^(j/64)` and `2^(j/2048)` (generated by `tools/approx.py`) by `expm1`
  of the reduced argument, `|r| ≤ log 2 / 4096`, from four terms; `log_dd` takes one Newton step on
  `exp_dd`. They give about 100 bits wherever a float64 result depends on an intermediate of large
  magnitude.
- **log Γ with about 70 bits** (`lgamma_ext`, 0 < z < 2⁵²): for z ≥ 8,
  `(z − ½) log_ext(z) − z + ½ log 2π + μ(z)` with `μ = 1/(12z) + T(1/z²)/z³`, the leading term in
  double-double and T fitted; below 8 the upward shift with the product in double-double. Its
  absolute error is below `2·10⁻²¹ (z + 8) + 10⁻²⁰`.
- **log Γ in double-double** (`lgamma_dd`, z > 0): for z ≥ 8, Stirling's series
  `(z − ½) log z − z + ½ log 2π + μ(z)` with the leading remainder term `1/(12z)` in
  double-double and the next 19 terms in float64; below 8, the upward shift
  `log Γ(z + k) − log(z (z + 1) ⋯ (z + k − 1))` with the product in double-double.
- `sinpi`, `cospi`: exact reduction to |r| ≤ 1/4 and a quadrant, then `r · P(r²)` and `P(r²)`.
- `gamma(x)`: exact factorials at integers up to 23; a piecewise polynomial on [1, 8);
  `Γ(x + 1)/x` below 1; from 8 to the overflow at 171.62 `exp_ext` of the Taylor series of
  log Γ at the nearest integer n, `log Γ(n) + ψ(n) f + f² P(f)` with f = x − n exact, log Γ(n)
  and ψ(n) as double-doubles and the 12 coefficients of P tabulated per n (`lgamma_table`: an
  absolute error below 10⁻¹⁷, so the result is within 0.51 ULP; `reciprocal_gamma` takes its
  negative up to 171). `log_gamma` takes the same Taylor series from 8 to 172.5 (its absolute
  error is below 0.1 ULP of log Γ(8), and its chains are shorter than Stirling's sum), then
  Stirling's sum with `log_ext` and the remainder `μ(x) = P(1/x²)/x` fitted up to 2⁵². The
  positive path is inlined into the batched loop and
  the rest is out of line. For x < 0 the
  reflection `π / (sin(πx) Γ(1 − x))` with `1 − x` split exactly and its low part applied through
  `digamma`, or the same formula in logarithms below −170. Poles give `nan`, `±0` give `±inf`.
- float32 `gamma` and `log_gamma` for positive finite x (other arguments take the float64 kernels,
  rounded once): below 4, Γ(x) = p / (s (1 + q)) with x reduced exactly to t in [1, 2),
  1/Γ(t) = 1 + q, q = a (1 − a) P(a) for a = t − 1 (a fit of float32 accuracy with both zeros
  factored out, so that the ratio stays within a few float64 roundings of its distance from 1
  next to the zeros of log Γ), p the up to two factors t (t + 1) and s = x below 1; log Γ is
  `log_short` of that ratio. From 4 on, Stirling's series to 1/x⁷ with `log_short(x)`, and Γ its
  `exp_short` (from 36 on, where the float32 result overflows, that of 36). Measured within 0.53
  float32 ULP.
- `log_gamma(x)`: dedicated factors `(x − 1) P(x)` and `(x − 2) P(x)` around the zeros at 1 and 2,
  `log Γ(x + 1) − log |x|` for −1/2 < x < 1/2, `log` of the polynomial up to 8, `lgamma_dd`
  beyond, and below −1/2 the reflection `log π − log |sin πx| − log Γ(1 − x)` in double-double,
  with the sine from its Taylor series at the exactly reduced argument (a float64 sine would cost
  several ULP where |Γ| has its minima between the poles). Poles give `inf`. Next to every pole
  log |Γ| crosses zero, so the contract on the negative axis divides the error by the condition
  number `|x ψ(x) / log |Γ(x)||`. `return_sign=True` returns
  `pyst.special.results.LogGamma(sign, log_abs_gamma)`, in the order of `pyst.linalg.logdet`.
- `reciprocal_gamma(x)`: `1/Γ(x)` for x > 0 (`x / Γ(1 + x)` below 1 and `1 / Γ(x)` up to 8 from
  `gamma_fine` as double-doubles, double-double beyond 171), the Gamma ratio below for
  −256 ≤ x < 0, and below that `sin(πx) Γ(1 − x) / π` in double-double logarithms (the product
  is finite down to about −171.09, and next to the poles down to about −177), exactly 0 at the
  poles.
- **Gamma ratios** (`GammaRatio`, for `pochhammer`, `beta`, `log_beta`, `binomial` and
  `reciprocal_gamma` with every argument within 2⁻³⁰⁰ ≤ |z| ≤ 256 off the poles): arguments from
  8 on add Stirling's sum to an exponent, its large parts `(z − ½) log_ext(z)` and z collected
  with their rounding errors (about 70 bits); arguments in (0, 8) multiply double-double products
  by `gamma_fine` (pieces of width 1/4 on [1, 8) whose constant term is Γ at the centre as a
  double-double and whose sum is left unrounded, within 0.3 ULP; `Γ(1 + z)/z` below 1; the low
  part of z enters through the argument of the polynomial); negative arguments by the reflection
  with `sin(πz)` reduced exactly. No shift products are needed; the value `(n/d) exp(e)` is
  rounded once, and folds `log(n/d)` into the exponent where `exp(e)` alone would leave the range.
  The batched kernels form the ratios of a block of 64 elements first and their exponentials in a
  second pass, so that the two dependency chains overlap across elements.
- `polygamma(0, x)` (digamma): `(x − x₀) P(x)` around the positive zero `x₀` (stored as a
  double-double, so `x − x₀` keeps its relative accuracy), polynomials on [2, 10), the asymptotic
  series beyond (9 terms: the next is below 3·10⁻¹⁹ of the result), `ψ(x + 1) − 1/x` below 1
  with the shift selected without a branch, and the reflection `ψ(1 − x) − π cot(πx)` for x < 0.
  The positive path is inlined into the batched loop.
  For n ≥ 1, `(−1)ⁿ⁺¹ n! ζ(n + 1, x)`, shifted to positive x by the recurrence (`nan` where that takes more than 10⁷ terms).
  On the negative axis digamma has a zero between every two poles; its contract there divides the
  error by the condition number `|x ψ′(x) / ψ(x)|`.
- `zeta(s, q)`: Euler–Maclaurin summation with direct terms up to `a ≥ 8.5 + 0.36 s` (each
  power corrected to first order for the rounding of its base) and the Bernoulli tail: there its
  30 terms, of relative size about `2 (s − 1) (s)₂ⱼ₋₁ / (2πa)²ʲ`, fall below 10⁻¹⁹ of the
  leading term (the smallest such a, found in 40-digit arithmetic, is 7.75 at s = 2 and 42.75 at
  s = 100); a direct term costs some 30 tail terms; for q = 1, the
  entire function `(s − 1) ζ(s)` as a piecewise polynomial on [−1, 1.5], `1 + (ζ(s) − 1)` with
  `ζ(s) − 1` fitted up to 4 and `(ζ(s) − 1) 2ˢ` fitted up to 64, `1 + 2⁻ˢ + 3⁻ˢ` beyond, and the
  functional equation in double-double logarithms below −1. The powers of the direct terms and
  of the tail come from `log_ext` and `exp_ext`; the direct terms two at a time, the two powers in
  the lanes of one vector (the scalar functions take a lane with a subnormal base or a result
  beyond the normal range), and are added one by one in their order.
- `pochhammer(x, m)`: the product in double-double for integer 1 ≤ m ≤ 64; for x and x + m ≥ 8
  the difference of the Stirling series written without cancellation,
  `(x − ½) log1p(m/x) + m log(x + m) − m + μ(x + m) − μ(x)`, in double-double; otherwise a
  difference of `log |Γ|` in double-double with signs. Both arguments at poles give the ratio of
  residues; only x at a pole gives 0; only x + m at a pole gives `nan`. Where the Gamma ratio
  serves, it gives `Γ(x + m) / Γ(x)`; elsewhere for |x| and |x + m| at most 256, the difference of
  `log |Γ|` comes from `lgamma_ext` and `exp_ext`.
- `beta`, `log_beta`: `log Γ(min) − log poch(max, min)` (the formula above) when the larger
  argument is at least 8, else a sum of `log |Γ|` in double-double; the result is the
  double-double exponential. Where the Gamma ratio serves, `beta` is its value; `log_beta` takes
  `log_ext(n/d) + e` where its error bound is below 2 ULP of the result, else the same ratio with
  the arguments below 8 shifted upwards by exact double-double products (about 70 bits) where
  that bound is below 2⁻⁵⁶ of the result, else the double-double sum. Elsewhere for |a|, |b| and
  |a + b| at most 256 the sum comes from `lgamma_ext` (and `exp_ext` for `beta`). `binomial`
  takes the Gamma ratio and then the 70-bit sum likewise.
- `binomial(n, k)`: exact multiplicative evaluation in 128-bit integers for integer arguments
  while the value fits 64 bits, `(−1)ᵏ C(k − n − 1, k)` for negative integers n, otherwise
  `Γ(n + 1) / (Γ(k + 1) Γ(n − k + 1))` in double-double logarithms (0 where a denominator Γ has a
  pole).

## 6. Incomplete gamma

- `gamma_inc(a, x)` returns P and, with `upper=True`, Q, each with its own relative accuracy, in
  float64 arithmetic:
  - the prefix `xᵃ e⁻ˣ / Γ(a + 1)` has a 70-bit exponent summed with exact additions of its large
    parts: `a log_ext(x) − x` divided by Γ(1 + a) (from `1 + a (1 − a) P(a)` below 1, a fit of Γ
    below 8) and from 8 on the Stirling form `a log(x / a) + a − x − μ(a) − ½ log(2πa)`; beyond
    a = 1000 the double-double prefix. The product is rounded once, also below the normal range;
  - a ≥ 20 and |x − a| ≤ 0.4a: Temme's uniform expansion (DLMF 8.12), the smaller of P and Q as
    `e^(−aη²/2) (erfcx(|y|)/2 ± S/√(2πa))`, `y = η √(a/2)`, `S = Σ c_k(η) a⁻ᵏ` with c₀ … c₁₂
    generated in exact rationals by `tools/approx.py` (the first omitted term is below 10⁻¹⁸),
    η from `(μ − log1p μ)/μ²` fitted, and the larger one as 1 minus it;
  - x ≥ max(a, 5/2), for Q from a − 1 on: Legendre's continued fraction for Q, P = 1 − Q. Forward
    evaluation compounds the rounding of every level (about 10 ULP after 30), so a float64 pass
    over the denominators finds the level, from `|A_n B_(n−1) − A_(n−1) B_n| = |a₁ ⋯ a_n|` against
    the convergent `b₀ + a₁/(b₁ + a₂/b₂)`, which the value exceeds by at least 0.998, with the rest
    bounded by `1 + √(n/x)` times the last difference; the fraction is then evaluated backward from
    that level, which damps the rounding of each level;
  - below: P by its power series with float64 terms, two or four sharing one division, and a
    compensated sum (the roundings of the terms weigh little against those of the additions);
    Q = 1 − P, from the series with its terms compensated as well and summed to 10⁻²² where Q is
    not small (its error is then below 2⁻⁵⁶ of Q), otherwise from the fraction;
  - a < 1 and x < 1/2: Q by Gautschi's form `u − xᵃ/Γ(1 + a) · Σₙ≥₁ (−1)ⁿ a xⁿ / (n! (a + n))`.
- `gamma_inc_inv(a, p)` solves for the smaller of P and Q (`1 − p` is exact for p ≥ 1/2). The start
  is the Cornish–Fisher expansion of DiDonato and Morris in the normal quantile of p (within
  about 10⁻⁴ for |z| < √a, a ≥ 3), Wilson–Hilferty beyond, or, where the root is below 1, two
  Newton steps on the series of P from its leading term. Each step solves the Taylor polynomial
  of degree 4 of `h(u) = log F(eᵘ) − log t`: with `F''/F' = (a − 1)/x − 1`, `h'' = h' c`,
  `c = a − x − h'` and `c' = −x − h''`, so every derivative follows without an evaluation. The
  iteration ends when the next term of the polynomial and the rounding of the slope are below
  2⁻⁵⁸ (the slope comes from float64 logarithms, or from the 70-bit prefix where only its rounding
  stands in the way), so one evaluation usually suffices. Each evaluation states a bound of its
  relative error; where that bound divided by the condition `x F'/F` of the root exceeds an ULP,
  the next evaluations take P to about 2⁻⁶⁶ (the 70-bit prefix with log Γ(1 + a) computed once,
  the compensated series), and where even that does not suffice, double-double residuals
  (the series and the fraction in double-double, Gautschi's form with `expm1` by its Taylor series
  and `log Γ(1 + a)` by its ζ series below a = 10⁻³). Bisection takes the geometric mean as
  `√u √v` where the product of the ends underflows. Roots below the smallest subnormal number
  are 0.
- Contracts: P within 3 ULP, Q within 4 (both limited by Temme's expansion), the inverses within 1
  and 2 ULP.
- References: P comes from a certified series in the reference generator (flint's lower
  incomplete gamma is unreliable for large a); inverses are `arb-root` references, the float64
  nearest to the root found by bisection over float64 bit patterns.

## 7. Incomplete beta

- **Float64 path** (a, b in [10⁻³, 10⁵], 0 < x < 1). The side with `λ = a y − b x ≥ 0` (x at
  most the mean; otherwise `I_y(b, a) = 1 − I_x(a, b)`) is evaluated by DiDonato and Morris's
  power series (BPSER) where `b x ≤ 0.7` and `x ≤ 0.2`, else by their continued fraction (BFRAC)
  in float64: the forward recurrence of the convergents (rescaled by powers of two) finds the
  number of steps, at most 64 (256 for the inverse), and the value is evaluated backward from an
  eighth further down, where the roundings are damped (about 2 ULP against up to 6 forward). The
  series enters as `1 + a s` with `a s` exact, so its rounding shrinks with a.
- Its prefix `xᵃ yᵇ / (d B(a, b))` keeps about 70 bits: `log_ext` of x and y, and
  `−log B(a, b)` from Stirling's series after exact shifts of a, b and a + b to [8, 9) (the
  terms −z cancel up to the integer shifts; the shift products multiply `exp_ext` as their
  ratio). The parts of a and b run in the two lanes of NEON vectors. The batched kernel computes
  the prefixes of a block of 32 elements before their series and fractions, whose loop exits are
  hard to predict.
- Where `1 − T` is wanted, it is taken when the error bound of T stays within one ULP of `1 − T`;
  otherwise the other side is evaluated directly (the backward fraction keeps its accuracy a little
  beyond the mean), or, where the fraction does not converge, the power series of the side whose
  first parameter is small. Everything else (prefixes below e⁻⁷⁰⁰, other parameters, the rare
  failures) takes the double-double path below. Sweep maxima: 4 ULP for I and 1 − I.
- `beta_inc_inv` iterates as below on residuals from the float64 path, with B formed once and
  the derivative in float64; the start also chooses the unknown (z or 1 − z), checked at 1/2 once
  when a step crosses it. While the predicted next Halley step `step³ (curvature/2)²` exceeds
  10⁻⁵, the evaluation is cheap (float64 prefix, series and fraction stopped at 2⁻³⁶); a full
  evaluation with a step below 10⁻⁶ ends it. Its sweep maximum stays 1 ULP.
- **Double-double path.** The prefix `xᵃ (1 − x)ᵇ / (a B(a, b))` is a double-double exponential of
  `a log x + b log(1 − x) − log a − log B(a, b)`, every term in double-double, with `1 − x`
  formed exactly by `two_sum`.
- `beta_inc(a, b, x)` evaluates the continued fraction of I (modified Lentz in double-double) for
  x below the mean a/(a + b), and 1 − I from it; above, the same fraction for
  `I_(1−x)(b, a) = 1 − I_x(a, b)` with `1 − x` exact, and I = 1 minus it. The fraction stops at
  a relative change of 1e-20; below the mean I lies close to 1 for small a, and when it exceeds
  0.999 the fraction runs on to 1e-30 so that 1 − I keeps its digits. For a + b ≤ 256 and a
  result that is not wanted as 1 − I, the prefix comes from `log_ext`, `lgamma_ext` and
  `exp_ext_dd` (about 70 bits) and multiplies the fraction. `log a` in the prefix is a
  double-double for a ≥ 10⁵, and for a ≥ 8 when b ≤ 10⁻⁶ (in float64 it costs about
  |log a|/2 ULP, which reaches 4 ULP there).
- For a ≤ 10⁻⁶, x ≤ 1/2 and b x ≤ 1, 1 − I comes from the series in powers of a (DLMF 8.17.7;
  DiDonato and Morris's APSER is its first-order form): with I = xᵃ G (1 + a S),
  `G = Γ(a + b) / (Γ(1 + a) Γ(b))`, `S = Σₙ≥₁ (1 − b)ₙ xⁿ / (n! (n + a))`,
  `1 − I = −expm1(L) − e^L a S`, `L = a log x + log G` and
  `log G = −log1p(a/b) + a (ψ(1 + b) + γ) + a²/2 (ψ′(1 + b) − ζ(2)) + a³/6 (ψ″(1 + b) + 2ζ(3))`
  (the neglected terms are below 10⁻²⁴ a). 1 − I is about a E₁(b x) there, far below the
  rounding of I, and the continued fraction of `I_(1−x)(b, a)` converges only for b x > 1. ψ
  comes from its asymptotic series after an upward shift to 16, in double-double, since
  `log x + ψ(1 + b)` cancels for b x near 1.
- `beta_inc_inv(a, b, p)` solves `I_z(α, β) = t` with `t ≤ 1/2`, where `z = x` or, through the
  symmetry, `z = 1 − x` with the parameters swapped. The unknown is z when the root is at most
  1/2 (I at 1/2 is at least t) and `w = 1 − z` otherwise, so it is never close to 1. The start is
  the lower-tail term `z^α / (α B)` in double-double when it is small (it is returned as the answer
  below the normal range), else Majumder and Bhattacharjee (AS 109) for α, β > 1; then Newton's
  method with Halley's correction on `log F` against `log u` inside a bracket, bisecting where
  the derivative underflows, with 70-bit and then double-double residuals as for the incomplete
  gamma.
- References come from flint's regularized `beta_lower`, evaluated on the smaller side (the
  larger one is 1 minus it): recovering a tiny value as 1 minus something close to 1 would need
  as many bits as it has leading zeros. Inverse references search the bracket [0, 1].

## 8. Exponential, sine, cosine and Fresnel integrals, Lambert W

- `ei(x)`: `γ + log x + x P(x)` below 1/4, `(x − x₀) P(x)` around the zero `x₀` (a
  double-double), `eˣ/x · P(x)` up to 64 and the asymptotic series `eˣ/x Σ n!/xⁿ` (22 terms)
  beyond, with `eˣ/x` in double-double above 700. For x < 0, `−E₁(−x)`.
- `en(n, x)`: `E₀ = e⁻ˣ/x`; E₁ by `−γ − log x + x P(x)` below 1/2, `e⁻ˣ/x · P(x)` up to 64 and
  its asymptotic series. For 2 ≤ n ≤ 64 with x ≤ 1 or n − 1 ≥ e x, the forward recurrence
  `E_(k+1) = (e⁻ˣ − x E_k)/k` from E₁ in float64: a relative error of E_k reaches E_n times about
  `∏ x/j` over k ≤ j < n, at most 1 from j ≥ x on and below 1 for the whole chain where
  `x^(n−1)/(n−1)! ≤ (e x/(n − 1))^(n−1) ≤ 1`. Otherwise, for 1 < x < 700, the continued
  fraction of `eˣ E_n` evaluated backward in float64 as the ratio of the solutions of its
  three-term recurrence (one fused multiply-add per term on the dependency chain, powers of two
  keep the values in range), with the number of terms from a table in half octaves of x: the most
  any order up to 1000 needs for a truncation error below 5·10⁻¹⁸ (119 terms just above x = 1,
  11 from 64 on). Orders above 64 with x ≤ 1 take the power series in double-double (it cancels by
  at most `e^(2x) (x + n)`), and x ≥ 700 Legendre's continued fraction of `Γ(1 − n, x)` (the one
  of Q(a, x)) by the modified Lentz method in double-double, times `e⁻ˣ` with one rounding.
- `si`, `ci`: `x P(x²)` and `γ + log x + x² P(x²)` below 2; from 2 on the auxiliary functions,
  `Si = π/2 − f cos x − g sin x` and `Ci = f sin x − g cos x`, with `x f` and `x² g` fitted in
  `t = 1/x` on 32 pieces of width 1/64 up to x = ∞ (Estrin's scheme), and `sin x`, `cos x` from
  `sincos_modulus`: their absolute error of about one ulp of 1 lies below the rounding of π/2 in Si
  and of the envelope in Ci. Starting at 2 keeps the zero of Ci at 3.38 out of the
  cancelling small-x form. Ci oscillates, so its contract measures the error against the
  envelope `|Ci(x)| + 1/(1 + x)`.
- `fresnel(x)` returns `Fresnel(S, C)`: `x³ P(x⁴)` and `x P(x⁴)` below 2 (powers in double-double), then
  the auxiliary functions with θ = πx²/2: `S = 1/2 − f cos θ − g sin θ`,
  `C = 1/2 + f sin θ − g cos θ`. `x²/2` is formed exactly and `sin(πz)`, `cos(πz)` of a
  double-double are reduced exactly, including the parity of integer parts between 2⁵² and 2⁵³.
- `lambert_w(x, branch=0)`: near the branch point (`|p| < 1/2`, `p = ±sqrt(2(e x + 1))` with
  `e x + 1` in double-double) the unknown is `v = 1 + W`, solved by Newton's method on
  `(v − 1) eᵛ + 1 = e x + 1`, a series without constant or linear term, so v keeps its relative
  accuracy; elsewhere the series in x near 0, a logarithmic start and the third-order iteration of
  Fritsch, Shafer and Crowley, with `log(x/w)` as `log|x| − log|w|` for subnormal x.

## 9. Elliptic integrals and Jacobi's functions

- Carlson's R_F, R_D, R_J by duplication (Carlson 1995): steps until every relative deviation is
  below 8·10⁻⁴, then the series of DLMF 19.36.1 and 19.36.2, whose neglected sixth-order terms
  are about 10⁻¹⁹. The deviations are formed from the original arguments,
  `A_m − x_m = 4⁻ᵐ (A₀ − x₀)`.
- R_J sums the terms `R_C(α, β)`, `α = (p (√x + √y + √z) + √(xyz))²`, `β = p (p + λ)²`, two
  positive arguments; Carlson's later form `R_C(1, 1 + e)` cancels in `1 + e` when p is small.
  While the largest nonzero argument is at most 2²⁴ times the smallest, the duplication runs in
  float64 with the terms summed with their rounding errors (`two_sum`), and once
  `|1 − β/α| ≤ 1/16` the term is `F(1 − β/α)/√α`, `F(t) = Σ tᵏ/(2k + 1)` (14 terms), whose
  rounded argument enters only to first order; the terms lie off the dependency chain of the
  duplication. Beyond that spread, and for the principal value, the duplication runs in
  double-double (very unequal arguments need hundreds of steps). For p < 0
  the principal value follows from R_J at `q = y + (z − y)(y − x)/(y − p) > 0` (x ≤ y ≤ z):
  `(y − p) R_J(p) = (q − y) R_J(q) − 3 R_F + 3 √y R_C(xz, pq)`, combined in double-double with
  R_F in double-double. Arguments beyond 2^±300 (up to 10⁶⁰⁰ apart) take a scaled form of the
  same duplication: the term is `R_C(r², p) / (p + λ)` with `r = α^(1/2) / (p + λ)` formed
  without products of three arguments, the arguments are scaled up by 4¹⁰⁰ whenever their mean
  falls below 2⁻¹⁰⁰ (`R_J(4ʲ v) = 8⁻ʲ R_J(v)`), the weights of the terms and deviations are
  powers of two kept as exponents, and the sum is rounded into the float64 range once.
- R_C uses `atan` and `atanh` or `acosh` forms, never `acos(sqrt(x/y))`, which loses its accuracy
  as x approaches y.
- R_G from R_F and R_D with the middle argument as z, so that all terms are non-negative
  (DLMF 19.21.10); arguments beyond 2^±200 are scaled by a power of 4 first (R_G is homogeneous
  of degree 1/2), so that the products of the formula neither overflow nor underflow.
- `elliptic_k(m)`, `elliptic_e(m)` in float64: fits of K and E for 0 ≤ m < 7/8, and closer to 1,
  with `p = 1 − m`, `K = P(p) − log(p) K(p)/π` and `E = P(p) − p log(p) Q(p)`, P and Q analytic
  fits and all terms positive (fits from 2F1 by `tools/approx.py`). For m < 0 the imaginary-modulus
  transformation (DLMF 19.7.5) `K(m) = K(m′)/√(1 − m)`, `E(m) = √(1 − m) E(m′)`,
  `m′ = −m/(1 − m)`, `1 − m′ = 1/(1 − m)`, with the rounding of `1 − m` applied to first order.
  Both forms are formed and one is selected, without a branch on the sign of m.
  With `phi`: φ = kπ + r (r formed with
  π in double-double), `F = sin r R_F(cos² r, cos² r + (1 − m) sin² r, 1) + 2k K`, and likewise
  E with R_D and Π with R_J (the float64 duplication of R_J; its principal value for
  n sin² r > 1). The complete Π(n | m) for n < 1 and m < 1 is Bulirsch's `cel(k_c, 1 − n, 1, 1)`,
  `k_c = √(1 − m)`, by his Gauss transformation in float64 (Numer. Math. 13, 1969): the
  arithmetic-geometric mean of 1 and k_c carries two more sequences along, converging
  quadratically, with every quantity positive; the iteration stops once the means agree to 2⁻²⁸,
  where the next step leaves 2⁻⁵⁸. Π(n | m) for n > 1 is the principal value
  `R_F + (n/3) R_J(0, 1 − m, 1, 1 − n)`; infinite arguments and m = 1 keep Carlson's forms, which
  give the limits.
- Incomplete E below m = 0.999 runs the duplications of R_F(c², y, 1) and R_D(c², y, 1), which
  share their arguments, in one loop until both series hold.
- Incomplete E above m = 0.999: DLMF 19.25.10 scaled by sin² r,
  `E = (1 − m) s R_F(c², y, 1) + m (1 − m) s³ R_D(c², 1, y) / 3 + m s c / √y` with s = sin r,
  c = cos r, y = c² + (1 − m) s², three non-negative terms; the usual form cancels near
  φ = π/2.
- `jacobi_elliptic(u, m)` for 0 < m ≤ 0.9 and |u| ≤ 10⁶, in float64: the descending Landen
  (Gauss) transformation without arcsines (DLMF 22.7.1–22.7.3). The AGM gives the moduli
  `k_n = c_n / a_n`, `1 − k_n = b_(n−1) / a_n` and the bottom argument `w = u a_N`
  (`∏ (1 + k_n) = 1 / a_N`), with the low parts of a and b carried to first order so that w,
  reduced modulo π in double-double, keeps its absolute accuracy for large u. Once
  `k_N⁴ w² < 10⁻²⁰` the expansions to first order in `k_N²` (DLMF 22.10.4–22.10.6) hold, and the
  steps back up, `sn = (1 + k) s / (1 + k s²)`, `cn = c d / (1 + k s²)`,
  `dn = ((1 − k) + k c²) / (1 + k s²)`, have positive factors only. Their roundings add up over
  the levels: sn, cn and dn are within 3, 5 and 7 ULP.
- `jacobi_elliptic(u, m)` otherwise: u is reduced modulo 2K (K in double-double, with the sign changes of sn
  and cn). For m ≤ 1/2 the descending Landen scheme (AGM): `φ_N = 2ᴺ a_N u`,
  `φ_(n−1) = (φ_n + asin(c_n sin φ_n / a_n)) / 2`, sn = sin φ₀, cn = cos φ₀ and
  `dn = sqrt(1 − m sn²)`. For m > 1/2, where the asin steps lose accuracy and become
  ill-conditioned towards m = 1, Landen's ascending transformation (DLMF 22.7.5–22.7.7): the
  complementary modulus falls as `k₂' = k'² / (1 + k)²`, so a few steps reach k' < 10⁻⁸, where
  the expansions about m = 1 to first order in k'² (DLMF 22.10.ii) apply; the scaled argument
  `u / Π(1 + k₂')` is a double-double and the steps back up run in double-double. m = 0 and 1 give
  the circular and hyperbolic functions; m > 1 and m < 0 use the reciprocal and imaginary modulus
  transformations (DLMF 22.17) with the scaled argument `u √m` or `u √(1 − m)` and the
  complementary parameter `(m − 1)/m` or `1/(1 − m)` of the new modulus in double-double, so that
  neither rounding enters the reduction modulo 2K; the reduced argument stays a double-double
  for the ascending scheme. sn and cn are measured against the envelope 1, and so is dn for
  m > 1, where it is cn of the reciprocal modulus and has zeros.

## 10. Owen's T

- For 0 < a ≤ 1, `T(h, a) = e^(−h²/2) / (2π) ∫₀ᵘ e^(−h²x²/2) / (1 + x²) dx` with
  `u = min(a, 8.6/h)` (the neglected tail is below 10⁻¹⁷ relative): the integrand is positive, so
  one Gauss–Legendre rule keeps relative accuracy in float64. The rule has 8 to 24 points, the
  smallest within 4·10⁻¹⁸ of 40-digit quadrature on a table of u (in quarters) and hu (in
  halves); the nodes are taken in pairs `u/2 (1 ± s)` in NEON lanes with an exponential from the
  2^(j/64) table of `exp_dd` and Taylor's series to fifth order. The prefactor is `exp_ext` of
  `−h²/2` with h² exact, times 1/(2π) in double-double.
- For a > 1, `T(h, a) = (Q(h) + Q(ah))/2 − Q(h) Q(ah) − T(ah, 1/a)` with `ah` formed exactly;
  `Q(x) = erfc(x/√2)/2 = e^(−y²) (erfcx(y) − 2 y_lo/√π) / 2`, `y = x/√2` in double-double with
  y² exact, applies the low part of y to first order, since the relative sensitivity of Q grows
  like x². Q(ah) and `T(ah, 1/a) ≤ Q(ah)/2` change the result by at most `e^(−(ah)²/2) / Q(h)`
  relative; where that is below 2⁻⁶⁰ (also for ah beyond the float64 range), T = Q(h)/2. T is
  even in h and odd in a; `T(0, a) = atan(a)/(2π)`, `T(h, ∞) = Q(|h|)/2`.
- References integrate rigorously with flint for |a| ≤ 1 and use the identity above for |a| > 1.

## 11. Modified Bessel functions I and K

- Orders 0 and ±1 without `log` have float64 kernels. I: fits of `I_n(x)/xⁿ` and of
  `e^(−x) I_n(x)/xⁿ` in x below 8, and `e^(−x) I_n(x) = P(t)/√x` with t = 1/x from 8 on, times
  `exp_inline(x)` for the unscaled value up to x = 700. K: below 1/2, with
  `L = log(x/2) + γ = log x + (γ − log 2) < 0`, `K₀ = x²/4 P(x²) − L I₀(x)` (two positive terms)
  and `K₁ = 1/x + L I₁(x) − x/4 P(x²)` (P with positive coefficients, the harmonic numbers; the
  negative terms stay below 0.42 of 1/x); from 1/2 on `e^x K_n(x) = P(t)/√x` on 64 pieces of width
  1/32 in t, times `exp_inline(−x)` up to 700. Every fit is positive. Beyond 700 the unscaled
  values take the general path below.
- Values are carried as `m · 2ᵉ` with a separate exponent, scaled by `e^(∓x)`, so that orders
  and arguments whose I or K over- or underflow still give `scaled=True` and `log=True` results;
  `log=True` with `scaled=True` is the logarithm of the scaled value.
- Orders ν ≥ 50: Debye's uniform expansion with `z = x/ν`, `w = √(1 + z²)`, `t = 1/w`,
  `η = w + log(z/(1 + w))`; the exponent `ν(η − z)` is formed in double-double. Debye's
  polynomials `u₀ … u₁₂` are generated in exact rationals by `tools/approx.py`; their thirteenth
  term is below 4·10⁻²¹ for ν ≥ 50.
- Orders below 50, x ≥ max(30, ν²): Hankel's asymptotic expansions.
- Otherwise ν = n + μ with |μ| ≤ 1/2: K_μ and K_(μ+1) from Temme's series for x < 1,
  accumulated in double-double, and from Steed's continued fraction in Thompson and Barnett's
  form for x ≥ 1 in float64: its denominators run as the recurrence `B_i = b_i B_(i−1) +
  a_i B_(i−2)` so that no division lies on the dependency chain, its two sequences are rescaled
  against each other as they drift apart, and the sums of h and s are compensated (4 ULP, against
  14 uncompensated). The upward recurrence of K runs in float64 with a first-order error term
  (the exact errors of `μ + k`, of the quotient by x, of the product and the sum, carried by the
  same recurrence). For I: `I_(ν+1)/I_ν` from its continued fraction, the downward recurrence to
  μ and the Wronskian `I K′ − I′ K = −1/x`, in double-double. For x² ≤ 4(ν + 1) I is the power
  series with its positive terms instead, and so it is up to x = 64 when K is not needed: its
  terms rise to about eˣ but never cancel. Up to x = 64 the series runs in float64 with a
  first-order error term: each ratio `(x²/4) / (k (ν + k))` with the exact errors of x²/4, the
  denominator and the quotient, each product with its own, so that the absolute error of the
  k-th term follows `e_k = r_k (e_(k−1) + t_(k−1) δ_k) + (product error)`; only the products of
  the terms lie on the dependency chain, with one division per step, and the sum stops at a tail
  below 2⁻⁶⁰. Its prefix `(x/2)^ν e⁻ˣ / Γ(ν + 1)` comes from `log_ext` and `exp_ext_dd`, with
  Γ(ν + 1) from the float64 polynomial on [1, 8) below ν = 7 and from `lgamma_ext` above. The
  results `m · 2ᵉ` are expanded with `exp_ext`. `bessel_k` computes no I.
  Below x = 0.01, where |μ log(x/2)| exceeds 1, the exponentials `(x/2)^∓μ`, cosh and sinh of
  Temme's series are formed in double-double (their rounded argument would cost up to 370 ULP
  for subnormal x).
- x < 2⁻¹²⁸ (orders below 50): with x = y 2⁻ˢ, the values `B_k = 2⁻ˢᵏ K_(μ+k)` satisfy
  `B_(k+1) = (2(μ + k)/y) B_k + 2⁻²ˢ B_(k−1)`, whose factors stay in range, and K_ν is
  `B_n 2ˢⁿ` as `m · 2ᵉ`; I is the leading term of its series. K is then finite and correct
  down to the smallest subnormal x, and inf only where it exceeds the float64 range.
- Negative orders: `K_(−ν) = K_ν`, `I_(−ν) = I_ν + (2/π) sin(νπ) K_ν` with the terms aligned on
  their exponents. Negative x for integer ν by parity; I_ν of negative non-integer order and
  negative x is `nan`.
- Contracts: logarithms are measured against `1 + |log|`, and negative non-integer orders, which
  have zeros, against `|I_ν| + I_|ν|`.

## 12. Bessel functions J and Y

- `bessel_y` of order 0 and ±1 has a float64 kernel: below 5, `Y₀ = (2/π) log(x) J₀(x) + R(x²)`
  and `Y₁ = (2/π)(log(x) J₁(x) − 1/x) + x R(x²)` with J from the kernel below and R entire,
  fitted as R + 1/4 (R has zeros; its absolute error is what counts against a modulus above
  0.35); from 5 on the modulus and phase parts of J with `Y = √(2/(πx)) (P sin χ + Q cos χ)`.
  For J and Y the division, the piece and the sine and cosine of χ are formed for a block first
  (section 1, Branches).
- `bessel_j` of order 0 and ±1 has a float64 kernel: the Maclaurin series below 1/8;
  `xⁿ (x − j_n,1) P(x)` up to 5 with the first zero and the factor in double-double; above,
  `J = √(2/(πx)) (P cos χ − Q sin χ)`, `χ = x − (2n + 1)π/4`, with the modulus and phase parts P
  and Q fitted in 1/x on [0, 1/5] (five pieces of width 1/25 that P and Q share, chosen without
  a branch; the fits are generated at 1000 bits, since the expressions of P and Q cancel at
  large x), and `cos χ`, `sin χ` from Cody and Waite's reduction with the three parts of π/4
  applied by fused multiply-adds and the polynomials of `sincos_shifted`: an absolute error of
  about one ulp of 1, enough against the modulus. Measured against the modulus its error is at most 4 ULP.

- x ≥ max(25, ν²): Hankel's asymptotic expansions P and Q. The phase `x − νπ/2 − π/4` is never
  formed: `cos x` and `sin x` are combined with `cospi(ν/2)` and `sinpi(ν/2)`, whose argument is
  exact, and the quarter turn with the factor `1/√2` folded into the amplitude.
- x ≥ 25 and ν ≤ x: Hankel's expansions at μ and μ + 1 (ν = n + μ, |μ| ≤ 1/2), then the upward
  recurrence of J and Y in double-double, stable in the oscillatory region.
- Otherwise: `J_(ν+1)/J_ν` from its continued fraction by the modified Lentz method in
  double-double, with the sign of J_ν as the product of the signs of the partial ratios
  (Barnett), and the downward recurrence to μ. For x < 2, Y_μ and Y_(μ+1) from Temme's series and
  J_μ from the Wronskian `J Y′ − J′ Y = 2/(πx)`; for x ≥ 2, Steed's complex continued fraction
  for `p + iq = (J′ + iY′)/(J + iY)` in double-double, which gives J_μ, Y_μ and Y_(μ+1). Y then
  recurs upward to ν in double-double. Every `ν + k` in the fractions and recurrences is an exact
  double-double sum.
- x < 1/100: J by its power series `(x/2)^ν / Γ(ν + 1) Σ (−x²/4)ᵏ / (k! (ν + 1)ₖ)` in
  double-double (the terms fall by more than 3·10⁴ and alternate without cancellation), which also
  reaches the values far below the range where Y, and with it the Wronskian, overflows; Y from
  Temme's series and the upward recurrence. Its contract there is relative.
- Negative orders: `J_(−ν) = cos(νπ) J_ν − sin(νπ) Y_ν` and `Y_(−ν) = sin(νπ) J_ν + cos(νπ) Y_ν`.
  Negative x for integer ν by parity; Y of negative x and J of negative x with non-integer order
  are `nan`.
- `bessel_j` alone, for 0 ≤ ν < 64 and 1/100 ≤ x < 25, is the power series in double-double
  (ratios formed apart from the terms, a compensated sum, the prefix from the 70-bit kernels):
  its terms rise to about `Γ(ν + 1) (2/x)^ν I_ν(x)` and cancel, but against the modulus the
  error stays below 2⁻⁶⁸, and it needs no fraction, Y or Wronskian.
- Contracts: J and Y have zeros, so both are measured against the modulus `√(J² + Y²)`.

## 13. Airy functions

- |x| ≤ 2: fits in x itself on 16 pieces of width 1/4: Ai, Bi′, and Ai′ and Bi with their zeros
  a′₁ and b₁ factored out as `x − z` in double-double, so every fit keeps its relative accuracy.
- x > 2, with ζ = (2/3) x^(3/2) in double-double and t = 1/ζ: `Ai = e^(−ζ) x^(−1/4) A(t)`,
  `Ai′ = −e^(−ζ) x^(1/4) A′(t)`, `Bi = e^ζ x^(−1/4) B(t)`, `Bi′ = e^ζ x^(1/4) B′(t)`, the four fits
  smooth on 17 pieces of width 1/32 up to x = ∞. The factors `e^(∓ζ)` are formed from the
  double-double ζ as `m · 2ᵉ`, so neither the rounding of ζ nor the range of `exp` limits the
  result; e is clamped at ±2²⁰, so far right Ai is 0 and Bi is ∞ without an `inf · 0`.
- x = −z < −2, with χ = ζ − π/4: the modulus and phase parts of
  `√π z^(1/4) Ai(−z) = P cos χ + Q sin χ`, `√π z^(1/4) Bi(−z) = Q cos χ − P sin χ`,
  `√π z^(−1/4) Ai′(−z) = R sin χ − S cos χ` and `√π z^(−1/4) Bi′(−z) = R cos χ + S sin χ`, with P,
  Q/t, R and S/t fitted in t = 1/ζ like the fits above. χ is reduced from ζ.hi with the shift
  inside the reduction (`sincos_shifted`), and the low part of ζ turns the result by its angle: to
  first order below 2⁻³⁰, by its sine and cosine above, where ζ grows large. From ζ = 2⁵⁰
  (z near 1.4·10¹⁰) the double-double ζ itself leaves the phase uncertain by more than about one
  ULP of the envelope, and the result is `nan`.
- At −∞ Ai and Bi are 0 and their derivatives `nan`; at +∞ Ai, Ai′ are 0 and Bi, Bi′ are ∞.
- Contracts: relative for x ≥ 0; for x < 0 against `√(Ai² + Bi²)`, and `√(Ai′² + Bi′²)` for the
  derivatives.

## 14. Hypergeometric functions

- **Series kernel** (1F1 and the series of 2F1): each term ratio `N/D`, `N = (p + k)(q + k) z`,
  `D = (c + k)(k + 1)`, is formed as hi + lo from the exact sums `p + k = ((i + k) + f) + l`
  (p split once into an integer i, a fraction f and the low part l, so one fast two-sum gives
  the sum; a rounded `p + k` would repeat its rounding error in every term of a binade) with
  fused multiply-adds and one division, two ratios per NEON vector. Terms are carried as
  unnormalized hi + lo (about 100 bits) instead of full double-double operations; the lanes hold
  the terms k and k + 1 and advance by two through the product of two neighbouring ratios,
  `t_(k+2) = t_k (r_k r_(k+1))`, each lane with its own compensated sum. Once the bound of the
  remaining tail falls below 2⁻⁸ of the sum, the terms continue in plain float64 (ratios,
  products and a separate sum), two steps per tail test: their rounding errors, a few ulp per
  term, reach the result scaled by the weight of the tail. Values are carried as `m · 2ᵉ`.
- **Budgeted float64 rest** (the series of `hyp2f1` without a terminating parameter, outside the
  connection formula). A float64 term m places after the switch carries at most m ratio errors
  (7 roundings and the dropped low parts of p, q, c and z) and m products, about 9m u; with the
  remaining terms below `t ρ^i` (ρ the larger of the next ratio and |z|), the rest is switched to
  float64 as soon as `9 t ρ (2 − ρ) / (1 − ρ)²` is below 2 u of the sum, and the series stops at
  a tail bound of 2⁻⁵⁶. Four lanes in two vectors advance by four terms per step through products
  of four neighbouring ratios, so each dependency chain carries one product per four terms. The
  rest accumulates its exact bound (the distance-weighted sum of the term magnitudes and one
  rounding per addition); where it exceeds 5 u of the result the series is evaluated again with
  the float64 rest from 2⁻⁸ on.
- **Domain test.** The many boxes of `hyp1f1` and `hyp2f1` are tested through a `BoxIndex`
  built at compile time: each argument falls by a branch-free binary search into a cell of its
  distinct bounds, each cell holds the mask of the boxes that contain it, and an element is
  inside when the masks share a bit.
- `hyp1f1(a, b, x)`: the series `Σ (a)ₖ/(b)ₖ xᵏ/k!`. For x < 0 Kummer's transformation
  `1F1(a; b; x) = eˣ 1F1(b − a; b; −x)` with `b − a` exact in double-double makes the terms of
  one sign for a ≤ b; `eˣ` comes from `exp_ext_dd` of the reduced argument as `m · 2ᵉ`. The
  series stop once the bound `t ρ/(1 − ρ)` of the tail is below 2⁻⁶⁴ of the sum (ρ the next term
  ratio, or its limit |z| if larger), and the Taylor steps of `hyp2f1` at 10⁻²⁸.
  For |x| > 750 Kummer's asymptotic expansion `Γ(b)/Γ(b − a) |x|^(−a) Σ (a)ₛ(1 + a − b)ₛ/s! |x|^(−s)` (x < 0)
  or `Γ(b)/Γ(a) eˣ x^(a−b) Σ (b − a)ₛ(1 − a)ₛ/s! x^(−s)` (x > 0) replaces the series when its
  terms fall below the rounding level before they grow; the other half of each expansion is
  below e^(−750) relative. The logarithms of the gamma ratios are formed with `lgamma_dd`.
- At a pole b = −n the value is `nan` unless a = −m with m ≤ n, where the series stops first.
- Contracts: the guaranteed domain is where 1F1 has no real zeros: x ≥ 0 with a ≥ 0, and x ≤ 0
  with a ≤ b (a ≤ 0 and a staircase of boxes under the diagonal), b > 0. There the series has
  terms of one sign and the results are within 1 ULP in every sample.
- `hyp2f1(a, b, c, x)`, x < 1: the series `Σ (a)ₖ(b)ₖ/(c)ₖ zᵏ/k!` as `m · 2ᵉ`, in one of four forms chosen so that its terms have one sign where possible: direct
  (z = x); Euler's `(1 − x)^(c−a−b) 2F1(c − a, c − b; c; x)` for x > 0; Pfaff's
  `(1 − x)^(−a) 2F1(a, c − b; c; x/(x − 1))`, or with a and b exchanged, for x < 0. The parameter
  differences and z are exact in double-double, and the powers come from
  `exp_ext_dd(p log_ext(w))` as `m · 2ᵉ` (about 70 bits). Non-positive integer a or b give the polynomial at any x; a pole c = −n gives
  `nan` unless the polynomial stops first. At x = 1 the value is ∞ when every term is positive
  and c ≤ a + b; x > 1 gives `nan`.
- When the argument z of the chosen form exceeds 0.9 (x near 1, or x below −9 through Pfaff's
  form), the series gives `K = 2F1 − 1` and K′ at z = 3/4, and Taylor steps of
  `z(1 − z) K″ + (c − (p + q + 1) z) K′ − pq K = pq`, each half the distance w = 1 − z to the
  singular point, carry them to the target, with w exact in double-double. This needs no limit
  forms when c − a − b is an integer, and costs about 110 terms per halving of w. Following K
  instead of 2F1 keeps the part singular at 1, whose coefficient is a multiple of pq, to full
  relative precision when pq is tiny; K is rescaled by powers of two on the way. Locally K behaves
  like `e^(λt)` with `z w λ² + B λ − pq = 0`, `B = c − (p + q + 1) z`; a Taylor step of length h
  sums terms up to `e^(|λ| h)`, with alternating signs when λ < 0, so steps are held to
  `|λ| h ≤ 24`. With parameters in the hundreds this takes up to a few thousand steps near
  x = 1 (about 1 to 3 ms) instead of returning `nan` or wrong values. Far outside the domain
  (c of 10²⁰, say) the steps would number billions; beyond 10⁵ steps the result is `nan`.
- From z = 3/4 on (z the argument of the chosen form), the connection formula at `w = 1 − z`
  (DLMF 15.8.4), with `s = c − p − q`,
  `Γ(c)Γ(s)/(Γ(c − p)Γ(c − q)) 2F1(p, q; 1 − s; w) + wˢ Γ(c)Γ(−s)/(Γ(p)Γ(q)) 2F1(c − p, c − q; 1 + s; w)`,
  replaces the slowly converging series: its Gamma ratios come from the 70-bit `GammaRatio`
  (`gamma_ratio`), `wˢ` joins the second ratio's exponent, and the two series converge like wᵏ.
  The terms, and the terms of each series, may cancel, so the formula is accepted only where a
  bound on the relative error (the ratios' bounds, the sum of the magnitudes of the series terms
  and the sizes of the two terms) is below 2⁻⁵⁰; otherwise, and for integer s, the forms above
  apply. Series whose factors `p + k`, `q + k` or `c + k` change sign (here 1 ± s may be
  negative) are not stopped by the tail bound before every factor is past its sign change.
- Contracts for `hyp2f1`: c > 0 and one form with terms of one sign, for all x < 1, sampled up to
  1 − 10⁻¹² and down to −10¹⁵, and parameters up to 500 with c ≥ a + b above x = 0.9. The
  results are within 4 ULP in every sample (1 ULP without the connection formula).

## 15. Complex arguments

- `gamma`, `log_gamma`, `erf` and `erfc` (also with `scaled=True`) accept complex input. The
  kernels outside the float64 Taylor grids below work in complex double-double (`base/double_double.hpp`: trigonometric functions reduced by
  π/2 in double-double, `atan2` by a Newton step; `special/complex_dd.hpp`: `exp` as `m · 2ᵉ`, the
  principal `log`).
- `log_gamma(z)` is the continuous principal branch: Taylor series with ζ(k) coefficients for
  |z − 1| ≤ 1/4 and |z − 2| ≤ 1/4, where it has its zeros; Stirling's series in double-double for
  Re z ≥ 0.1 after shifting |z| to at least 15, the shift
  `log Γ(z) = log Γ(z + n) − Σ log(z + k)` as the logarithm of the product corrected by the
  multiple of 2πi that the float64 sum of the arguments shows; for Re z < 0.1 Hare's reflection
  `log Γ(z) = log π + 2πi ⌊x/2 + 1/4⌋ − log sin(πz) − log Γ(1 − z)` with `1 − z` exact and
  `log sin(πz)` from `log hypot(sin πx, sinh πy)` and `atan2`. The lower half plane follows by
  conjugation, so the sign of a zero imaginary part selects the side of the cut x < 0:
  `log |Γ(x)| ± iπ⌊x⌋`.
- `gamma(z)` for 1/2 ≤ Re z < 17/2 and |Im z| < 8: `1 / R(z)` with R the Taylor polynomial of
  the entire function 1/Γ on the square cell of side 1/2 that holds z (20 coefficients per cell,
  `kind = "complex_taylor"` of `tools/approx.py`, neglected tail below 2·10⁻¹⁸ relative), the
  lower half plane by conjugation. The polynomial runs in four chains of powers of s⁴ with the
  constant term added last. Elsewhere `exp(log Γ(z))` with the phase in double-double, so that it
  stays exact where the imaginary part of log Γ is large; real z uses the real kernels. Poles
  give `nan`.
- Error functions on |Re z|, |Im z| < 8, in float64: erfcx (the Faddeeva function w(iz), bounded
  by 1 for Re z ≥ 0) from a Taylor grid like that of 1/Γ (cells of side 1/2 over the first
  quadrant, 22 coefficients, conjugation for Im z < 0); `erfc = e^(−z²) erfcx` with z² exact
  as a double-double and its low parts applied to first order; `erf = 1 − erfc`, which cancels
  by at most about 1.4 outside the unit disc, and the Maclaurin series of erf in z² (19 terms)
  inside it. For Re z < 0, `erfc = 2 − erfc(−z)`, `erfcx = 2 e^(z²) − erfcx(−z)`.
- Error functions elsewhere, for Re z ≥ 0, by odd symmetry, `erfc(z) = 2 − erfc(−z)` and
  `erfcx(z) = 2 e^(z²) − erfcx(−z)` elsewhere: the Taylor series of erf in double-double for
  |z| < 8 with Re z ≤ 3.7 (its terms reach e^|z|² and 1 − erf cancels by about e^(−2 Re z²), both
  inside double-double); otherwise Laplace's continued fraction for erfcx by the modified Lentz
  method, at most about 30 steps, and `erfc = e^(−z²) erfcx` with z² exact.
- Contracts: normwise (process section 5.2), real and imaginary parts as separate entries. erf
  is relative for |Re|, |Im| ≤ 1.5 (inside its first zero) and against `1 + |erfc|` outside; erfc
  and erfcx are relative for Re z ≥ 0 and against `2 + |erfc|` and `2|e^(z²)| + |erfcx(−z)|` for
  Re z < 0, where they have zeros. The float64 kernels are within 4 ULP in every sample.

## 16. Measured speed

Against scipy.special (numpy for `log_add_exp`, `gcd` and `lcm`; bench/cases/special.py, ratios
of comparator time over pystat time, geometric means over the size sweep, baselines in
bench/baselines/special.json): every function is faster at one thread, 1.03 (`erfc_inv`) to
9 (`ei`), and 2.2 to 27 at ten threads; most of the elementary helpers, error and gamma
functions lie between 1.05 and 2 at one thread. `hyp2f1` is the exception at one thread, 0.73
(2.4 at ten threads): its series keeps extended-precision terms for the 4-ULP contract, which
the owner accepted (docs/status/bench-L0.md). A scalar `erf` is 1.7 times faster than scipy's
and level with the standard library's `math.erf` (0.97 to 1.03, above the 0.9 of the shared
floor of process section 5.4). The float32 kernels of their own run 1.4 (`logistic`) to 5
(`softplus`) times faster than scipy's float32 loops from 1e3 elements on at one thread.
