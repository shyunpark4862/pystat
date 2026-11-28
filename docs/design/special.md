# Design of `pyst.special`

The scope is [docs/scope/special.md](../scope/special.md). This file fixes the call path shared by
every function of the module, the source of polynomial coefficients, and the algorithm of each
function. Functions are added in dependency order; each section is written when its group lands.

## 1. Call path

- Every function is element-wise over 1 to 4 real arguments that broadcast together.
- **Result dtype.** The arguments promote as in arithmetic (conventions section 2, with weak Python
  scalars). An integer or bool result widens to `float64`; `float32` stays `float32`; complex
  arguments raise `TypeError` except where a function's section allows them. Integer functions
  (`gcd`, `lcm`) are the exception: they take integer dtypes only and keep the promoted dtype.
- **Evaluation.** Kernels are written for `float64`. A `float32` result is the `float64` value
  rounded once (owner rule C), so it is within 0.5 float32 ULP plus the `float64` error.
- **Scalars.** When every argument is a Python number, the kernel is called directly and a Python
  float is returned, without creating arrays.
- **Arrays.** Arguments of another dtype are converted to `float64` first; the loop runs over the
  broadcast shape in the deterministic blocks of `strided_loop`, and `out=` (exact shape and dtype,
  writeable) receives the result.
- **Outside the mathematical domain** a kernel returns `nan`, with no warning.
- **AccuracyWarning.** Each function has a guaranteed domain: the union of the boxes of its entries
  in `contracts/special.toml`, converted to C++ at build time (`tools/contract_domains.py`), so the
  contract is the single source of the domain. An element is counted when all its arguments are
  finite, its result is finite, and it lies in no box. Infinite arguments and infinite results
  (exact poles and limits such as `logit(0)`, or overflow, which the result itself shows) never
  warn; results that underflow to zero or to subnormal numbers do. The check is one comparison per bound and argument, fused into the kernel loop.

## 2. Polynomial coefficients

- Coefficients are generated with ball arithmetic by `tools/approx.py` from
  `cpp/special/approx.toml` into the committed file `cpp/special/approx.inc`; no coefficient comes
  from another library. Each entry is a piecewise polynomial in `s = (t − mid) · scale` on
  `[−1, 1]` per interval: the Chebyshev interpolant of the smallest degree whose relative error is
  below 1e-18 before rounding, written in the monomial basis and evaluated by Horner's rule with
  fused multiply-adds.
- Interval end points are dyadic numbers, so `mid` and `scale` are exact.

## 3. Numerically stable helpers

| Function | Algorithm |
|---|---|
| `logistic(x)` | `1 / (1 + exp(−x))` for x ≥ 0, `e / (1 + e)` with `e = exp(x)` otherwise |
| `logit(p)` | `log1p((2p − 1) / (1 − p))` for 1/4 ≤ p ≤ 3/4 (2p − 1 is exact there), `log(p) − log1p(−p)` below, `log(p / (1 − p))` above; `nan` outside [0, 1] |
| `softplus(x)` | `x + log1p(exp(−x))` for x > 0, `log1p(exp(x))` otherwise |
| `log_add_exp(x, y)` | `m + log1p(exp(−|x − y|))` with `m = max(x, y)`; equal infinities return themselves |
| `log_sub_exp(x, y)` | `x + log(−expm1(y − x))` when `y − x > −log 2`, `x + log1p(−exp(y − x))` otherwise; `−inf` for x = y, `nan` for x < y |
| `xlogy(x, y)`, `xlog1py(x, y)` | `0` when x = 0 and y is not `nan`, otherwise `x · log(y)` and `x · log1p(y)` |
| `gcd(a, b)`, `lcm(a, b)` | Integer dtypes. Binary GCD of the absolute values; `lcm = |a / gcd · b|`, `0` when either is 0. Results wrap like integer arithmetic (conventions section 3), so `gcd(INT64_MIN, 0)` is `INT64_MIN` |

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
- `erfinv(y)`: `y · P(w)` with `w = −log1p(−y²)` for |y| < 7/8; otherwise `±erfcinv(1 − |y|)`
  (`1 − |y|` is exact). `±1` give `±inf`; outside [−1, 1] `nan`.
- `erfcinv(q)`: for q ≤ 1/8 a piecewise polynomial in `u = sqrt(−log(q (2 − q)))`, valid down to
  the smallest subnormal; for q ≥ 15/8, `−erfcinv(2 − q)` (exact difference). In between,
  `erfinv(1 − q)` with `1 − q = y + e` split exactly and `e` applied to first order through the
  derivative `√π/2 · exp(x²)`. `0` and `2` give `±inf`; outside [0, 2] `nan`.
- `erfc(x)` for x ≥ 0.5 fuses the factor `1 − l` into `erfcx(x) · (1 − l)` with one fused
  multiply-add.
