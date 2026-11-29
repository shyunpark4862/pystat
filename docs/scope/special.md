# pyst.special scope

`pyst.special` provides the element-wise special functions that distributions, likelihoods, kernels
and filter designs are built on: the gamma and beta families with their incomplete forms and
inverses, error functions, exponential and trigonometric integrals, real-order Bessel and Airy
functions, confluent and Gauss hypergeometric functions, Lambert W, zeta, elliptic integrals,
numerically stable logistic and logarithmic helpers, and a few integer functions. Its boundaries:
distribution functions (normal CDF, chi-square, Student t, noncentral distributions, Kolmogorov,
Marcum Q) are methods of distribution objects in `pyst.dist`, which build on the incomplete and
inverse functions here; evaluation of orthogonal polynomials belongs to `pyst.poly`; elementary
functions (`exp`, `log1p`, `expm1`, ...) and axis-wise reductions (`log_sum_exp`, `softmax`,
`log_softmax`) live at the top level, while the element-wise numerically stable helpers
(`log_add_exp`, `log_sub_exp`, `logistic`, `logit`, `softplus`, `x_log_y`, `x_log1p_y`) live here;
`sinc` is `pyst.signal`; statistical transforms (Box–Cox) live in `pyst.stats`. Every function
broadcasts all of its arguments, gives a Python scalar for Python scalars, widens integer input to
`float64`, returns `nan` without a warning outside the mathematical domain, and emits
`AccuracyWarning` for inputs inside the domain but outside the guaranteed accuracy domain stated in
`contracts/special.toml`. Complex input is accepted only by `gamma`, `log_gamma`, `erf` and `erfc`;
every other function raises `TypeError` for it. The float32 accuracy contract follows owner rule C
(owner rule C, see Rows to review). For oscillating functions (Bessel J and Y, Airy for negative x, Si
and Ci near their zeros) the contract bounds the error relative to the local envelope, because
relative error is unbounded at zeros. Cost reflects writing every algorithm from the literature to
1e-14 relative error, including the generation of minimax coefficients and asymptotic tables with
high-precision reference tools, with no external numerical code.

## Functions

| Name | Decision | Reason | Cost | Depends on | Frames |
|---|---|---|---|---|---|
| `gamma(x, *, out=None)` | include | Normalizing constant of most continuous distributions and the real-argument factorial; complex input serves characteristic functions, Mellin transforms and asymptotics. Real and complex. Exact at integers up to 22 (so `factorial(n)` is `gamma(n + 1)`) | M | — | yes |
| `log_gamma(x, *, return_sign=False, out=None)` | include | Log-likelihoods of count, gamma, beta and Dirichlet models, where Γ overflows beyond 171; `return_sign=True` gives `LogGamma(sign, log_abs_gamma)` (pyst.special.results) for negative real x. Complex input gives the continuous principal branch (not the logarithm of `gamma`), needed for characteristic functions of log-gamma variables | M | `gamma` | yes |
| `reciprocal_gamma(x, *, out=None)` | include | Entire function, zero at the poles of Γ; the natural form of the terms 1/Γ(b + k) in Bessel and hypergeometric series where poles cancel. Real only | S | `gamma` | yes |
| `polygamma(n, x, *, out=None)` | include | Integer n ≥ 0. n = 0 (digamma): maximum-likelihood equations of gamma, beta, Dirichlet and negative binomial models, expected logarithms in variational inference (topic models), entropies of gamma and beta; needs a dedicated expansion around its positive root to keep relative accuracy. n = 1 (trigamma): Fisher information of gamma, beta and negative binomial parameters (Newton steps, standard errors). Higher n: cumulants of log-gamma and log-beta variables | M | `zeta` | yes |
| `digamma(x)` | exclude | Is `polygamma(0, x)`; one feature, one name | S | `polygamma` | no |
| `trigamma(x)` | exclude | Is `polygamma(1, x)`; one feature, one name | S | `polygamma` | no |
| `pochhammer(x, m, *, out=None)` | include | Rising factorial Γ(x + m)/Γ(x) for real m without overflow and without the cancellation of a `log_gamma` difference when m is small against x; moments of beta and gamma variables, hypergeometric terms, normalizers of Student t and beta-binomial | S | `log_gamma`, `gamma` | yes |
| `gamma_ratio(a, b)` | exclude | Γ(a)/Γ(b) is `pochhammer(b, a - b)`; a separate name would duplicate the feature | S | `pochhammer` | no |
| `inverse_digamma(y)` | exclude | Used only inside Dirichlet and beta fitting in `pyst.dist`, where a Newton iteration on `polygamma(0, ·)` is a few lines | S | `polygamma` | no |
| `multivariate_log_gamma(a, p)` | exclude | A finite sum of `log_gamma`; used inside the Wishart and matrix-variate distributions of `pyst.dist` | S | `log_gamma` | no |
| `factorial(n)` | exclude | Is `gamma(n + 1)`, exact where the result is representable; exact large integers are Python integer arithmetic | S | `gamma` | no |
| `binomial(n, k, *, out=None)` | include | Real-argument binomial coefficient: combinatorial weights in exact tests, user-written pmfs, series coefficients. Exact for integer results below 2⁵³ | S | `beta`, `log_beta` | yes |
| `log_binomial(n, k)` | exclude | log C(n, k) = −log(n + 1) − `log_beta`(n − k + 1, k + 1) without loss of accuracy | S | `log_beta` | no |
| `double_factorial(n)`, Stirling numbers | exclude | Exact combinatorial counts with no role in the numerical or statistical modules | S | — | no |
| `beta(a, b, *, out=None)` | include | Normalizing constant of beta, beta-binomial, F and Student t densities | S | `log_beta` | yes |
| `log_beta(a, b, *, out=None)` | include | Log-densities of the same families; needs a Stirling-remainder difference so that accuracy holds when one argument is much larger than the other (required by `beta_inc` and binomial pmfs) | M | `log_gamma` | yes |
| `gamma_inc(a, x, *, upper=False, out=None)` | include | Regularized incomplete gamma P (`upper=True`: Q). CDF and survival of gamma, chi-square, Erlang and Poisson; Q keeps relative accuracy deep in the upper tail down to 1e-300. Series, continued fraction and Temme's uniform expansion for large a with x near a | L | `log_gamma`, `erfc` | yes |
| `gamma_inc_inv(a, p, *, upper=False, out=None)` | include | Inverse in x of P (or Q): quantiles of gamma and chi-square, exact Poisson confidence limits. Starting values for every regime plus Halley steps | M | `gamma_inc` | yes |
| `beta_inc(a, b, x, *, upper=False, out=None)` | include | Regularized incomplete beta I (`upper=True`: 1 − I without cancellation). CDF and survival of beta, binomial, negative binomial, Student t and F. Many regimes (power series, continued fraction, asymptotic expansions for large a and b, swaps), the hardest single function of the module | L | `log_beta`, `gamma_inc` | yes |
| `beta_inc_inv(a, b, p, *, upper=False, out=None)` | include | Inverse in x: quantiles of beta, Student t and F; Clopper–Pearson intervals | M | `beta_inc` | yes |
| Parameter inverses of `gamma_inc` and `beta_inc` (in a or b) | exclude | Needed only for parameter confidence bounds; `pyst.dist` solves these with scalar root finding on the forward functions | M | `gamma_inc`, `beta_inc` | no |
| Unregularized incomplete gamma, a ≤ 0 | exclude | Appears only in generalized exponential integrals of real order; an extra regime of M cost with no use in upper layers | M | `gamma_inc` | no |
| `log_gamma_inc`, `log_beta_inc` (logarithms of P, Q, I) | exclude | The tail accuracy target stops at 1e-300, which `upper=True` already meets; log-space tails beyond underflow are rare and `pyst.dist` can use asymptotic tail forms there | M | `gamma_inc`, `beta_inc` | no |
| `erf(x, *, out=None)` | include | Basis of the normal CDF and of Gaussian integrals over intervals (pixel-integrated Gaussian kernels in `pyst.image`). Real and complex | M | `erfc` | yes |
| `erfc(x, *, scaled=False, out=None)` | include | Complementary error function; `scaled=True` gives exp(x²)·erfc(x), needed for normal log-tails, Mills ratios and truncated-normal moments. Complex input: `erfc(-1j*z, scaled=True)` is the Faddeeva function w(z), the basis of Voigt line shapes and the plasma dispersion function | M | — | yes |
| `faddeeva(z)` | exclude | Equals `erfc(-1j*z, scaled=True)`; one feature, one name | S | `erfc` | no |
| `erfi(x)` | exclude | Is −i·`erf`(i·x) for complex input, and 2/√π·exp(x²)·`dawson`(x) for real input | S | `erf`, `dawson` | no |
| `dawson(x, *, out=None)` | include | Dawson integral for real x: the Hilbert transform of a Gaussian (analytic signals of Gaussian pulses), Voigt profiles on the real axis, heat conduction; cheaper and more accurate than the imaginary part of complex w | S | — | yes |
| `erf_inv(y, *, out=None)` | include | Probit transforms and normal quantiles near the centre; minimax rational pieces plus one correction step | S | `erf` | yes |
| `erfc_inv(q, *, out=None)` | include | Normal quantiles in the far tail (probabilities down to 1e-300), where 1 − y would lose all digits | S | `erfc` | yes |
| Normal CDF, log CDF and quantile functions | exclude | Are `pyst.dist.Normal(0, 1).cdf`, `logcdf` and `ppf`; one feature, one name | S | `erfc`, `erfc_inv` | no |
| `ei(x, *, out=None)` | include | Exponential integral Ei for real x: moments of Gompertz and log-distributions, the logarithmic integral li(x) = Ei(log x), heat and well-flow solutions | S | — | yes |
| `en(n, x, *, out=None)` | include | Generalized exponential integral Eₙ for integer n ≥ 0 and x ≥ 0 (n = 1 is E₁): Theis well function, radiative transfer, Gompertz and shifted Gompertz moments, tail integrals of exponential families | M | `ei` | yes |
| Complex E₁ | exclude | Oscillatory integrals and scattering; no statistical use and an extra M of complex-plane regimes | M | `en` | no |
| `en` of real order p | exclude | Is x^(p−1)·Γ(1 − p, x), which needs the unregularized incomplete gamma excluded above | M | — | no |
| `si(x, *, out=None)` | include | Sine integral: step response and Gibbs overshoot of ideal low-pass filters (`pyst.signal`), Fourier integrals of sinc | S | — | yes |
| `ci(x, *, out=None)` | include | Cosine integral: the companion of Si in the same Fourier and filter integrals, antenna and radiation integrals | S | `si` | yes |
| `shi(x)`, `chi(x)` | exclude | Hyperbolic sine and cosine integrals; used mainly in physics, and their small-argument series is extra work beyond Ei and E₁ | S | `ei`, `en` | no |
| `li(x)` | exclude | Is `ei(log(x))`; its use is prime-counting estimates | S | `ei` | no |
| `fresnel(x, *, out=None)` | include | Returns `Fresnel(S, C)` (pyst.special.results), which share their auxiliary functions: Fresnel diffraction in optics, clothoid transition curves in road and rail design, the Cornu spiral | M | — | yes |
| `bessel_j(nu, x, *, out=None)` | include | Real order ν, real x. Radial solutions of wave and heat equations, Hankel transforms, characteristic functions of uniform directions (random walks of unit steps, exact Rayleigh tests in circular statistics), reference solutions for `pyst.ode` tests. Needs Debye and Olver uniform expansions near v ≈ x, Steed's continued fractions and Hankel asymptotics | L | `gamma`, `reciprocal_gamma` | yes |
| `bessel_y(nu, x, *, out=None)` | include | Second solution of Bessel's equation for the same problems; shares the J machinery and adds Temme's series for small x | M | `bessel_j` | yes |
| `bessel_i(nu, x, *, scaled=False, log=False, out=None)` | include | Real order ν, real x; `scaled=True` gives exp(−\|x\|)·I. Von Mises and Rice densities, noncentral chi-square density, Skellam pmf, the Kaiser window and Kaiser filter design (`pyst.signal`), circular statistics. `log=True` returns log I for orders and arguments where I under- or overflows even when scaled: von Mises–Fisher normalizers in high dimension (clustering of embedding vectors), noncentral chi-square log-densities; it uses the same uniform expansion | M | `gamma`, `reciprocal_gamma` | yes |
| `bessel_k(nu, x, *, scaled=False, log=False, out=None)` | include | Real order ν, x > 0; `scaled=True` gives exp(x)·K. Matérn covariance (Gaussian processes in `pyst.learn`), normal-inverse Gaussian, generalized hyperbolic, variance-gamma and generalized inverse Gaussian densities, product-of-normals density. `log=True` returns log K for large orders: generalized hyperbolic and GIG log-likelihoods, Matérn kernels with large smoothness | M | `bessel_i` | yes |
| `log_bessel_i`, `log_bessel_k` | exclude | Are `bessel_i(..., log=True)` and `bessel_k(..., log=True)`; one name per function family, with the logarithm as an option like the scaling | S | `bessel_i`, `bessel_k` | no |
| Integer-order functions (J₀, J₁, Y₀, Y₁, I₀, I₁, K₀, K₁) | exclude | Integer orders are fast paths inside the four functions above; separate names would duplicate them | S | `bessel_j`, `bessel_y`, `bessel_i`, `bessel_k` | no |
| Complex-argument Bessel functions | exclude | Needs a full set of complex-plane algorithms (uniform asymptotics, analytic continuation, Wronskian checks); used for Kelvin functions and lossy waveguides, with no statistical use | L | `bessel_j` | no |
| Hankel functions | exclude | Are J ± iY; a complex combination of two real results | S | `bessel_j`, `bessel_y` | no |
| Spherical Bessel functions | exclude | jₙ(x) = √(π/(2x))·J_(n+½)(x) and likewise for y, i, k; half-integer orders lie inside the guaranteed domain of the general functions | S | `bessel_j` | no |
| Zeros of Bessel functions | exclude | Drum modes and Fourier–Bessel series; no use in upper layers | M | `bessel_j` | no |
| Derivatives of Bessel functions | exclude | Follow from the recurrences, for example 2J′ᵥ = Jᵥ₋₁ − Jᵥ₊₁ | S | `bessel_j` | no |
| `airy_ai(x, *, derivative=False, out=None)` | include | Real x; `derivative=True` gives Ai′. Turning-point asymptotics, Chernoff's distribution (inference for isotonic and Grenander estimators), the Brownian excursion area, tails of Tracy–Widom laws | M | `bessel_i`, `bessel_k`, `bessel_j` | yes |
| `airy_bi(x, *, derivative=False, out=None)` | include | The second Airy solution, needed together with Ai for general solutions of y″ = xy (ODE reference problems); shares Ai's machinery | S | `airy_ai` | yes |
| Struve functions H and L | exclude | Acoustic radiation impedance and some electromagnetic problems; no statistical use, and the large-argument regime costs M | M | `bessel_y` | no |
| Kelvin, parabolic cylinder, Mathieu, spheroidal and Coulomb wave functions | exclude | Physics and engineering functions with no role in upper layers; each costs M to L to cover its regimes | L | — | no |
| `hyp0f1(b, x)` | exclude | Is a Bessel J or I with a power factor and `gamma(b)` | S | `bessel_j`, `bessel_i` | no |
| `hyp1f1(a, b, x, *, out=None)` | include | Kummer's confluent function for real arguments: moments of the noncentral t, noncentral chi and folded normal, the Laplace transform of the beta distribution, series of the noncentral beta density. Cancellation for large negative x and large parameters needs Kummer's transformation, recurrences and asymptotic expansions; the guaranteed domain will be narrower than the real space | L | `gamma`, `reciprocal_gamma`, `gamma_inc` | yes |
| `hyp2f1(a, b, c, x, *, out=None)` | include | Gauss hypergeometric function for real arguments and x < 1: the exact distribution of the sample correlation coefficient when ρ ≠ 0 (power and confidence intervals in `pyst.test`), the distribution of R², beta-related integrals. Linear transformations with limit forms when c − a − b or a − b is an integer | L | `gamma`, `polygamma`, `reciprocal_gamma` | yes |
| `hyperu(a, b, x)` | exclude | Tricomi's confluent function: Laplace-type integrals and a few moment formulas; L cost with no use in upper layers | L | `hyp1f1` | no |
| Generalized hypergeometric pFq and complex 1F1, 2F1 | exclude | Each is an L-sized project; no upper-layer need | L | `hyp1f1`, `hyp2f1` | no |
| `lambert_w(x, *, branch=0, out=None)` | include | Real x ≥ −1/e, branches 0 and −1: closed-form quantiles of Lambert W × F transformed distributions, explicit solutions of Michaelis–Menten kinetics (ODE reference problems), equations of the form x·eˣ = c in sample-size and queueing formulas. Halley iteration from tuned starting values | S | — | yes |
| Complex Lambert W (all branches) | exclude | Delay-differential characteristic roots; delay equations are out of scope | M | `lambert_w` | no |
| `zeta(s, *, q=1.0, out=None)` | include | Real s: Riemann zeta (q = 1, s ≠ 1, with reflection for s < 1) and Hurwitz zeta (q > 0, s > 1). Normalizers of the zeta (Zipf) and truncated Zipf distributions, `polygamma` via ζ(n + 1, x), lattice sums. Euler–Maclaurin with Bernoulli tables | M | `gamma` | yes |
| Complex-argument zeta | exclude | Analytic number theory; no use in upper layers | M | `zeta` | no |
| `polylog(s, x)` | exclude | Fermi–Dirac and Bose–Einstein integrals and the dilogarithm in physics; the only statistical case, Li₁(x) = −log(1 − x) for the log-series distribution, is elementary | M | `zeta` | no |
| `carlson_rf(x, y, z, *, out=None)` | include | Symmetric elliptic integral of the first kind; Carlson's forms are the computational base of all elliptic integrals and of integrals reducible to them, with a duplication algorithm that converges uniformly | S | — | yes |
| `carlson_rd(x, y, z, *, out=None)` | include | Symmetric integral of the second kind; base of `elliptic_e` | S | — | yes |
| `carlson_rj(x, y, z, p, *, out=None)` | include | Symmetric integral of the third kind, including the Cauchy principal value for p < 0; base of `elliptic_pi` | S | `carlson_rf`, `carlson_rd` | yes |
| `carlson_rg(x, y, z, *, out=None)` | include | Completely symmetric integral of the second kind: surface area of an ellipsoid, the second-kind integral in symmetric form | S | `carlson_rf`, `carlson_rd` | yes |
| `carlson_rc(x, y)` | exclude | Is `carlson_rf(x, y, y)` and an elementary arctangent or inverse hyperbolic form; kept internal for `carlson_rj` | S | — | no |
| `elliptic_k(m, *, phi=None, out=None)` | include | Complete integral K(m), or the incomplete F(φ \| m) when `phi` is given; parameter m = k². Pendulum periods, arc lengths, magnetic fields of current loops, elliptic (Cauer) filter design in `pyst.signal` | S | `carlson_rf` | yes |
| `elliptic_e(m, *, phi=None, out=None)` | include | Complete E(m), or incomplete E(φ \| m): ellipse perimeters, ellipsoid surfaces, elastic curves | S | `carlson_rf`, `carlson_rd` | yes |
| `elliptic_pi(n, m, *, phi=None, out=None)` | include | Complete or incomplete integral of the third kind: gravitational and magnetic fields of rings, geodesic problems; cheap once `carlson_rj` exists | S | `carlson_rj` | yes |
| `jacobi_elliptic(u, m, *, out=None)` | include | Returns `JacobiElliptic(sn, cn, dn)` (pyst.special.results): pole and zero placement of elliptic filters in `pyst.signal`, exact solutions of the nonlinear pendulum and Duffing oscillator (ODE reference problems). Accuracy near m → 1 and for large u needs care | M | `elliptic_k` | yes |
| Jacobi theta, nome, Weierstrass functions | exclude | Number theory and physics; not needed by upper layers | M | `elliptic_k` | no |
| Heuman's lambda and Jacobi's zeta function | exclude | Compositions of K, E and F | S | `elliptic_k`, `elliptic_e` | no |
| Orthogonal polynomials (Legendre, Chebyshev, Hermite, Laguerre, Jacobi, Gegenbauer) | exclude | Their evaluation, series and quadrature nodes belong to the orthogonal bases of `pyst.poly`; one path per feature | M | — | no |
| Associated Legendre functions and spherical harmonics | exclude | Geodesy and quantum mechanics; not needed by upper layers | M | — | no |
| `logistic(x, *, out=None)` | include | Inverse logit: logistic regression, classifiers and calibration in `pyst.learn`; computed without overflow for large \|x\| | S | — | yes |
| `logit(p, *, out=None)` | include | Logit link and log-odds; accurate near p = 0 and p = 1 through `log1p` | S | — | yes |
| `softplus(x, *, out=None)` | include | log(1 + eˣ) without overflow: Bernoulli and logistic log-likelihoods; log σ(x) = −softplus(−x) exactly | S | — | yes |
| `log_logistic(x)` | exclude | Is `-softplus(-x)` with no loss of accuracy | S | `softplus` | no |
| `log_add_exp(x, y, *, out=None)` | include | log(eˣ + eʸ) element-wise: forward–backward recursions of hidden Markov models (`pyst.ts`), mixture likelihoods (`pyst.cluster`), summing probabilities held as logarithms | S | — | yes |
| `log_sub_exp(x, y, *, out=None)` | include | log(eˣ − eʸ) for x ≥ y: log-survival from a log-CDF (`log_sub_exp(0, l)` is log(1 − eˡ)), differences of CDFs in log space for interval-censored and ordinal likelihoods | S | — | yes |
| `log_sum_exp`, `softmax`, `log_softmax` | exclude | Axis-wise reductions and normalizations; they belong with the reductions at the top level, which own axis handling and deterministic blocked summation | S | — | no |
| `x_log_y(x, y, *, out=None)` | include | x·log y with 0·log 0 = 0: entropy, Kullback–Leibler divergence, deviance and multinomial log-likelihoods | S | — | yes |
| `x_log1p_y(x, y, *, out=None)` | include | x·log(1 + y) with the same zero rule: binomial log-likelihood terms k·log(1 − p) accurate for small p | S | — | yes |
| `log1pmx(x)` | exclude | log(1 + x) − x is an internal kernel of `gamma_inc` and of saddle-point pmfs; `pyst.dist` reaches it through the C++ internals | S | — | no |
| `exprel(x)` | exclude | (eˣ − 1)/x is `expm1(x) / x` within about 1.5 ULP except at the removable point x = 0; rarely needed | S | — | no |
| Box–Cox transform and its inverse | exclude | Statistical transform; belongs to `pyst.stats` | S | — | no |
| `gcd(a, b, *, out=None)` | include | Integers and bool, promoted like the arithmetic operators: rational resampling factors in `pyst.signal`, reduction of fractions, periodicity of lattices | S | — | yes |
| `lcm(a, b, *, out=None)` | include | Integers and bool, promoted like the arithmetic operators: common periods and grid sizes, the companion of `gcd` | S | `gcd` | yes |
| Primes (`is_prime`, prime lists) | exclude | Number theory is outside the library's subjects; the prime bases of Halton sequences in `pyst.random` are a fixed internal table | S | — | no |
| `owens_t(h, a, *, out=None)` | include | Owen's T function: skew-normal CDF, bivariate normal probabilities of orthants and rectangles, noncentral t CDF at integer degrees of freedom. Patefield–Tandy selection of six methods | M | `erf`, `erfc` | yes |
| `marcum_q(m, a, b)` | exclude | Is the survival function of the noncentral chi distribution; belongs to `pyst.dist` as a distribution method | M | `gamma_inc`, `bessel_i` | no |
| Kolmogorov and Smirnov distribution functions | exclude | Limiting and exact Kolmogorov–Smirnov distributions are distribution objects in `pyst.dist`, used by `pyst.test` | M | — | no |
| `voigt_profile(x, sigma, gamma)` | exclude | A density (normal convolved with Cauchy); built in `pyst.dist` or `pyst.signal` from `erfc(z, scaled=True)` | S | `erfc` | no |
| Complex `polygamma` | exclude | Used in complex asymptotics of characteristic functions; no upper-layer need, M cost | M | `log_gamma` | no |
| Wright omega, Mittag-Leffler, Debye and Fermi–Dirac functions | exclude | Specialised physics and fractional-calculus functions; no upper-layer need | M | — | no |
| `agm(a, b)`, Bernoulli numbers | exclude | Internal tools of the elliptic and zeta algorithms, not features of their own | S | — | no |
| `sinpi(x)`, `cospi(x)` | exclude | Accurate sin(πx) and cos(πx) are internal kernels of the reflection formulas of `gamma`, `polygamma` and `zeta`, not features of their own | S | — | no |

## Needed by upper layers

**C++ internals for `pyst.dist`.** Distribution code calls the C++ kernels directly, so
`pyst::special` exposes in a stable internal header, besides every public function:
- the prefix factors xᵃe⁻ˣ/Γ(a + 1) and xᵃ(1 − x)ᵇ/(a·B(a, b)), computed without overflow, which
  the recurrences P(a + 1, x) = P(a, x) − prefix and Iₓ(a + 1, b) = Iₓ(a, b) − prefix need;
- `log1pmx`, the Stirling remainder of log Γ and the deviance term bd0 for saddle-point binomial,
  Poisson and negative binomial pmfs;
- versions of `gamma_inc` and `beta_inc` that return P and Q (or I and 1 − I) together.

**L3.**
- `pyst.dist`, continuous: gamma, chi-square, Erlang (`gamma_inc`, `gamma_inc_inv`); beta,
  Student t, F (`beta_inc`, `beta_inc_inv`); normal and log-normal CDF, log CDF and quantile in the
  tails (`erfc(scaled=True)`, `erfc_inv`, `erf_inv`); skew-normal and bivariate normal (`owens_t`);
  von Mises, von Mises–Fisher, Rice (`bessel_i`, also with `log=True`); normal-inverse Gaussian,
  generalized hyperbolic, variance gamma, GIG (`bessel_k`, also with `log=True`); every density
  (`log_gamma`, `log_beta`, `pochhammer`); entropies (`polygamma(0, ·)`).
- `pyst.dist`, discrete: binomial, negative binomial (`beta_inc`, `beta_inc_inv`); Poisson
  (`gamma_inc`); Skellam (`bessel_i(scaled=True)`); zeta and truncated Zipf (`zeta(s, q=q)`).
- `pyst.dist`, noncentral distributions: noncentral chi-square, F, beta and t are Poisson mixtures
  summed from the mode outwards with the recurrences above; they need relative accuracy of
  `gamma_inc` and `beta_inc` for parameters up to about 10⁶, the prefix factors, and `log_gamma`
  for the Poisson weights. Noncentral t also needs `owens_t` (integer degrees of freedom) and
  `erfc`; moments of noncentral t and chi need `hyp1f1`.
- `pyst.dist` fitting: `polygamma` with n = 0 and n = 1 for gamma, beta, Dirichlet and negative
  binomial maximum likelihood.
- `pyst.test`: everything through `pyst.dist`; additionally the exact distribution of the
  correlation coefficient under ρ ≠ 0 (`hyp2f1`), power of t, F and chi-square tests (noncentral
  distributions), exact binomial and Poisson intervals (`beta_inc_inv`, `gamma_inc_inv`).
- `pyst.regress`: link functions and likelihoods (`logistic`, `logit`, `softplus`,
  `log_sub_exp` for ordinal and censored models); negative binomial and beta regression
  (`polygamma`, `log_gamma`).
- `pyst.ts`: hidden Markov recursions (`log_add_exp`).
- `pyst.stats`: entropy and divergences (`x_log_y`); circular statistics (`bessel_i`).
- `pyst.bayes`: conjugate posteriors and marginal likelihoods (`log_gamma`, `log_beta`,
  `log_add_exp`, `log_sub_exp`).
- `pyst.smooth`: von Mises kernels on the circle (`bessel_i(scaled=True)`).

**L2.**
- `pyst.signal`: Kaiser window and Kaiser filter design (`bessel_i` of order 0), elliptic filter
  design (`elliptic_k`, `jacobi_elliptic`), rational resampling (`gcd`), ideal filter responses
  (`si`).
- `pyst.poly` and `pyst.calculus`: Gauss–Jacobi, generalized Gauss–Laguerre and Gauss–Hermite
  weights and normalizations (`log_gamma`, `log_beta`, `gamma`).
- `pyst.ode`: closed-form reference solutions for tests (`airy_ai`, `airy_bi`, `bessel_j`,
  `bessel_y`, `jacobi_elliptic`, `lambert_w`).
- `pyst.image`: Gaussian kernels integrated over pixels (`erf`).

**L4.**
- `pyst.learn`: logistic losses, calibration and classifiers (`logistic`, `logit`, `softplus`,
  `log_add_exp`); Matérn kernels for Gaussian processes (`bessel_k(scaled=True)`,
  `bessel_k(log=True)`); probit Gaussian-process classification (`erfc`); naive Bayes
  (`log_add_exp`).
- `pyst.cluster`: mixture likelihoods (`log_add_exp`); von Mises–Fisher mixtures in high
  dimension (`bessel_i(log=True)`).
- `pyst.text`: variational topic models (`polygamma(0, ·)`, `log_gamma`).

## Rows to review

**Owner rules (decided)**

- **Rule A (decided)**: "top-level element-wise functions, reductions and cumulative operations
  accept `Series` and `DataFrame` and keep column names". This module's element-wise functions
  follow the top level: the rows marked `yes` in the Frames column become `yes` if
  the rule is accepted and `no` otherwise.
- **Rule C (decided)**: "float32 results meet the float32 accuracy contract; how a kernel reaches
  it (float64 evaluation and rounding, or a dedicated float32 kernel chosen when benchmarks require
  it) is an implementation choice".

**Decided**

- `hyp1f1`, `hyp2f1`: included.
- `bessel_j`, `bessel_y` of real order: included.
- `airy_ai`, `airy_bi`: included.
- `fresnel`: included.
- `jacobi_elliptic`: included.
- Complex-argument Bessel and Airy functions: excluded.
- `log_gamma_inc`, `log_beta_inc`: excluded.
- `polylog`, `hyperu`: excluded.
- `shi`, `chi`, Struve functions: excluded.
- `polygamma(n, x)` accepts n = 0; no `digamma`, no `trigamma`.
- Logarithms of Bessel I and K: the `log=` option of `bessel_i` and `bessel_k`; no `log_bessel_i`,
  no `log_bessel_k`.
- Complex input: accepted by `gamma`, `log_gamma`, `erf` and `erfc` only.
- `log_add_exp`, `log_sub_exp`, `logistic`, `logit`, `softplus`, `x_log_y`, `x_log1p_y`: here, as
  element-wise helpers; the axis-wise `log_sum_exp`, `softmax` and `log_softmax` are top level.

**Decided with the owner**
- Rules A and C are accepted and recorded in the conventions. Element-wise functions of this
  module accept frames and keep column names.
