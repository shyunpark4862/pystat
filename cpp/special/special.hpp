// SPDX-License-Identifier: MIT
/**
 * @file
 * Scalar kernels of pyst.special (docs/design/special.md). Every kernel takes and returns
 * float64 and returns nan outside its mathematical domain. Distribution code calls these directly.
 */

#pragma once

#include <complex>
#include <cstdint>

#include "special/double_double.hpp"

namespace pyst::special {

double logistic(double x);
double logit(double p);
double softplus(double x);
double log_add_exp(double x, double y);
double log_sub_exp(double x, double y);
double xlogy(double x, double y);
double xlog1py(double x, double y);

/** The greatest common divisor of |a| and |b| (wrapping for INT64_MIN). */
std::int64_t gcd(std::int64_t a, std::int64_t b);

/** The least common multiple of |a| and |b|, 0 when either is 0 (wrapping on overflow). */
std::int64_t lcm(std::int64_t a, std::int64_t b);

double erf(double x);
double erfc(double x);

/** exp(x^2) erfc(x). */
double erfcx(double x);

double dawson(double x);
double erfinv(double y);
double erfcinv(double q);

/** sin(pi x) and cos(pi x) with exact argument reduction; nan for infinite x. */
double sinpi(double x);
double cospi(double x);

/** sin(pi z) and cos(pi z) for z = hi + lo, reduced exactly. */
double sinpi_dd(DD z);
double cospi_dd(DD z);

/** log Gamma(z) for z > 0 in double-double. */
DD lgamma_dd(DD z);

double gamma(double x);

/** log |Gamma(x)|. */
double log_gamma(double x);

/** The sign of Gamma(x): +-1, or nan at the poles. */
double gamma_sign(double x);

double reciprocal_gamma(double x);
double digamma(double x);

/** psi^(n)(x) for integer n >= 0 (nan for other n). */
double polygamma(double n, double x);

/** Riemann zeta(s) for q = 1 (s != 1), Hurwitz zeta(s, q) for s > 1, q > 0. */
double zeta(double s, double q);

/** Gamma(x + m) / Gamma(x). */
double pochhammer(double x, double m);

double beta(double a, double b);

/** log B(a, b) for a, b > 0 in double-double. */
DD log_beta_dd(double a, double b);

/** log |B(a, b)|. */
double log_beta(double a, double b);

double binomial(double n, double k);

/** The regularized incomplete gamma function P(a, x), or Q(a, x) = 1 - P when `upper`. */
double gamma_inc(double a, double x, bool upper);

/** The x with P(a, x) = p, or Q(a, x) = p when `upper`. */
double gamma_inc_inv(double a, double p, bool upper);

/** The regularized incomplete beta function I_x(a, b), or 1 - I_x(a, b) when `upper`. */
double beta_inc(double a, double b, double x, bool upper);

/** The x with I_x(a, b) = p, or 1 - I_x(a, b) = p when `upper`. */
double beta_inc_inv(double a, double b, double p, bool upper);

/** The exponential integral Ei(x). */
double ei(double x);

/** The generalized exponential integral E_n(x) for integer n >= 0 and x >= 0. */
double en(double n, double x);

/** The sine integral Si(x) and the cosine integral Ci(x) (x > 0). */
double si(double x);
double ci(double x);

/** The Fresnel integrals S(x) and C(x) with kernel sin(pi t^2 / 2) and cos(pi t^2 / 2). */
double fresnel_s(double x);
double fresnel_c(double x);

/** Carlson's symmetric elliptic integrals; R_J gives the Cauchy principal value for p < 0. */
double carlson_rf(double x, double y, double z);
double carlson_rd(double x, double y, double z);
double carlson_rj(double x, double y, double z, double p);
double carlson_rg(double x, double y, double z);

/** Complete elliptic integrals of parameter m = k^2. */
double elliptic_k(double m);
double elliptic_e(double m);
double elliptic_pi(double n, double m);

/** Incomplete elliptic integrals F(phi | m), E(phi | m), Pi(n; phi | m). */
double elliptic_f(double phi, double m);
double elliptic_e_incomplete(double phi, double m);
double elliptic_pi_incomplete(double n, double phi, double m);

/** Jacobi's elliptic functions sn, cn, dn of u with parameter m. */
void jacobi_elliptic(double u, double m, double& sn, double& cn, double& dn);

/** Modified Bessel functions of real order: `scaled` gives e^-|x| I or e^x K, `log` the logarithm
 * (of the scaled value when both are set). */
double bessel_i(double nu, double x, bool scaled, bool log);
double bessel_k(double nu, double x, bool scaled, bool log);

/** Bessel functions J_nu(x) and Y_nu(x) of real order (Y is nan for x < 0). */
void bessel_jy(double nu, double x, double& j, double& y);

/** Airy functions of real x: Ai (or Bi when `second`), or their derivative when `derivative`. */
double airy(double x, bool second, bool derivative);

/** Kummer's confluent hypergeometric function 1F1(a; b; x). */
double hyp1f1(double a, double b, double x);

/** The Gauss hypergeometric function 2F1(a, b; c; x) for real x < 1. */
double hyp2f1(double a, double b, double c, double x);

/** Complex Gamma, its continuous principal logarithm, and the error functions of complex
 * argument (erfcx(z) = exp(z^2) erfc(z)). */
std::complex<double> gamma(std::complex<double> z);
std::complex<double> log_gamma(std::complex<double> z);
std::complex<double> erf(std::complex<double> z);
std::complex<double> erfc(std::complex<double> z);
std::complex<double> erfcx(std::complex<double> z);

/** Owen's T function T(h, a). */
double owens_t(double h, double a);

/** Lambert W on branch 0 or -1 (`branch` is 0 or -1). */
double lambert_w(double x, double branch);

} // namespace pyst::special
