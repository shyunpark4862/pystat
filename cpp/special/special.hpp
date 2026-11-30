// SPDX-License-Identifier: MIT
/**
 * @file
 * Kernels of pyst.special (docs/design/special.md section 1). This header is the API for upper
 * layers.
 *
 * Batched kernels are the entry point for arrays. Each Python function has one or more batched
 * overloads of the same name, with the arguments in the same order: contiguous float64 inputs,
 * then the contiguous outputs, the element count, the options of the Python function, and a
 * DomainCount that receives the number of elements outside the guaranteed accuracy domain of
 * contracts/special.toml (docs/design/special.md section 1). Each element's inputs are read before
 * its outputs are written, so an output may be one of the inputs. For strided input of any dtype,
 * broadcasting and parallel blocks use the drivers of special/driver.hpp.
 *
 * Scalar kernels take and return float64 and do not count; they are the building blocks for code
 * that evaluates a special function inside its own loop. Every kernel returns nan outside its
 * mathematical domain.
 */

#pragma once

#include <complex>
#include <cstdint>
#include <span>

#include "special/double_double.hpp"

namespace pyst::special {

/** The number of elements of a batched call that lay outside the guaranteed accuracy domain. */
struct DomainCount {
    std::int64_t outside = 0;
};

using Complex = std::complex<double>;

// --- Scalar kernels ------------------------------------------------------------------------------

double logistic(double x);
double logit(double p);
double softplus(double x);
double log_add_exp(double x, double y);
double log_sub_exp(double x, double y);
double x_log_y(double x, double y);
double x_log1p_y(double x, double y);

/** The greatest common divisor of |a| and |b| (wrapping for INT64_MIN). */
std::int64_t gcd(std::int64_t a, std::int64_t b);

/** The least common multiple of |a| and |b|, 0 when either is 0 (wrapping on overflow). */
std::int64_t lcm(std::int64_t a, std::int64_t b);

double erf(double x);
double erfc(double x);

/** exp(x^2) erfc(x). */
double erfcx(double x);

double dawson(double x);
double erf_inv(double y);
double erfc_inv(double q);

/** sin(pi x) and cos(pi x) with exact argument reduction; nan for infinite x. */
double sinpi(double x);
double cospi(double x);

/** sin(pi z) and cos(pi z) for z = hi + lo, reduced exactly. */
double sinpi_dd(DD z);
double cospi_dd(DD z);

/** log Gamma(z) for z > 0 in double-double. */
DD lgamma_dd(DD z);

/**
 * Legendre's continued fraction 1 / (x + 1 - a - 1 (1 - a) / (x + 3 - a - 2 (2 - a) / ...)) =
 * e^x x^-a Gamma(a, x) for x > 0, by the modified Lentz method in double-double; it converges
 * fast for x well beyond a.
 */
DD legendre_fraction_dd(double a, double x);

/**
 * log Gamma(z) for 0 < z < 2^52 with about 70 bits: the absolute error is below
 * 2e-21 (z + 8) + 1e-20, enough for float64 results within 0.51 ULP where the double-double of
 * lgamma_dd is not needed.
 */
DD lgamma_ext(DD z);

/**
 * Gamma(a_0) ... Gamma(a_(k-1)) / (Gamma(b_0) ... Gamma(b_(l-1))) = m exp(e) with m and e
 * double-doubles (about 70 bits) and `error` a bound on the absolute error of log |m| + e. False,
 * with nothing set, unless every argument lies within 2^-300 <= |z| <= 256 off the poles.
 */
bool gamma_ratio(std::span<const DD> numerator, std::span<const DD> denominator, DD& m, DD& e,
                 double& error);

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
void fresnel(double x, double& s, double& c);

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
Complex gamma(Complex z);
Complex log_gamma(Complex z);
Complex erf(Complex z);
Complex erfc(Complex z);
Complex erfcx(Complex z);

/** Owen's T function T(h, a). */
double owens_t(double h, double a);

/** Lambert W on branch 0 or -1 (`branch` is 0 or -1). */
double lambert_w(double x, double branch);

// --- Batched kernels: the Python functions of pyst.special ---------------------------------------

void logistic(const double* x, double* y, std::int64_t n, DomainCount& count);
void logit(const double* p, double* y, std::int64_t n, DomainCount& count);
void softplus(const double* x, double* y, std::int64_t n, DomainCount& count);
void log_add_exp(const double* x, const double* y, double* r, std::int64_t n, DomainCount& count);
void log_sub_exp(const double* x, const double* y, double* r, std::int64_t n, DomainCount& count);
void x_log_y(const double* x, const double* y, double* r, std::int64_t n, DomainCount& count);
void x_log1p_y(const double* x, const double* y, double* r, std::int64_t n, DomainCount& count);
void gcd(const std::int64_t* a, const std::int64_t* b, std::int64_t* r, std::int64_t n);
void lcm(const std::int64_t* a, const std::int64_t* b, std::int64_t* r, std::int64_t n);

// The float32 kernels of the functions that have them (docs/design/special.md section 1): float32
// inputs and outputs, within the float32 tolerances of contracts/special.toml.
void logistic(const float* x, float* y, std::int64_t n, DomainCount& count);
void logit(const float* p, float* y, std::int64_t n, DomainCount& count);
void softplus(const float* x, float* y, std::int64_t n, DomainCount& count);
void gamma(const float* x, float* y, std::int64_t n, DomainCount& count);
void log_gamma(const float* x, float* y, std::int64_t n, DomainCount& count);

void erf(const double* x, double* y, std::int64_t n, DomainCount& count);

/** erfc(x), or exp(x^2) erfc(x) when `scaled`. */
void erfc(const double* x, double* y, std::int64_t n, bool scaled, DomainCount& count);
void dawson(const double* x, double* y, std::int64_t n, DomainCount& count);
void erf_inv(const double* y, double* x, std::int64_t n, DomainCount& count);
void erfc_inv(const double* q, double* x, std::int64_t n, DomainCount& count);
void erf(const Complex* z, Complex* w, std::int64_t n, DomainCount& count);
void erfc(const Complex* z, Complex* w, std::int64_t n, bool scaled, DomainCount& count);

void gamma(const double* x, double* y, std::int64_t n, DomainCount& count);
void gamma(const Complex* z, Complex* w, std::int64_t n, DomainCount& count);

/** log |Gamma(x)|. */
void log_gamma(const double* x, double* y, std::int64_t n, DomainCount& count);

/** The sign of Gamma(x) and log |Gamma(x)|. */
void log_gamma(const double* x, double* sign, double* y, std::int64_t n, DomainCount& count);
void log_gamma(const Complex* z, Complex* w, std::int64_t n, DomainCount& count);
void reciprocal_gamma(const double* x, double* y, std::int64_t n, DomainCount& count);
void polygamma(const double* order, const double* x, double* y, std::int64_t n, DomainCount& count);
void zeta(const double* s, const double* q, double* y, std::int64_t n, DomainCount& count);
void pochhammer(const double* x, const double* m, double* y, std::int64_t n, DomainCount& count);
void beta(const double* a, const double* b, double* y, std::int64_t n, DomainCount& count);
void log_beta(const double* a, const double* b, double* y, std::int64_t n, DomainCount& count);
void binomial(const double* m, const double* k, double* y, std::int64_t n, DomainCount& count);

void gamma_inc(const double* a, const double* x, double* y, std::int64_t n, bool upper,
               DomainCount& count);
void gamma_inc_inv(const double* a, const double* p, double* y, std::int64_t n, bool upper,
                   DomainCount& count);
void beta_inc(const double* a, const double* b, const double* x, double* y, std::int64_t n,
              bool upper, DomainCount& count);
void beta_inc_inv(const double* a, const double* b, const double* p, double* y, std::int64_t n,
                  bool upper, DomainCount& count);

void ei(const double* x, double* y, std::int64_t n, DomainCount& count);
void en(const double* order, const double* x, double* y, std::int64_t n, DomainCount& count);
void si(const double* x, double* y, std::int64_t n, DomainCount& count);
void ci(const double* x, double* y, std::int64_t n, DomainCount& count);
void fresnel(const double* x, double* s, double* c, std::int64_t n, DomainCount& count);

/** Lambert W on branch 0 or -1. */
void lambert_w(const double* x, double* y, std::int64_t n, int branch, DomainCount& count);

void carlson_rf(const double* x, const double* y, const double* z, double* r, std::int64_t n,
                DomainCount& count);
void carlson_rd(const double* x, const double* y, const double* z, double* r, std::int64_t n,
                DomainCount& count);
void carlson_rg(const double* x, const double* y, const double* z, double* r, std::int64_t n,
                DomainCount& count);
void carlson_rj(const double* x, const double* y, const double* z, const double* p, double* r,
                std::int64_t n, DomainCount& count);

/** K(m), or F(phi | m) when `phi` is given. */
void elliptic_k(const double* m, double* y, std::int64_t n, DomainCount& count);
void elliptic_k(const double* m, const double* phi, double* y, std::int64_t n, DomainCount& count);

/** E(m), or E(phi | m) when `phi` is given. */
void elliptic_e(const double* m, double* y, std::int64_t n, DomainCount& count);
void elliptic_e(const double* m, const double* phi, double* y, std::int64_t n, DomainCount& count);

/** Pi(n | m), or Pi(n; phi | m) when `phi` is given. */
void elliptic_pi(const double* characteristic, const double* m, double* y, std::int64_t n,
                 DomainCount& count);
void elliptic_pi(const double* characteristic, const double* m, const double* phi, double* y,
                 std::int64_t n, DomainCount& count);
void jacobi_elliptic(const double* u, const double* m, double* sn, double* cn, double* dn,
                     std::int64_t n, DomainCount& count);
void owens_t(const double* h, const double* a, double* y, std::int64_t n, DomainCount& count);

void bessel_i(const double* nu, const double* x, double* y, std::int64_t n, bool scaled, bool log,
              DomainCount& count);
void bessel_k(const double* nu, const double* x, double* y, std::int64_t n, bool scaled, bool log,
              DomainCount& count);
void bessel_j(const double* nu, const double* x, double* y, std::int64_t n, DomainCount& count);
void bessel_y(const double* nu, const double* x, double* y, std::int64_t n, DomainCount& count);
void airy_ai(const double* x, double* y, std::int64_t n, bool derivative, DomainCount& count);
void airy_bi(const double* x, double* y, std::int64_t n, bool derivative, DomainCount& count);
void hyp1f1(const double* a, const double* b, const double* x, double* y, std::int64_t n,
            DomainCount& count);
void hyp2f1(const double* a, const double* b, const double* c, const double* x, double* y,
            std::int64_t n, DomainCount& count);

} // namespace pyst::special
