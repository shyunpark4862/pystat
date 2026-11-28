// SPDX-License-Identifier: MIT
/**
 * @file
 * Scalar kernels of pyst.special (docs/design/special.md). Every kernel takes and returns
 * float64 and returns nan outside its mathematical domain. Distribution code calls these directly.
 */

#pragma once

#include <cstdint>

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

} // namespace pyst::special
