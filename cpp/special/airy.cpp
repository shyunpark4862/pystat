// SPDX-License-Identifier: MIT
/**
 * @file
 * Airy functions Ai and Bi and their derivatives (docs/design/special.md section 13).
 */

#include <cmath>
#include <cstddef>
#include <limits>

#include "special/approx.hpp"
#include "special/batch.hpp"
#include "special/double_double.hpp"
#include "special/kernels.hpp"
#include "special/special.hpp"

namespace pyst::special {

namespace {

/** zeta = (2/3) t^(3/2) in double-double. */
DD airy_zeta(double t) {
    return sqrt_dd(DD{t, 0.0}) * t * 2.0 / 3.0;
}

/**
 * Ai, Ai', Bi or Bi' for |x| <= 2 from fits in x itself, the zeros of Ai' and Bi in this range
 * factored out as x - z with z in double-double, so that only the fit and the last product round.
 */
template <bool Second, bool Derivative>
double airy_mid(double x) {
    if (Second == Derivative) {
        return Second ? detail::piecewise_indexed<kAiryBipMid>(x)
                      : detail::piecewise_indexed<kAiryAiMid>(x);
    }
    DD z = Second ? kAiryBiRoot : kAiryAipRoot;
    DD factor = two_sum(x, -z.hi) - z.lo;
    double f = Second ? detail::piecewise_indexed<kAiryBiMid>(x)
                      : detail::piecewise_indexed<kAiryAipMid>(x);
    return to_double(factor * f);
}

/**
 * Ai, Ai', Bi or Bi' for x > 2: Ai = e^-zeta x^(-1/4) A(t), Ai' = -e^-zeta x^(1/4) A'(t),
 * Bi = e^zeta x^(-1/4) B(t), Bi' = e^zeta x^(1/4) B'(t) with zeta = (2/3) x^(3/2) in
 * double-double and t = 1/zeta, the fits smooth on pieces of width 1/32 up to x = inf. The factor
 * e^(-+zeta) is formed from the double-double zeta as m 2^e, so neither the rounding of zeta nor
 * the range of exp limits the result.
 */
template <bool Second, bool Derivative>
double airy_positive(double x) {
    DD zeta = airy_zeta(x);
    double t = 1.0 / zeta.hi;
    double q = std::sqrt(std::sqrt(x));
    double f = 0;
    if (Second) {
        f = Derivative ? detail::piecewise_indexed<kAiryBipLarge>(t)
                       : detail::piecewise_indexed<kAiryBiLarge>(t);
    } else {
        f = Derivative ? -detail::piecewise_indexed<kAiryAipLarge>(t)
                       : detail::piecewise_indexed<kAiryAiLarge>(t);
    }
    double v = Derivative ? f * q : f / q;
    int e = 0;
    DD m = detail::exp_split(Second ? zeta : -zeta, e);
    return detail::scaled_to_double(m * v, e);
}

/**
 * zeta from which the double-double zeta of airy_zeta, with a relative error of about 2^-104,
 * leaves the phase of Ai(-z) and Bi(-z) uncertain by more than about 2^-54 (z near 1.4e10): no
 * accurate reduction is possible beyond it, and the result is nan.
 */
constexpr double kAiryPhaseLimit = 0x1p50;

/**
 * Ai, Ai', Bi or Bi' at -z for z > 2 by their modulus and phase parts in t = 1/zeta (fits on
 * pieces of width 1/32 up to z = inf), with chi = zeta - pi/4:
 * sqrt(pi) z^(1/4) Ai(-z) = P cos chi + t Q sin chi, sqrt(pi) z^(1/4) Bi(-z) = t Q cos chi -
 * P sin chi, sqrt(pi) z^(-1/4) Ai'(-z) = R sin chi - t S cos chi and sqrt(pi) z^(-1/4) Bi'(-z) =
 * R cos chi + t S sin chi. chi is reduced from zeta.hi with the shift inside the reduction
 * (sincos_shifted), and the low part of zeta turns the result by its angle: to first order below
 * 2^-30, by its sine and cosine above, where zeta grows large.
 */
template <bool Second, bool Derivative>
double airy_negative(double z) {
    DD zeta = airy_zeta(z);
    if (!(zeta.hi < kAiryPhaseLimit)) {
        return kNan;
    }
    double t = 1.0 / zeta.hi;
    double s = 0;
    double c = 0;
    detail::sincos_shifted(zeta.hi, 1, s, c);
    double delta = zeta.lo;
    if (std::fabs(delta) > 0x1p-30) {
        double sd = std::sin(delta);
        double cd = std::cos(delta);
        double sr = std::fma(s, cd, c * sd);
        c = std::fma(c, cd, -s * sd);
        s = sr;
    } else {
        double sr = std::fma(delta, c, s);
        c = std::fma(-delta, s, c);
        s = sr;
    }
    double q = std::sqrt(std::sqrt(z));
    if (Derivative) {
        double r = detail::piecewise_indexed<kAiryR>(t);
        double w = t * detail::piecewise_indexed<kAiryS>(t);
        double v = Second ? std::fma(r, c, w * s) : std::fma(r, s, -w * c);
        return kInvSqrtPiDd.hi * q * v;
    }
    double p = detail::piecewise_indexed<kAiryP>(t);
    double w = t * detail::piecewise_indexed<kAiryQ>(t);
    double v = Second ? std::fma(w, c, -p * s) : std::fma(p, c, w * s);
    return kInvSqrtPiDd.hi * v / q;
}

/** Ai (Second = false) or Bi, or their derivatives, at x. */
template <bool Second, bool Derivative>
double airy_one(double x) {
    if (std::isnan(x)) {
        return x;
    }
    if (std::isinf(x)) {
        if (x > 0) {
            return Second ? kInf : (Derivative ? -0.0 : 0.0);
        }
        // Ai and Bi decay like |x|^(-1/4) while they oscillate; their derivatives grow.
        return Derivative ? kNan : 0.0;
    }
    if (std::fabs(x) <= 2.0) {
        return airy_mid<Second, Derivative>(x);
    }
    return x > 0 ? airy_positive<Second, Derivative>(x) : airy_negative<Second, Derivative>(-x);
}

} // namespace

double airy(double x, bool second, bool derivative) {
    if (second) {
        return derivative ? airy_one<true, true>(x) : airy_one<true, false>(x);
    }
    return derivative ? airy_one<false, true>(x) : airy_one<false, false>(x);
}

void airy_ai(const double* x, double* y, std::int64_t n, bool derivative, DomainCount& count) {
    if (derivative) {
        detail::batch<1>(
            kDomainAiryAiDerivative, [](double a) { return airy_one<false, true>(a); }, {x}, y, n,
            count);
    } else {
        detail::batch<1>(
            kDomainAiryAi, [](double a) { return airy_one<false, false>(a); }, {x}, y, n, count);
    }
}

void airy_bi(const double* x, double* y, std::int64_t n, bool derivative, DomainCount& count) {
    if (derivative) {
        detail::batch<1>(
            kDomainAiryBiDerivative, [](double a) { return airy_one<true, true>(a); }, {x}, y, n,
            count);
    } else {
        detail::batch<1>(
            kDomainAiryBi, [](double a) { return airy_one<true, false>(a); }, {x}, y, n, count);
    }
}

} // namespace pyst::special
