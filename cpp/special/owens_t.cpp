// SPDX-License-Identifier: MIT
/**
 * @file
 * Owen's T function (docs/design/special.md section 10).
 */

#include <cmath>
#include <cstddef>
#include <limits>

#include "special/approx.hpp"
#include "special/batch.hpp"
#include "special/double_double.hpp"
#include "special/special.hpp"

namespace pyst::special {

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kTwoOverSqrtPi = 0x1.20dd750429b6dp0;
constexpr double kInvTwoPi = 0x1.45f306dc9c883p-3;
constexpr DD kInvTwoPiDd{0x1.45f306dc9c883p-3, -0x1.6b01ec5417056p-57};
// Panel width in units of 1/h of the quadrature in owens_t_small_a. Measured against 40-digit
// quadrature over h in [0.05, 45] and a in (0, 1], 20 nodes on panels of 3/h are within 2e-25
// relative (1/h panels: 2e-27, 5/h: 2e-21, 10/h: 1e-12). Wider panels put larger arguments of
// exp into the first panel, whose rounding (about the argument times one ULP) shows at 4/h.
constexpr double kPanelWidth = 3.0;

/**
 * The upper normal tail Q(x) = erfc(x / sqrt 2) / 2 of x = hi + lo, with x / sqrt 2 formed in
 * double-double and its low part applied to first order (the relative sensitivity of Q grows like
 * x^2).
 */
double normal_q(DD x) {
    DD y = x * kInvSqrt2;
    double c = erfc(y.hi);
    if (y.hi > 0.5) {
        c *= 1.0 - y.lo * kTwoOverSqrtPi / erfcx(y.hi);
    } else {
        c -= kTwoOverSqrtPi * std::exp(-y.hi * y.hi) * y.lo;
    }
    return 0.5 * c;
}

/**
 * T(h, a) for h > 0 and 0 < a <= 1, with h = hi + lo:
 * exp(-h^2 / 2) / (2 pi) * integral_0^a exp(-h^2 x^2 / 2) / (1 + x^2) dx. The integrand is
 * positive, so composite 20-point Gauss-Legendre keeps relative accuracy; panels are at most
 * kPanelWidth / h wide and stop at 10/h, beyond which the integrand is below e^-50 of its value at
 * 0.
 */
double owens_t_small_a(DD h, double a) {
    double hh = h.hi;
    double upper = hh > 0.1 ? std::fmin(a, 10.0 / hh) : a;
    double panels = hh > kPanelWidth ? std::ceil(upper * hh / kPanelWidth) : 1.0;
    double width = upper / panels;
    double h2 = hh * hh;
    // The weighted values are summed with their exact product errors, and 1 / (2 pi) is applied
    // in double-double, so that only the roundings of the integrand values remain.
    DDAccumulator sum;
    for (double p = 0; p < panels; ++p) {
        double mid = (p + 0.5) * width;
        double half = 0.5 * width;
        for (std::size_t k = 0; k < kGaussLegendreNodes.size(); ++k) {
            double x = mid + half * kGaussLegendreNodes[k];
            double f = std::exp(-0.5 * h2 * x * x) / (1.0 + x * x);
            sum.add(two_prod(kGaussLegendreWeights[k] * half, f));
        }
    }
    DD exponent = h * h * -0.5;
    return to_double(exp_dd(exponent) * sum.value() * kInvTwoPiDd);
}

} // namespace

double owens_t(double h, double a) {
    if (std::isnan(h) || std::isnan(a)) {
        return kNan;
    }
    double sign = std::signbit(a) ? -1.0 : 1.0;
    h = std::fabs(h);
    a = std::fabs(a);
    if (a == 0 || h == kInf) {
        return sign * 0.0;
    }
    if (a == kInf) {
        return sign * (h == 0 ? 0.25 : 0.5 * normal_q({h, 0.0}));
    }
    if (h == 0) {
        return sign * std::atan(a) * kInvTwoPi;
    }
    if (a <= 1) {
        return sign * owens_t_small_a({h, 0.0}, a);
    }
    // T(h, a) = (Q(h) + Q(a h)) / 2 - Q(h) Q(a h) - T(a h, 1 / a) for a > 1, h >= 0.
    DD ah = two_prod(a, h);
    double qh = normal_q({h, 0.0});
    if (!(ah.hi < 40.0)) {
        // Q(a h) and T(a h, 1 / a) <= Q(a h) are below the smallest subnormal number, and a h
        // may overflow.
        return sign * 0.5 * qh;
    }
    double qah = normal_q(ah);
    return sign * (0.5 * (qh + qah) - qh * qah - owens_t_small_a(ah, 1.0 / a));
}

void owens_t(const double* h, const double* a, double* y, std::int64_t n, DomainCount& count) {
    detail::batch<2>(
        kDomainOwensT, [](double p, double q) { return owens_t(p, q); }, {h, a}, y, n, count);
}

} // namespace pyst::special
