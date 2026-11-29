// SPDX-License-Identifier: MIT
/**
 * @file
 * Exponential, sine, cosine and Fresnel integrals (docs/design/special.md section 8).
 */

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>

#include "special/approx.hpp"
#include "special/batch.hpp"
#include "special/double_double.hpp"
#include "special/kernels.hpp"
#include "special/special.hpp"

namespace pyst::special {

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kEuler = 0x1.2788cfc6fb619p-1;
constexpr double kHalfPi = 0x1.921fb54442d18p0;
constexpr double kPi = 0x1.921fb54442d18p1;
constexpr double kTiny = 1e-300;

/** sum_{n <= 22} n! u^n, or with alternating signs: the asymptotic series of Ei and E1. */
double factorial_series(double u, bool alternating) {
    double v = alternating ? -u : u;
    double r = kFactorials[kFactorials.size() - 1];
    for (std::size_t n = kFactorials.size() - 1; n-- > 0;) {
        r = std::fma(r, v, kFactorials[n]);
    }
    return r;
}

/** E1(x) for x > 0. */
double e1(double x) {
    if (x < 0.5) {
        return -kEuler - std::log(x) + x * detail::piecewise(kE1Small, x);
    }
    if (x < 64.0) {
        return std::exp(-x) / x * detail::piecewise_indexed<kE1Scaled>(x);
    }
    if (x > 746.0) {
        return 0.0;
    }
    // 22 terms of sum (-1)^n n! / x^n reach 2e-19 at x = 64.
    return std::exp(-x) / x * factorial_series(1.0 / x, true);
}

/**
 * E_n(x) for integer n >= 2 by the forward recurrence E_(k+1) = (e^-x - x E_k) / k from E_0 and E_1
 * in float64. A relative error in E_k reaches E_n multiplied by about prod_(k <= j < n) x / j,
 * which is at most 1 for k >= x and below 1 for the whole chain where x^(n-1) / (n-1)! <= 1, so
 * the roundings stay near one ULP each and are damped as k passes x.
 */
double en_recurrence(double n, double x) {
    double ex = std::exp(-x);
    double e = e1(x);
    for (double k = 1; k < n; ++k) {
        e = std::fma(-x, e, ex) / k;
    }
    return e;
}

/**
 * e^x E_n(x) for integer n >= 1 and 1 < x < 700: the continued fraction
 * 1 / (b_0 + a_1 / (b_1 + a_2 / (b_2 + ...))), b_k = x + n + 2k, a_k = -k (n - 1 + k), evaluated
 * backward over a fixed number of terms as the ratio y_1 / y_0 of y_k = b_k y_(k+1) + a_(k+1)
 * y_(k+2) (y_m = 1, y_(m+1) = 0): one fused multiply-add on the dependency chain per term, and
 * within about 1.6 ULP in float64. The number of terms comes from kFractionTerms; powers of two
 * keep y in range.
 */
double en_fraction_scaled(double n, double x) {
    // The most terms any order from 1 to 1000 needs for a truncation error below 5e-18, measured
    // against 40-digit evaluations at the lower end of x in [2^(j/2), 2^((j+1)/2)), plus one; from
    // x = 64 on, 11 terms serve.
    constexpr std::array<int, 13> kFractionTerms{119, 88, 66, 50, 39, 31, 25,
                                                 21,  18, 15, 14, 12, 11};
    auto j = static_cast<std::size_t>(std::fmin(std::floor(2.0 * std::log2(x)), 12.0));
    int m = kFractionTerms[j];
    double y2 = 0.0;
    double y1 = 1.0;
    for (int k = m - 1; k >= 0; --k) {
        double kd = static_cast<double>(k);
        double y = std::fma(x + (n + 2.0 * kd), y1, -((kd + 1.0) * (n + kd)) * y2);
        y2 = y1;
        y1 = y;
        if ((k & 7) == 0) {
            double scale = std::ldexp(1.0, -std::ilogb(y1));
            y1 *= scale;
            y2 *= scale;
        }
    }
    return y2 / y1;
}

/** Whether the forward recurrence serves E_n(x): x <= 1 (x^(n-1)/(n-1)! <= 1 for every n) or
 * n - 1 >= e x, where (e x / (n - 1))^(n - 1) bounds it by 1; orders up to kRecurrenceN. */
constexpr double kRecurrenceN = 64.0;
bool en_recurrence_serves(double n, double x) {
    constexpr double kE = 0x1.5bf0a8b145769p1;
    return n <= kRecurrenceN && (x <= 1.0 || n - 1.0 >= kE * x);
}

/**
 * E_n(x) for integer n > kRecurrenceN and 0 < x <= 1: the power series, in double-double. Its
 * terms reach about e^x while E_n is about e^-x / (x + n), so it cancels by at most
 * e^(2x) (x + n). The factors -x / i do not depend on the terms, so one product and one
 * compensated addition lie on the dependency chain.
 */
double en_series(double n, double x) {
    DD first = DD{1.0, 0.0} / (n - 1.0);
    DDAccumulator sum{first.hi, first.lo};
    DD factor{1.0, 0.0};
    for (double i = 1; i < 1000; ++i) {
        factor = factor * (DD{-x, 0.0} / i);
        DD term{0.0, 0.0};
        if (i != n - 1.0) {
            term = -(factor / (i - n + 1.0));
        } else {
            DD psi = -kEulerDd;
            for (double k = 1; k < n; ++k) {
                psi = psi + DD{1.0, 0.0} / k;
            }
            term = factor * (psi - log_dd(x));
        }
        sum.add(term);
        if (std::fabs(term.hi) <= 1e-20 * std::fabs(sum.hi)) {
            break;
        }
    }
    return to_double(sum.value());
}

/** E_n(x) for integer n >= 1 and x >= 700: the continued fraction (modified Lentz,
 * double-double), with e^-x applied through logarithms below the normal range. */
double en_fraction(double n, double x) {
    DD one{1.0, 0.0};
    DD b = DD{x, 0.0} + n;
    DD c{1.0 / kTiny, 0.0};
    DD d = one / b;
    DD h = d;
    for (double i = 1; i < 100000; ++i) {
        DD a = -((DD{n - 1.0, 0.0} + i) * i);
        b = b + 2.0;
        d = a * d + b;
        d = std::fabs(d.hi) < kTiny ? DD{kTiny, 0.0} : d;
        c = b + a / c;
        c = std::fabs(c.hi) < kTiny ? DD{kTiny, 0.0} : c;
        d = one / d;
        DD delta = c * d;
        h = h * delta;
        if (std::fabs((delta - 1.0).hi) < 1e-20) {
            break;
        }
    }
    // e^-x h with one rounding; near the bottom of the range e^-x alone would be subnormal.
    return x < 700.0 ? to_double(exp_dd(DD{-x, 0.0}) * h) : to_double(exp_dd(log_dd(h) - x));
}

/** The auxiliary functions f, g of Si and Ci for x >= 2. */
void sici_auxiliary(double x, double& f, double& g) {
    if (x < 64.0) {
        f = detail::piecewise_indexed<kSiciF>(x) / x;
        g = detail::piecewise_indexed<kSiciG>(x) / (x * x);
        return;
    }
    // f ~ (1/x) sum (-1)^n (2n)! / x^2n, g ~ (1/x^2) sum (-1)^n (2n + 1)! / x^2n; at x = 64 the
    // 21st terms are below 1e-24.
    double w = -1.0 / (x * x);
    double sf = kEvenFactorials[kEvenFactorials.size() - 1];
    double sg = kOddFactorials[kOddFactorials.size() - 1];
    for (std::size_t n = kEvenFactorials.size() - 1; n-- > 0;) {
        sf = std::fma(sf, w, kEvenFactorials[n]);
        sg = std::fma(sg, w, kOddFactorials[n]);
    }
    f = sf / x;
    g = -sg * w;
}

/** The auxiliary functions f, g of the Fresnel integrals for x >= 2. */
void fresnel_auxiliary(double x, double& f, double& g) {
    if (x < 64.0) {
        f = detail::piecewise_indexed<kFresnelF>(x) / x;
        g = detail::piecewise_indexed<kFresnelG>(x) / (x * x * x);
        return;
    }
    // f ~ 1/(pi x) sum (-1)^n (4n - 1)!! / (pi x^2)^2n, g ~ 1/(pi^2 x^3) sum (-1)^n (4n + 1)!! /
    // (pi x^2)^2n; at x = 64 seven terms reach 1e-38.
    constexpr double kF[] = {1.0, 3.0, 105.0, 10395.0, 2027025.0, 654729075.0, 316234143225.0};
    constexpr double kG[] = {1.0,        15.0,          945.0,          135135.0,
                             34459425.0, 13749310575.0, 7905853580625.0};
    double p = kPi * x * x;
    double w = -1.0 / (p * p);
    double sf = kF[6];
    double sg = kG[6];
    for (int n = 5; n >= 0; --n) {
        sf = std::fma(sf, w, kF[n]);
        sg = std::fma(sg, w, kG[n]);
    }
    f = sf / (kPi * x);
    g = sg / (kPi * p * x);
}

/** Fresnel S and C for x >= 0. */
void fresnel_pair(double x, double& s, double& c) {
    if (x < 2.0) {
        // x^3 and x^4 formed in double-double, so that only the polynomial rounds.
        DD x2 = two_prod(x, x);
        DD x3 = x2 * x;
        double t = to_double(x2 * x2);
        s = to_double(x3 * detail::piecewise_indexed<kFresnelSSmall>(t));
        c = to_double(two_prod(x, detail::piecewise_indexed<kFresnelCSmall>(t)));
        return;
    }
    if (x > 0x1p60) {
        // f and g are below 1e-19: S = C = 1/2 to float64 precision.
        s = 0.5;
        c = 0.5;
        return;
    }
    double f = 0;
    double g = 0;
    fresnel_auxiliary(x, f, g);
    // theta / pi = x^2 / 2, formed exactly.
    DD half_square = two_prod(x, x) * 0.5;
    double sin_theta = sinpi_dd(half_square);
    double cos_theta = cospi_dd(half_square);
    s = 0.5 - f * cos_theta - g * sin_theta;
    c = 0.5 + f * sin_theta - g * cos_theta;
}

} // namespace

double ei(double x) {
    if (std::isnan(x)) {
        return x;
    }
    if (x == 0) {
        return -kInf;
    }
    if (x < 0) {
        return -e1(-x);
    }
    if (x < 0.25) {
        return kEuler + std::log(x) + x * detail::piecewise(kEiSmall, x);
    }
    if (x < 0.5) {
        double d = (x - kEiRoot.hi) - kEiRoot.lo;
        return d * detail::piecewise(kEiNearRoot, x);
    }
    if (x < 64.0) {
        return std::exp(x) / x * detail::piecewise_indexed<kEiScaled>(x);
    }
    if (x > 720.0) {
        return kInf;
    }
    // 22 terms of sum n! / x^n reach 2e-19 at x = 64; e^x / x in double-double avoids the
    // intermediate overflow of e^x beyond 709.
    return to_double(exp_dd(DD{x, 0.0} - log_dd(x)) * factorial_series(1.0 / x, false));
}

double en(double n, double x) {
    if (std::isnan(n) || std::isnan(x) || n < 0 || n != std::floor(n) || x < 0) {
        return kNan;
    }
    if (x == kInf) {
        return 0.0;
    }
    if (n == 0) {
        return x == 0 ? kInf : std::exp(-x) / x;
    }
    if (n == 1) {
        return x == 0 ? kInf : e1(x);
    }
    if (x == 0) {
        return 1.0 / (n - 1.0);
    }
    if (en_recurrence_serves(n, x)) {
        return en_recurrence(n, x);
    }
    if (x > 1.0 && x < 700.0) {
        return std::exp(-x) * en_fraction_scaled(n, x);
    }
    return x <= 1.0 ? en_series(n, x) : en_fraction(n, x);
}

double si(double x) {
    if (std::isnan(x)) {
        return x;
    }
    double a = std::fabs(x);
    if (a == kInf) {
        return std::copysign(kHalfPi, x);
    }
    if (a < 2.0) {
        return x * detail::piecewise(kSiSmall, x * x);
    }
    double f = 0;
    double g = 0;
    sici_auxiliary(a, f, g);
    return std::copysign(kHalfPi - f * std::cos(a) - g * std::sin(a), x);
}

double ci(double x) {
    if (std::isnan(x) || x < 0) {
        return kNan;
    }
    if (x == 0) {
        return -kInf;
    }
    if (x == kInf) {
        return 0.0;
    }
    if (x < 2.0) {
        return kEuler + std::log(x) + x * x * detail::piecewise(kCiSmall, x * x);
    }
    double f = 0;
    double g = 0;
    sici_auxiliary(x, f, g);
    return f * std::sin(x) - g * std::cos(x);
}

void fresnel(double x, double& s, double& c) {
    if (std::isnan(x)) {
        s = x;
        c = x;
        return;
    }
    if (std::isinf(x)) {
        s = std::copysign(0.5, x);
        c = s;
        return;
    }
    fresnel_pair(std::fabs(x), s, c);
    s = std::copysign(s, x);
    c = std::copysign(c, x);
}

double lambert_w(double x, double branch) {
    if (std::isnan(x)) {
        return x;
    }
    // d = x + 1/e in double-double: the distance to the branch point.
    DD d = two_sum(x, kInvE.hi) + kInvE.lo;
    if (d.hi < 0) {
        return kNan;
    }
    bool lower = branch < 0;
    if (lower && x >= 0) {
        return x == 0 ? -kInf : kNan;
    }
    if (d.hi == 0) {
        return -1.0;
    }
    if (!lower && (x == 0 || x == kInf)) {
        return x;
    }
    double q = to_double(d * kEDd); // e x + 1, exact to double-double accuracy
    double p = std::sqrt(2.0 * q);
    if (lower) {
        p = -p;
    }
    if (std::fabs(p) < 0.5) {
        // Near the branch point: W = -1 + v with f(v) = (v - 1) e^v + 1 = e x + 1 = q, solved by
        // Newton's method from the series in p. f is a power series without constant or linear
        // term, so v keeps its relative accuracy where 1 + W is small.
        double v = p * (1.0 + p * (-1.0 / 3.0 + p * (11.0 / 72.0 +
                                                     p * (-43.0 / 540.0 + p * (769.0 / 17280.0)))));
        for (int iteration = 0; iteration < 4; ++iteration) {
            // f(v) = sum_{k >= 2} (k - 1) v^k / k!.
            double term = v * v / 2.0;
            double f = term;
            for (int k = 3; k < 30; ++k) {
                term *= v / k;
                double add = term * (k - 1);
                f += add;
                if (std::fabs(add) <= 1e-18 * std::fabs(f)) {
                    break;
                }
            }
            double step = (f - q) / (v * std::exp(v));
            v -= step;
            if (std::fabs(step) <= 1e-17 * std::fabs(v)) {
                break;
            }
        }
        return -1.0 + v;
    }
    double w = 0;
    if (!lower && std::fabs(x) < 0.25) {
        w = x * (1.0 + x * (-1.0 + x * (1.5 + x * (-8.0 / 3.0 + x * (125.0 / 24.0)))));
        if (std::fabs(x) < 1e-4) {
            // The next term, -54/5 x^6, is below 1e-19 relative.
            return w;
        }
    } else if (!lower && x < 3.0) {
        w = 0.5 * std::log1p(x) + 0.3 * x / (1.0 + x);
    } else {
        double l1 = lower ? std::log(-x) : std::log(x);
        double l2 = std::log(lower ? -l1 : l1);
        w = l1 - l2 + l2 / l1;
    }
    // Fritsch, Shafer and Crowley's iteration: third-order convergence. For subnormal x the
    // quotient x / w would lose its digits, so its logarithm is taken as a difference.
    bool tiny = std::fabs(x) < 0x1p-1000;
    for (int iteration = 0; iteration < 6; ++iteration) {
        double z = (tiny ? std::log(std::fabs(x)) - std::log(std::fabs(w)) : std::log(x / w)) - w;
        double r = 2.0 * (1.0 + w) * (1.0 + w + 2.0 * z / 3.0);
        double e = z / (1.0 + w) * (r - z) / (r - 2.0 * z);
        w += w * e;
        if (std::fabs(e) < 1e-17) {
            break;
        }
    }
    return w;
}

void ei(const double* x, double* y, std::int64_t n, DomainCount& count) {
    detail::batch<1>(kDomainEi, [](double a) { return ei(a); }, {x}, y, n, count);
}

void en(const double* order, const double* x, double* y, std::int64_t n, DomainCount& count) {
    detail::batch<2>(
        kDomainEn, [](double a, double b) { return en(a, b); }, {order, x}, y, n, count);
}

void si(const double* x, double* y, std::int64_t n, DomainCount& count) {
    detail::batch<1>(kDomainSi, [](double a) { return si(a); }, {x}, y, n, count);
}

void ci(const double* x, double* y, std::int64_t n, DomainCount& count) {
    detail::batch<1>(kDomainCi, [](double a) { return ci(a); }, {x}, y, n, count);
}

void fresnel(const double* x, double* s, double* c, std::int64_t n, DomainCount& count) {
    std::int64_t outside = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        double a = x[i];
        double u = 0;
        double v = 0;
        fresnel(a, u, v);
        s[i] = u;
        c[i] = v;
        outside +=
            counts_outside(kDomainFresnelS, {a}, u) || counts_outside(kDomainFresnelC, {a}, v) ? 1
                                                                                               : 0;
    }
    count.outside += outside;
}

void lambert_w(const double* x, double* y, std::int64_t n, int branch, DomainCount& count) {
    if (branch == 0) {
        detail::batch<1>(
            kDomainLambertW, [](double a) { return lambert_w(a, 0.0); }, {x}, y, n, count);
    } else {
        detail::batch<1>(
            kDomainLambertWMinusOne, [](double a) { return lambert_w(a, -1.0); }, {x}, y, n, count);
    }
}

} // namespace pyst::special
