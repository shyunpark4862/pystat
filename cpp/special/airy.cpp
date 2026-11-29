// SPDX-License-Identifier: MIT
/**
 * @file
 * Airy functions Ai and Bi and their derivatives (docs/design/special.md section 13).
 */

#include <cmath>
#include <limits>

#include "special/approx.hpp"
#include "special/batch.hpp"
#include "special/double_double.hpp"
#include "special/kernels.hpp"
#include "special/special.hpp"

namespace pyst::special {

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

/** Ai, Ai', Bi and Bi' at one point. */
struct Airy {
    DD ai;
    DD aip;
    DD bi;
    DD bip;
};

/** Maclaurin series Ai = c1 f - c2 g, Bi = sqrt 3 (c1 f + c2 g), summed in double-double. */
Airy airy_series(double x) {
    DD x3 = two_prod(x, x) * x;
    // f = sum x^3k / ((2 3)(5 6) ... ((3k-1) 3k)), g = sum x^(3k+1) / ((3 4)(6 7) ... (3k (3k+1))),
    // and their derivatives term by term.
    DD f{1.0, 0.0};
    DD g{x, 0.0};
    DD fp = two_prod(x, x) * 0.5;
    DD gp{1.0, 0.0};
    DD tf{1.0, 0.0};
    DD tg{x, 0.0};
    DD tfp = fp;
    DD tgp{1.0, 0.0};
    for (double k = 1; k < 200; ++k) {
        tf = tf * x3 / ((3 * k - 1) * (3 * k));
        tg = tg * x3 / ((3 * k) * (3 * k + 1));
        tgp = tgp * x3 / ((3 * k) * (3 * k - 2));
        f = f + tf;
        g = g + tg;
        gp = gp + tgp;
        if (k > 1) {
            tfp = tfp * x3 / ((3 * k - 3) * (3 * k - 1));
            fp = fp + tfp;
        }
        if (std::fabs(tf.hi) + std::fabs(tg.hi) + std::fabs(tgp.hi) + std::fabs(tfp.hi) < 1e-36) {
            break;
        }
    }
    DD cf = kAiryAi0 * f;
    DD cg = kAiryAi0Slope * g;
    DD cfp = kAiryAi0 * fp;
    DD cgp = kAiryAi0Slope * gp;
    return {cf - cg, cfp - cgp, kSqrt3 * (cf + cg), kSqrt3 * (cfp + cgp)};
}

/** zeta = (2/3) t^(3/2) in double-double. */
DD airy_zeta(double t) {
    return sqrt_dd(DD{t, 0.0}) * t * 2.0 / 3.0;
}

/** One of Ai, Ai', Bi, Bi' for x > 2 from the modified Bessel functions of orders 1/3 and 2/3:
 * Ai = (1/pi) sqrt(x/3) K_1/3, Ai' = -(x / (pi sqrt 3)) K_2/3,
 * Bi = sqrt(x/3) (2 I_1/3 + (sqrt 3 / pi) K_1/3), Bi' = (x / sqrt 3) (2 I_2/3 + (sqrt 3 / pi)
 * K_2/3), all at zeta, with the exponential factors of the scaled functions applied in
 * double-double. */
double airy_positive(double x, bool second, bool derivative) {
    DD zeta = airy_zeta(x);
    double nu = derivative ? 2.0 / 3.0 : 1.0 / 3.0;
    // sqrt(x/3) for the values, x / sqrt 3 for the derivatives.
    DD pre = derivative ? DD{x, 0.0} / kSqrt3 : sqrt_dd(DD{x, 0.0} / 3.0);
    double ks = bessel_k(nu, zeta.hi, true, false);
    int e = 0;
    if (!second) {
        DD m = detail::exp_split(-zeta, e);
        DD v = pre * kInvPiDd * ks * m;
        return detail::scaled_to_double(derivative ? -v : v, e);
    }
    double is = bessel_i(nu, zeta.hi, true, false);
    DD m = detail::exp_split(zeta, e);
    DD inner = DD{is, 0.0} * 2.0 + kSqrt3 * kInvPiDd * ks * exp_dd(zeta * -2.0);
    return detail::scaled_to_double(pre * inner * m, e);
}

/**
 * zeta from which the double-double zeta of airy_zeta, with a relative error of about 2^-104,
 * leaves the phase of Ai(-t) and Bi(-t) uncertain by more than about 2^-54 (t near 1.4e10; the
 * error measured against Arb stays within 3 ULP of the envelope below it and reaches 20 ULP a
 * decade above): no accurate reduction is possible beyond it, and the result is nan.
 */
constexpr double kAiryPhaseLimit = 0x1p50;

/** Ai, Ai', Bi, Bi' at -t for t > 2 from J and Y of orders 1/3 and 2/3 at zeta:
 * Ai(-t) = (sqrt t / 2)(J_1/3 - Y_1/3 / sqrt 3), Bi(-t) = -(sqrt t / 2)(J_1/3 / sqrt 3 + Y_1/3),
 * Ai'(-t) = (t/2)(J_2/3 + Y_2/3 / sqrt 3), Bi'(-t) = (t/2)(J_2/3 / sqrt 3 - Y_2/3). */
Airy airy_negative(double t) {
    DD zeta = airy_zeta(t);
    if (!(zeta.hi < kAiryPhaseLimit)) {
        return {{kNan, 0.0}, {kNan, 0.0}, {kNan, 0.0}, {kNan, 0.0}};
    }
    double j1 = 0;
    double y1 = 0;
    double j2 = 0;
    double y2 = 0;
    bessel_jy(1.0 / 3.0, zeta.hi, j1, y1);
    bessel_jy(2.0 / 3.0, zeta.hi, j2, y2);
    // The Bessel functions were evaluated at zeta.hi, not at zeta = zeta.hi + zeta.lo. Once zeta.lo
    // is too large for a first-order correction, they are rotated instead: J + iY = M e^(i theta)
    // with theta' = 1 + O(zeta^-2) and M' / M = O(1 / zeta), so shifting the argument by zeta.lo
    // multiplies J + iY by e^(i zeta.lo) up to a relative zeta.lo / zeta, below 2^-53.
    double delta = zeta.lo;
    bool rotate = std::fabs(delta) > 0x1p-30;
    if (rotate) {
        double s = std::sin(delta);
        double c = std::cos(delta);
        auto turn = [&](double& j, double& y) {
            double jr = std::fma(j, c, -y * s);
            y = std::fma(y, c, j * s);
            j = jr;
        };
        turn(j1, y1);
        turn(j2, y2);
    }
    DD half_root = sqrt_dd(DD{t, 0.0}) * 0.5;
    DD half_t{0.5 * t, 0.0};
    DD inv3 = DD{1.0, 0.0} / kSqrt3;
    Airy v{half_root * (DD{j1, 0.0} - inv3 * y1), half_t * (DD{j2, 0.0} + inv3 * y2),
           -(half_root * (inv3 * j1 + y1)), half_t * (inv3 * j2 - y2)};
    if (rotate) {
        return v;
    }
    // First-order correction in t' = t - dt with dt = zeta.lo / sqrt t, using
    // d/dt Ai(-t) = -Ai'(-t) and d/dt Ai'(-t) = t Ai(-t), the same for Bi.
    double dt = delta / std::sqrt(t);
    return {v.ai - v.aip * dt, v.aip + v.ai * (dt * t), v.bi - v.bip * dt, v.bip + v.bi * (dt * t)};
}

} // namespace

double airy(double x, bool second, bool derivative) {
    if (std::isnan(x)) {
        return x;
    }
    if (std::isinf(x)) {
        if (x > 0) {
            return second ? kInf : (derivative ? -0.0 : 0.0);
        }
        // Ai and Bi decay like |x|^(-1/4) while they oscillate; their derivatives grow.
        return derivative ? kNan : 0.0;
    }
    if (std::fabs(x) <= 2.0) {
        Airy v = airy_series(x);
        return to_double(second ? (derivative ? v.bip : v.bi) : (derivative ? v.aip : v.ai));
    }
    if (x > 0) {
        return airy_positive(x, second, derivative);
    }
    Airy v = airy_negative(-x);
    return to_double(second ? (derivative ? v.bip : v.bi) : (derivative ? v.aip : v.ai));
}

void airy_ai(const double* x, double* y, std::int64_t n, bool derivative, DomainCount& count) {
    if (derivative) {
        detail::batch<1>(
            kDomainAiryAiDerivative, [](double a) { return airy(a, false, true); }, {x}, y, n,
            count);
    } else {
        detail::batch<1>(
            kDomainAiryAi, [](double a) { return airy(a, false, false); }, {x}, y, n, count);
    }
}

void airy_bi(const double* x, double* y, std::int64_t n, bool derivative, DomainCount& count) {
    if (derivative) {
        detail::batch<1>(
            kDomainAiryBiDerivative, [](double a) { return airy(a, true, true); }, {x}, y, n,
            count);
    } else {
        detail::batch<1>(
            kDomainAiryBi, [](double a) { return airy(a, true, false); }, {x}, y, n, count);
    }
}

} // namespace pyst::special
