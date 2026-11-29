// SPDX-License-Identifier: MIT
/**
 * @file
 * Bessel functions J and Y of real order (docs/design/special.md section 12).
 */

#include <array>
#include <cmath>
#include <complex>
#include <limits>

#include "special/approx.hpp"
#include "special/batch.hpp"
#include "special/complex_dd.hpp"
#include "special/double_double.hpp"
#include "special/kernels.hpp"
#include "special/special.hpp"

namespace pyst::special {

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kTiny = 1e-300;

/**
 * Y_mu and Y_(mu+1) for |mu| <= 1/2 and 0 < x < 2 by Temme's series, in double-double:
 * Y_mu = -sum c_k g_k, Y_(mu+1) = -(2/x) sum c_k h_k with c_k = (-x^2/4)^k / k!,
 * g_k = f_k + (2/mu) sin^2(mu pi / 2) q_k, h_k = -k g_k + p_k.
 */
void temme_y(double mu, double x, double& y0, double& y1) {
    double half = 0.5 * x;
    double pimu = kPiDd.hi * mu;
    double fact = std::fabs(pimu) < 1e-15 ? 1.0 : pimu / sinpi(mu);
    double d = -std::log(half);
    double e = mu * d;
    double fact2 = std::fabs(e) < 1e-8 ? 1.0 + e * e / 6.0 : std::sinh(e) / e;
    // (2/mu) sin^2(mu pi / 2) = (pi^2 mu / 2) (sin(mu pi/2) / (mu pi/2))^2.
    double sinc = std::fabs(mu) < 1e-15 ? 1.0 : sinpi(0.5 * mu) / (0.5 * pimu);
    double fact3 = 0.5 * kPiDd.hi * kPiDd.hi * mu * sinc * sinc;
    double ee = std::exp(e);
    DD ff{2.0 / kPiDd.hi * fact *
              (detail::piecewise(kTemmeGamma1, mu) * std::cosh(e) +
               detail::piecewise(kTemmeGamma2, mu) * fact2 * d),
          0.0};
    DD p{ee / (kPiDd.hi * reciprocal_gamma(1.0 + mu)), 0.0};
    DD q{1.0 / (ee * kPiDd.hi * reciprocal_gamma(1.0 - mu)), 0.0};
    DD g = ff + q * fact3;
    DD sum = g;
    DD sum1 = p;
    DD c{1.0, 0.0};
    DD d2 = -two_prod(half, half);
    for (double i = 1; i < 500; ++i) {
        ff = (ff * i + p + q) / to_double(two_prod(i, i) - mu * mu);
        c = c * d2 / i;
        p = p / (i - mu);
        q = q / (i + mu);
        g = ff + q * fact3;
        DD del = c * g;
        sum = sum + del;
        sum1 = sum1 + c * (p - g * i);
        if (std::fabs(del.hi) < 1e-20 * (1.0 + std::fabs(sum.hi))) {
            break;
        }
    }
    y0 = -to_double(sum);
    y1 = -to_double(sum1 * 2.0 / x);
}

/** Hankel's asymptotic expansion of J_nu and Y_nu for large x. */
void hankel_jy(double nu, double x, double& j, double& y) {
    // P ~ sum (-1)^k a_2k / x^2k, Q ~ sum (-1)^k a_(2k+1) / x^(2k+1),
    // a_k = prod (4 nu^2 - (2i - 1)^2) / (k! 8^k).
    double mu4 = 4.0 * nu * nu;
    double term = 1.0;
    double p = 1.0;
    double q = 0;
    for (double k = 1; k < 400; ++k) {
        term *= (mu4 - (2.0 * k - 1.0) * (2.0 * k - 1.0)) / (8.0 * k * x);
        double r = std::fmod(k, 4.0);
        // Signs: a_1 +, a_2 -, a_3 -, a_4 +, ...
        double signed_term = (r == 1.0 || r == 0.0) ? term : -term;
        if (std::fmod(k, 2.0) == 1.0) {
            q += signed_term;
        } else {
            p += signed_term;
        }
        if (std::fabs(term) < 1e-18) {
            break;
        }
    }
    // chi = x - nu pi / 2 - pi / 4. The angle nu / 2 is exact, while nu / 2 + 1 / 4 would round,
    // so the quarter turn is applied separately:
    // cos chi = (cos t + sin t) / sqrt 2 with t = x - nu pi / 2.
    double cp = cospi(0.5 * nu);
    double sp = sinpi(0.5 * nu);
    double cx = std::cos(x);
    double sx = std::sin(x);
    double cos_t = cx * cp + sx * sp;
    double sin_t = sx * cp - cx * sp;
    // The factor 1 / sqrt 2 is folded into the amplitude sqrt(2 / (pi x)).
    double cos_chi = cos_t + sin_t;
    double sin_chi = sin_t - cos_t;
    double scale = std::sqrt(1.0 / (kPiDd.hi * x));
    j = scale * (p * cos_chi - q * sin_chi);
    y = scale * (p * sin_chi + q * cos_chi);
}

/**
 * J_nu(x) for nu >= 0 and x < 1/100 by its power series
 * (x/2)^nu / Gamma(nu + 1) sum_k (-x^2/4)^k / (k! (nu + 1)_k) in double-double: the terms fall by
 * x^2 / (4 k (nu + k)) < 3e-5 and alternate without cancellation, and the leading factor carries
 * values far below the range where Y, and with it the Wronskian, overflows.
 */
double j_small(double nu, double x) {
    DD q = two_prod(x, x) * -0.25;
    DD term{1.0, 0.0};
    DD sum{1.0, 0.0};
    for (double k = 1; k < 40; ++k) {
        term = term * q / (two_sum(nu, k) * k);
        sum = sum + term;
        if (std::fabs(term.hi) <= 1e-20 * std::fabs(sum.hi)) {
            break;
        }
    }
    if (nu == 0) {
        return to_double(sum);
    }
    return to_double(exp_dd(log_dd(0.5 * x) * nu - lgamma_dd(two_sum(nu, 1.0))) * sum);
}

/** Arguments and orders for which J alone comes from j_series. */
constexpr double kJSeriesArgument = 25.0;
constexpr double kJSeriesOrder = 64.0;

/**
 * J_nu(x) for 0 <= nu < kJSeriesOrder and 1/100 <= x < kJSeriesArgument by its power series in
 * double-double (ratios -x^2 / (4 k (nu + k)) formed apart from the terms, a compensated sum).
 * The terms rise to about Gamma(nu + 1) (2/x)^nu I_nu(x) and cancel, but J is measured against the
 * modulus sqrt(J^2 + Y^2), and I_nu(x) / modulus stays below 2^36 here, so the error is below
 * 2^-68 of the modulus. The series stops once a term, falling factorially, is below 1e-24 of the
 * sum or below 2^-110 of the largest term (near a zero of J the sum itself is small). The prefix
 * (x/2)^nu / Gamma(nu + 1) comes from the 70-bit kernels.
 */
double j_series(double nu, double x) {
    DD q = two_prod(x, x) * -0.25;
    DD term{1.0, 0.0};
    DDAccumulator sum{1.0, 0.0};
    double largest = 1.0;
    for (double k = 1; k < 200; ++k) {
        DD nk = two_sum(nu, k);
        term = term * (q / (nk * k));
        sum.add(term);
        double size = std::fabs(term.hi);
        largest = std::fmax(largest, size);
        bool falling = -q.hi < k * nk.hi;
        if (falling && (size <= 1e-24 * std::fabs(sum.hi) || size <= 0x1p-110 * largest)) {
            break;
        }
    }
    if (nu == 0) {
        return to_double(sum.value());
    }
    DD l = detail::log_ext(0.5 * x) * nu - lgamma_ext(two_sum(nu, 1.0));
    return to_double(detail::exp_ext_dd(l) * sum.value());
}

/** Y_nu from Y_mu and Y_(mu+1), nu = n + mu, by the upward recurrence in double-double. */
double y_upward(double mu, double n, double x, DD ym, DD yp) {
    if (n == 0) {
        return to_double(ym);
    }
    // Y_(k+1) = (2k / x) Y_k - Y_(k-1).
    for (double k = 1; k < n; ++k) {
        DD next = two_sum(mu, k) * 2.0 / x * yp - ym;
        ym = yp;
        yp = next;
        if (std::isinf(yp.hi)) {
            break;
        }
    }
    return to_double(yp);
}

/** J_nu and Y_nu for nu >= 0 and x > 0. */
void bessel_jy_positive(double nu, double x, double& j, double& y) {
    if (x >= std::fmax(25.0, nu * nu)) {
        hankel_jy(nu, x, j, y);
        return;
    }
    double n = std::nearbyint(nu);
    double mu = nu - n;
    if (x < 0.01) {
        j = j_small(nu, x);
        double t0 = 0;
        double t1 = 0;
        temme_y(mu, x, t0, t1);
        y = y_upward(mu, n, x, {t0, 0.0}, {t1, 0.0});
        return;
    }
    if (x >= 25.0 && nu <= x) {
        // In the oscillatory region the upward recurrence is stable for both J and Y: start from
        // Hankel's expansion at the small orders mu and mu + 1 (accurate for x >= 25).
        double j0 = 0;
        double y0 = 0;
        double j1 = 0;
        double y1 = 0;
        hankel_jy(mu, x, j0, y0);
        hankel_jy(mu + 1.0, x, j1, y1);
        if (n == 0) {
            j = j0;
            y = y0;
            return;
        }
        DD jm{j0, 0.0};
        DD jp{j1, 0.0};
        DD ym{y0, 0.0};
        DD yp{y1, 0.0};
        for (double k = 1; k < n; ++k) {
            DD factor = two_sum(mu, k) * 2.0 / x;
            DD jn = factor * jp - jm;
            DD yn = factor * yp - ym;
            jm = jp;
            jp = jn;
            ym = yp;
            yp = yn;
        }
        j = to_double(jp);
        y = to_double(yp);
        return;
    }
    // J_(nu+1) / J_nu = 1 / (2(nu+1)/x - 1 / (2(nu+2)/x - ...)) (modified Lentz, double-double).
    DD h{kTiny, 0.0};
    DD c = h;
    DD d{0.0, 0.0};
    double sign_nu = 1.0;
    for (double k = 1; k < 1e7; ++k) {
        DD b = two_sum(nu, k) * 2.0 / x;
        d = b - d;
        if (std::fabs(d.hi) < kTiny) {
            d = {kTiny, 0.0};
        }
        c = b - DD{1.0, 0.0} / c;
        if (std::fabs(c.hi) < kTiny) {
            c = {kTiny, 0.0};
        }
        d = DD{1.0, 0.0} / d;
        // d approximates J_(nu+k) / J_(nu+k-1); J_(nu+k) > 0 for large k, so the product of the
        // signs of d is the sign of J_nu (Barnett).
        if (d.hi < 0) {
            sign_nu = -sign_nu;
        }
        DD delta = c * d;
        h = h * delta;
        if (std::fabs((delta - 1.0).hi) < 1e-20) {
            break;
        }
    }
    // Every step used the numerator -1, the first one too, whose numerator is +1: the result is
    // the negated fraction.
    DD ratio = -h; // J_(nu+1) / J_nu
    // Downward recurrence J_(k-1) = (2k/x) J_k - J_(k+1) from nu to mu, starting with J_nu equal
    // to its sign.
    DD jv{sign_nu, 0.0};
    DD jp = ratio * sign_nu;
    double rescale = 0;
    for (double k = n; k >= 1; --k) {
        DD next = two_sum(mu, k) * 2.0 / x * jv - jp;
        jp = jv;
        jv = next;
        if (std::fabs(jv.hi) > 1e250) {
            jv = jv * 0x1p-830;
            jp = jp * 0x1p-830;
            rescale += 830;
        }
    }
    // f = J'_mu / J_mu = mu / x - J_(mu+1) / J_mu.
    DD f = DD{mu, 0.0} / x - jp / jv;
    DD w = DD{2.0, 0.0} / (kPiDd * x);
    DD j_mu{0.0, 0.0};
    DD y_mu{0.0, 0.0};
    DD y_mu1{0.0, 0.0};
    if (x < 2.0) {
        double t0 = 0;
        double t1 = 0;
        temme_y(mu, x, t0, t1);
        y_mu = {t0, 0.0};
        y_mu1 = {t1, 0.0};
        // Wronskian J Y' - J' Y = 2 / (pi x) with Y' = mu Y / x - Y_(mu+1).
        DD yd = y_mu * mu / x - y_mu1;
        j_mu = w / (yd - f * y_mu);
    } else {
        // Steed's complex continued fraction: p + i q = (J' + i Y') / (J + i Y)
        // = -1/(2x) + i + (i/x) a_1 / (b_1 + a_2 / (b_2 + ...)), a_k = (k - 1/2)^2 - mu^2,
        // b_k = 2 (x + i k), evaluated by the modified Lentz method in double-double.
        ComplexDd tail{{kTiny, 0.0}, {0.0, 0.0}};
        ComplexDd cl = tail;
        ComplexDd dl{{0.0, 0.0}, {0.0, 0.0}};
        for (double k = 1; k < 1e6; ++k) {
            DD ak = DD{k - 0.5, 0.0} * (k - 0.5) - two_prod(mu, mu);
            ComplexDd bk{{2.0 * x, 0.0}, {2.0 * k, 0.0}};
            dl = bk + dl * ak;
            if (magnitude(dl) < kTiny) {
                dl = {{kTiny, 0.0}, {0.0, 0.0}};
            }
            cl = bk + reciprocal(cl) * ak;
            if (magnitude(cl) < kTiny) {
                cl = {{kTiny, 0.0}, {0.0, 0.0}};
            }
            dl = reciprocal(dl);
            ComplexDd delta = cl * dl;
            tail = tail * delta;
            if (std::fabs((delta.re - 1.0).hi) + std::fabs(delta.im.hi) < 1e-20) {
                break;
            }
        }
        // p + i q = -1/(2x) + i + (i / x) tail.
        DD p = DD{-0.5, 0.0} / x - tail.im / x;
        DD q = DD{1.0, 0.0} + tail.re / x;
        DD pf = p - f;
        DD gamma = pf / q;
        double sign = jv.hi < 0 ? -1.0 : 1.0;
        j_mu = sqrt_dd(w / (q + gamma * pf)) * sign;
        y_mu = gamma * j_mu;
        // Y'_mu = Y_mu (p + q / gamma), and Y_(mu+1) = mu Y_mu / x - Y'_mu.
        DD yd = y_mu * (p + q / gamma);
        y_mu1 = y_mu * mu / x - yd;
    }
    // J_nu = J_mu (J_nu / J_mu) with J_nu / J_mu = sign_nu / (jv 2^rescale).
    j = std::ldexp(to_double(j_mu * sign_nu / jv), static_cast<int>(-rescale));
    y = y_upward(mu, n, x, y_mu, y_mu1);
}

/**
 * sin(x - m pi/4) and cos(x - m pi/4) for 5 <= x < 2^18 pi with an absolute error of about one
 * ulp of 1, enough where the result is measured against the modulus: Cody and Waite's reduction
 * to h = x - (2k + m) pi/4 with pi/4 in the three parts of sincos_shifted (the first short enough
 * that 2k + m times it is exact, so x minus that product is exact too), the later parts applied by
 * one fused multiply-add each, and its polynomials; the quadrant of k. Larger x take
 * sincos_shifted.
 */
inline void sincos_modulus(double x, int m, double& s, double& c) {
    constexpr double kFourOverPi = 0x1.45f306dc9c883p0;
    constexpr double kPio4a = 0x1.921fb544p-1;
    constexpr double kPio4b = kPiDd.hi * 0.25 - kPio4a;
    constexpr double kPio4c = kPiDd.lo * 0.25;
    if (!(x < 0x1.921fb54442d18p19)) {
        detail::sincos_shifted(x, m, s, c);
        return;
    }
    auto shift = static_cast<double>(m);
    double k = std::nearbyint((x * kFourOverPi - shift) * 0.5);
    double j = 2.0 * k + shift;
    double h = std::fma(-j, kPio4c, std::fma(-j, kPio4b, x - j * kPio4a));
    double h2 = h * h;
    double sr = std::fma(h * h2, kSinTail.pieces[0].estrin(h2), h);
    double cr = std::fma(h2, kCosTail.pieces[0].estrin(h2), 1.0);
    auto q = static_cast<std::int64_t>(k) & 3;
    double s0 = (q & 1) != 0 ? cr : sr;
    double c0 = (q & 1) != 0 ? sr : cr;
    s = (q & 2) != 0 ? -s0 : s0;
    c = ((q + 1) & 2) != 0 ? -c0 : c0;
}

// The modulus and phase fits share five pieces of width 1/25 on [0, 1/5].
static_assert(kBesselJ0P.breaks == kBesselJ0Q.breaks && kBesselJ0P.breaks == kBesselJ1P.breaks &&
              kBesselJ0P.breaks == kBesselJ1Q.breaks);
static_assert(kBesselJ0P.breaks.size() == 6 && kBesselJ0P.breaks[0] == 0.0 &&
              kBesselJ0P.breaks[5] == 0.2);

/**
 * J_0(x) (N = 0) or J_1(x) (N = 1) for x > 0 in float64, measured against the modulus
 * sqrt(J^2 + Y^2) like every order: the Maclaurin series below 1/8 (relative, within half an ULP
 * plus the rounding of its small part); x^N (x - j) P(x) up to 5, with the first zero j and the
 * factor in double-double so that it keeps its relative accuracy next to the zero; beyond, the
 * modulus and phase parts P and Q of J = sqrt(2 / (pi x)) (P cos chi - Q sin chi),
 * chi = x - (2N + 1) pi / 4, fitted in t = 1 / x on five pieces of width 1/25 that share the
 * piece of t, without a branch on x. The shift of chi is part of the argument reduction
 * (sincos_modulus), so it never rounds.
 */
template <int N>
double bessel_j01(double x) {
    if (x < 0.125) {
        double q = x * x;
        if (N == 0) {
            double p = std::fma(
                q,
                std::fma(q,
                         std::fma(q, std::fma(q, -1.0 / 14745600.0, 1.0 / 147456.0), -1.0 / 2304.0),
                         1.0 / 64.0),
                -0.25);
            return std::fma(q, p, 1.0);
        }
        double h = 0.5 * x;
        double p = q * std::fma(q,
                                std::fma(q,
                                         std::fma(q, std::fma(q, -1.0 / 88473600.0, 1.0 / 737280.0),
                                                  -1.0 / 9216.0),
                                         1.0 / 192.0),
                                -0.125);
        return std::fma(h, p, h);
    }
    if (x < 5.0) {
        DD z = N == 0 ? kBesselJ0Root : kBesselJ1Root;
        // x^N (x - j) in double-double, so that only P and the last product round.
        DD factor = two_sum(x, -z.hi) - z.lo;
        factor = N == 0 ? factor : factor * x;
        double f = N == 0 ? detail::piecewise_indexed<kBesselJ0Mid>(x)
                          : detail::piecewise_indexed<kBesselJ1Mid>(x);
        return to_double(factor * f);
    }
    double t = 1.0 / x;
    // The piece of t in (0, 1/5]: a neighbour where t * 25 rounds across a break, whose
    // polynomial holds there as well.
    auto k = static_cast<std::size_t>(std::fmin(t * 25.0, 4.0));
    double p = N == 0 ? kBesselJ0P.pieces[k](t) : kBesselJ1P.pieces[k](t);
    double q = t * (N == 0 ? kBesselJ0Q.pieces[k](t) : kBesselJ1Q.pieces[k](t));
    // chi = x - (2N + 1) pi / 4, reduced together with x.
    double sin_chi = 0;
    double cos_chi = 0;
    sincos_modulus(x, 2 * N + 1, sin_chi, cos_chi);
    return std::sqrt(2.0 * kInvPiDd.hi * t) * std::fma(p, cos_chi, -q * sin_chi);
}

/** J_nu(x) for nu = 0, 1 or -1 and x not nan, with the signs and zeros of the general path. */
double bessel_j_integer(double nu, double x) {
    if (x == 0) {
        return nu == 0 ? 1.0 : 0.0;
    }
    double ax = std::fabs(x);
    double j = ax == kInf ? 0.0 : (nu == 0 ? bessel_j01<0>(ax) : bessel_j01<1>(ax));
    if (nu != 0) {
        // J_1(-x) = -J_1(x) and J_(-1) = -J_1.
        j = x < 0 ? -j : j;
        j = nu < 0 ? -j : j;
    }
    return j;
}

} // namespace

void bessel_jy(double nu, double x, double& j, double& y) {
    if (std::isnan(nu) || std::isnan(x) || std::isinf(nu)) {
        j = y = kNan;
        return;
    }
    bool integer = nu == std::floor(nu);
    if (x < 0) {
        y = kNan;
        if (!integer) {
            j = kNan;
            return;
        }
        double yy = 0;
        bessel_jy(nu, -x, j, yy);
        if (std::fmod(std::fabs(nu), 2.0) == 1.0) {
            j = -j;
        }
        return;
    }
    if (x == 0) {
        j = nu == 0 ? 1.0
                    : (nu > 0 || integer ? 0.0 : std::copysign(kInf, reciprocal_gamma(1.0 + nu)));
        y = -kInf;
        return;
    }
    if (x == kInf) {
        j = y = 0.0;
        return;
    }
    double a = std::fabs(nu);
    double ja = 0;
    double ya = 0;
    bessel_jy_positive(a, x, ja, ya);
    if (nu >= 0) {
        j = ja;
        y = ya;
        return;
    }
    // J_(-a) = cos(a pi) J_a - sin(a pi) Y_a, Y_(-a) = sin(a pi) J_a + cos(a pi) Y_a.
    double c = cospi(a);
    double s = sinpi(a);
    j = integer ? c * ja : to_double(two_prod(c, ja) - two_prod(s, ya));
    y = integer ? c * ya : to_double(two_prod(s, ja) + two_prod(c, ya));
}

void bessel_j(const double* nu, const double* x, double* y, std::int64_t n, DomainCount& count) {
    detail::batch<2>(
        kDomainBesselJ,
        [](double a, double b) {
            if ((a == 0 || std::fabs(a) == 1.0) && !std::isnan(b)) {
                return bessel_j_integer(a, b);
            }
            if (a >= 0 && a < kJSeriesOrder && b >= 0.01 && b < kJSeriesArgument) {
                return j_series(a, b);
            }
            double j = 0;
            double v = 0;
            bessel_jy(a, b, j, v);
            return j;
        },
        {nu, x}, y, n, count);
}

void bessel_y(const double* nu, const double* x, double* y, std::int64_t n, DomainCount& count) {
    detail::batch<2>(
        kDomainBesselY,
        [](double a, double b) {
            double j = 0;
            double v = 0;
            bessel_jy(a, b, j, v);
            return v;
        },
        {nu, x}, y, n, count);
}

} // namespace pyst::special
