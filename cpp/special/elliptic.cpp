// SPDX-License-Identifier: MIT
/**
 * @file
 * Carlson's symmetric integrals, Legendre's elliptic integrals and Jacobi's elliptic functions
 * (docs/design/special.md section 9).
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "special/approx.hpp"
#include "special/batch.hpp"
#include "special/double_double.hpp"
#include "special/kernels.hpp"
#include "special/special.hpp"

namespace pyst::special {

namespace {

/** Duplication stops when the relative deviations are below this; the neglected series terms
 * are of sixth order, about 1e-19. */
constexpr double kDeviation = 8e-4;

/** The elementary symmetric functions E2 .. E5 of five values with zero sum. */
std::array<double, 6> symmetric(const std::array<double, 5>& v) {
    std::array<double, 6> e{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (double x : v) {
        for (std::size_t k = 5; k >= 1; --k) {
            e[k] += e[k - 1] * x;
        }
    }
    return e;
}

/** The series of R_D and R_J after duplication (DLMF 19.36.2). */
double series_rdj(const std::array<double, 5>& v) {
    std::array<double, 6> e = symmetric(v);
    double e2 = e[2];
    double e3 = e[3];
    double e4 = e[4];
    double e5 = e[5];
    return 1.0 - 3.0 * e2 / 14.0 + e3 / 6.0 + 9.0 * e2 * e2 / 88.0 - 3.0 * e4 / 22.0 -
           9.0 * e2 * e3 / 52.0 + 3.0 * e5 / 26.0;
}

/** R_C(x, y) = R_F(x, y, y), with the Cauchy principal value for y < 0. */
double rc(double x, double y) {
    if (std::isnan(x) || std::isnan(y) || x < 0 || y == 0) {
        return kNan;
    }
    if (y < 0) {
        // Principal value: sqrt(x / (x - y)) R_C(x - y, -y).
        return std::sqrt(x / (x - y)) * rc(x - y, -y);
    }
    if (x == y) {
        return 1.0 / std::sqrt(x);
    }
    // atan and atanh forms: acos(sqrt(x / y)) would lose its accuracy as x approaches y, which
    // is where R_J calls R_C(1, 1 + e) with e small.
    if (x < y) {
        return x == 0 ? 0.5 * kPiDd.hi / std::sqrt(y)
                      : std::atan(std::sqrt((y - x) / x)) / std::sqrt(y - x);
    }
    // acosh suits x much larger than y, atanh x close to y.
    if (x > 2.0 * y) {
        return std::acosh(std::sqrt(x / y)) / std::sqrt(x - y);
    }
    return std::atanh(std::sqrt((x - y) / x)) / std::sqrt(x - y);
}

/** R_F by duplication in double-double, for the principal value of R_J where terms cancel. */
DD rf_dd(double x0, double y0, double z0) {
    DD x{x0, 0.0};
    DD y{y0, 0.0};
    DD z{z0, 0.0};
    DD a = (x + y + z) / 3.0;
    const double a0 = a.hi;
    double q = std::max({std::fabs(a0 - x0), std::fabs(a0 - y0), std::fabs(a0 - z0)}) / kDeviation;
    double power = 1.0;
    for (int m = 0; m < 300 && power * q >= std::fabs(a.hi); ++m) {
        DD sx = sqrt_dd(x);
        DD sy = sqrt_dd(y);
        DD sz = sqrt_dd(z);
        DD lambda = sx * sy + sx * sz + sy * sz;
        x = (x + lambda) * 0.25;
        y = (y + lambda) * 0.25;
        z = (z + lambda) * 0.25;
        a = (a + lambda) * 0.25;
        power *= 0.25;
    }
    DD a0_dd = (DD{x0, 0.0} + y0 + z0) / 3.0;
    double vx = to_double((a0_dd - x0) * power / a);
    double vy = to_double((a0_dd - y0) * power / a);
    double vz = -(vx + vy);
    double e2 = vx * vy - vz * vz;
    double e3 = vx * vy * vz;
    double series = 1.0 - e2 / 10.0 + e3 / 14.0 + e2 * e2 / 24.0 - 3.0 * e2 * e3 / 44.0;
    return DD{series, 0.0} / sqrt_dd(a);
}

/** F(t) = sum t^k / (2k + 1) for |t| <= 1/16 (14 terms, the first neglected below 1e-17), so that
 * R_C(x, y) = F(1 - y/x) / sqrt(x): atanh(sqrt t) / sqrt t for t > 0, atan(sqrt -t) / sqrt -t for
 * t < 0. */
double rc_series(double t) {
    static constexpr std::array<double, 14> kC = [] {
        std::array<double, 14> c{};
        for (std::size_t k = 0; k < c.size(); ++k) {
            c[k] = 1.0 / static_cast<double>(2 * k + 1);
        }
        return c;
    }();
    return estrin(kC, t);
}

double rj_wide(double x0, double y0, double z0, double p0);

/** Above this ratio of the largest to the smallest nonzero argument, the many duplication steps
 * of R_J would accumulate more than 8 ULP in float64. */
constexpr double kFloat64Spread = 0x1p24;

/**
 * R_J for p > 0 by duplication in double-double, with the terms R_C(alpha_m, beta_m),
 * alpha = (p (sqrt x + sqrt y + sqrt z) + sqrt(x y z))^2 and beta = p (p + lambda)^2: two
 * positive arguments, where the form R_C(1, 1 + e) would cancel in 1 + e when p is small against
 * x, y, z. Double-double keeps the many steps needed for very unequal arguments from
 * accumulating roundings, and the principal value, whose terms cancel, from amplifying them.
 */
double rj_positive_dd(double x0, double y0, double z0, double p0) {
    DD x{x0, 0.0};
    DD y{y0, 0.0};
    DD z{z0, 0.0};
    DD p{p0, 0.0};
    DD sum{0.0, 0.0};
    double power = 1.0; // 4^-m
    DD a = (x + y + z + p * 2.0) / 5.0;
    const double a0 = a.hi;
    double q =
        std::max({std::fabs(a0 - x0), std::fabs(a0 - y0), std::fabs(a0 - z0), std::fabs(a0 - p0)}) /
        kDeviation;
    for (int m = 0; m < 400 && power * q >= std::fabs(a.hi); ++m) {
        DD sx = sqrt_dd(x);
        DD sy = sqrt_dd(y);
        DD sz = sqrt_dd(z);
        DD lambda = sx * sy + sx * sz + sy * sz;
        DD alpha = p * (sx + sy + sz) + sx * sy * sz;
        DD beta = p + lambda;
        sum = sum + rc(to_double(alpha * alpha), to_double(p * beta * beta)) * power;
        x = (x + lambda) * 0.25;
        y = (y + lambda) * 0.25;
        z = (z + lambda) * 0.25;
        p = (p + lambda) * 0.25;
        a = (a + lambda) * 0.25;
        power *= 0.25;
    }
    // Deviations from the original arguments: A_m - x_m = 4^-m (A_0 - x_0).
    DD a0_dd = (DD{x0, 0.0} + y0 + z0 + DD{p0, 0.0} * 2.0) / 5.0;
    double vx = to_double((a0_dd - x0) * power / a);
    double vy = to_double((a0_dd - y0) * power / a);
    double vz = to_double((a0_dd - z0) * power / a);
    double vp = -(vx + vy + vz) / 2.0;
    double ah = to_double(a);
    return to_double(sum * 3.0 + power * std::pow(ah, -1.5) * series_rdj({vx, vy, vz, vp, vp}));
}

/**
 * R_J for p > 0 by duplication in float64, with the terms R_C(alpha_m^2, beta_m),
 * alpha = p (sqrt x + sqrt y + sqrt z) + sqrt(x y z) and beta = p (p + lambda)^2: two positive
 * arguments, where the form R_C(1, 1 + e) would cancel in 1 + e when p is small against x, y, z.
 * The ratio beta / alpha^2 tends to 1 as the arguments merge, so from |1 - beta / alpha^2| <= 1/16
 * on the term is a short series in that difference, whose rounding enters only to first order. The
 * terms are off the dependency chain of the duplication, so they overlap the next steps.
 * `cancels` selects double-double, for the principal value and for Pi.
 */
double rj_positive(double x0, double y0, double z0, double p0, bool cancels = false) {
    // Arguments beyond 2^+-300 (zero apart) go to the scaled form, whose products cannot leave
    // the float64 range.
    double top = std::max({x0, y0, z0, p0});
    double bottom = p0;
    for (double v : {x0, y0, z0}) {
        bottom = v > 0 ? std::min(bottom, v) : bottom;
    }
    if (top > 0x1p300 || bottom < 0x1p-300) {
        return rj_wide(x0, y0, z0, p0);
    }
    // The principal value amplifies the error of R_J where its terms cancel.
    if (cancels || top > kFloat64Spread * bottom) {
        return rj_positive_dd(x0, y0, z0, p0);
    }
    double x = x0;
    double y = y0;
    double z = z0;
    double p = p0;
    // The terms are summed with their rounding errors (two_sum), which costs nothing on the
    // dependency chain.
    double sum = 0.0;
    double carry = 0.0;
    double power = 1.0; // 4^-m
    double a = (x + y + z + 2.0 * p) / 5.0;
    const double a0 = a;
    double q =
        std::max({std::fabs(a0 - x0), std::fabs(a0 - y0), std::fabs(a0 - z0), std::fabs(a0 - p0)}) /
        kDeviation;
    for (int m = 0; m < 400 && power * q >= std::fabs(a); ++m) {
        double sx = std::sqrt(x);
        double sy = std::sqrt(y);
        double sz = std::sqrt(z);
        double lambda = std::fma(sx, sy, std::fma(sx, sz, sy * sz));
        double alpha = std::fma(p, sx + sy + sz, sx * sy * sz);
        double beta = p + lambda;
        double r = beta / alpha;
        double t = std::fma(-p * r, r, 1.0);
        double term =
            std::fabs(t) <= 0.0625 ? rc_series(t) / alpha : rc(alpha * alpha, p * beta * beta);
        DD next = two_sum(sum, term * power);
        sum = next.hi;
        carry += next.lo;
        x = 0.25 * (x + lambda);
        y = 0.25 * (y + lambda);
        z = 0.25 * (z + lambda);
        p = 0.25 * (p + lambda);
        a = 0.25 * (a + lambda);
        power *= 0.25;
    }
    // Deviations from the original arguments: A_m - x_m = 4^-m (A_0 - x_0).
    double vx = (a0 - x0) * power / a;
    double vy = (a0 - y0) * power / a;
    double vz = (a0 - z0) * power / a;
    double vp = -(vx + vy + vz) / 2.0;
    double tail = power / (a * std::sqrt(a)) * series_rdj({vx, vy, vz, vp, vp});
    return std::fma(3.0, sum, std::fma(3.0, carry, tail));
}

/** R_C(r^2, y) for r >= 0, y > 0 without forming r^2 outside the float64 range: R_C is
 * homogeneous of degree -1/2, so both arguments are scaled by a power of 4 first. */
double rc_square(double r, double y) {
    double sy = std::sqrt(y);
    if (sy < 1e-100 * r) {
        // R_C(r^2, y) = acosh(r / sqrt y) / sqrt(r^2 - y), with acosh t = log(2t) to far below
        // the rounding for t > 1e100 (y would underflow in the scaling below).
        return (kLn2.hi + std::log(r) - std::log(sy)) / r;
    }
    int k = std::ilogb(std::fmax(r, sy));
    double rs = std::ldexp(r, -k);
    return std::ldexp(rc(rs * rs, std::ldexp(y, -2 * k)), -k);
}

/**
 * R_J for p > 0 with arguments beyond 2^+-300 (up to 1e600 apart): the duplication of rj_positive
 * with the term R_C(alpha^2, p beta^2), beta = p + lambda, written as R_C(r^2, p) / beta with
 * r = alpha / beta = (p / beta)(sqrt x + sqrt y + sqrt z) + (sqrt(x y) / beta) sqrt z, so that no
 * product leaves the float64 range. As the duplication shrinks the arguments they are scaled up
 * by 4^100 whenever their mean falls below 2^-100: R_J(4^j v) = 8^-j R_J(v), so the weights
 * 4^-m 8^j of the terms and 4^-m 4^j of the deviations are powers of two, kept as exponents.
 */
double rj_wide(double x0, double y0, double z0, double p0) {
    DD x{x0, 0.0};
    DD y{y0, 0.0};
    DD z{z0, 0.0};
    DD p{p0, 0.0};
    // The sum of the terms is sum 2^base, so that a result outside the float64 range is rounded
    // only once at the end.
    DD sum{0.0, 0.0};
    int base = 0;
    auto add = [&](double t, int exponent) {
        if (sum.hi == 0) {
            sum = DD{t, 0.0};
            base = exponent;
            return;
        }
        if (exponent > base) {
            sum = DD{std::ldexp(sum.hi, base - exponent), std::ldexp(sum.lo, base - exponent)};
            base = exponent;
        }
        sum = sum + std::ldexp(t, exponent - base);
    };
    int weight = 0; // log2 of 4^-m 8^j
    int shift = 0;  // log2 of 4^-m 4^j
    DD a = (x + y + z + p * 2.0) / 5.0;
    DD a0_dd = a;
    double q = std::max({std::fabs(a.hi - x0), std::fabs(a.hi - y0), std::fabs(a.hi - z0),
                         std::fabs(a.hi - p0)}) /
               kDeviation;
    for (int m = 0; m < 1200 && std::ldexp(q, shift) >= std::fabs(a.hi); ++m) {
        if (a.hi < 0x1p-100) {
            x = x * 0x1p200;
            y = y * 0x1p200;
            z = z * 0x1p200;
            p = p * 0x1p200;
            a = a * 0x1p200;
            shift += 200;
            weight += 300;
        }
        DD sx = sqrt_dd(x);
        DD sy = sqrt_dd(y);
        DD sz = sqrt_dd(z);
        DD lambda = sx * sy + sx * sz + sy * sz;
        DD beta = p + lambda;
        DD r = p / beta * (sx + sy + sz) + sx * sy / beta * sz;
        // The term with the exponent of beta taken out, so that it never leaves the normal range.
        int eb = std::ilogb(beta.hi);
        add(rc_square(to_double(r), to_double(p)) / std::ldexp(to_double(beta), -eb), weight - eb);
        x = (x + lambda) * 0.25;
        y = (y + lambda) * 0.25;
        z = (z + lambda) * 0.25;
        p = (p + lambda) * 0.25;
        a = (a + lambda) * 0.25;
        shift -= 2;
        weight -= 2;
    }
    auto deviation = [&](double v) {
        // (A_0 - v) 2^shift / A with the power of two applied last, where the deviation is about
        // 1e-3: the parts of the double-double would otherwise pass below the normal range.
        DD d = a0_dd - v;
        if (d.hi == 0) {
            return 0.0;
        }
        int e = std::ilogb(d.hi);
        DD scaled{std::ldexp(d.hi, -e), std::ldexp(d.lo, -e)};
        return std::ldexp(to_double(scaled / a), shift + e);
    };
    double vx = deviation(x0);
    double vy = deviation(y0);
    double vz = deviation(z0);
    double vp = -(vx + vy + vz) / 2.0;
    double ah = to_double(a);
    double tail = std::pow(ah, -1.5) * series_rdj({vx, vy, vz, vp, vp});
    sum = sum * 3.0;
    add(tail, weight);
    // One rounding into the float64 range: overflow gives inf, a subnormal R_J its nearest value.
    return std::ldexp(to_double(sum), base);
}

/**
 * K(m) and E(m) for m < 1 as double-doubles, by the arithmetic-geometric mean:
 * K = pi / (2 AGM(1, sqrt(1 - m))), E = K (1 - sum_n 2^(n - 1) c_n^2) with c_0^2 = m.
 */
void complete_ke_dd(double m, DD& k, DD& e) {
    DD a{1.0, 0.0};
    DD b = sqrt_dd(two_sum(1.0, -m));
    DD sum{0.5 * m, 0.0}; // 2^-1 c_0^2
    double weight = 0.5;
    for (int i = 0; i < 60; ++i) {
        DD c = (a - b) * 0.5;
        DD next = (a + b) * 0.5;
        weight *= 2.0;
        // Once c_n <= 1e-17 a, the next mean is within c_(n+1) = c_n^2 / (4 a_(n+1)) <= 3e-35 a
        // of the limit and the next term of the sum below 1e-68: stopping here, rather than at a
        // c of 1e-33 that the rounding of the double-double means may never reach, saves the
        // last steps.
        if (std::fabs(c.hi) <= 1e-17 * a.hi) {
            a = next;
            sum = sum + c * c * weight;
            break;
        }
        b = sqrt_dd(a * b);
        a = next;
        sum = sum + c * c * weight;
    }
    k = kPiDd / (a.hi * 2.0) - kPiDd * (a.lo / (2.0 * a.hi * a.hi));
    e = k * (DD{1.0, 0.0} - sum);
}

/**
 * K(m) (k = true) or E(m) for finite m < 1, correctly rounded in practice, for the incomplete
 * integrals and Pi, which add multiples of it to other terms; the public complete integrals take
 * the faster float64 kernel.
 */
double complete_accurate(double m, bool k) {
    if (m < -1e30) {
        // AGM(1, sqrt(1 - m)) would overflow its square; K(m) = R_F(0, 1 - m, 1).
        return k ? carlson_rf(0.0, 1.0 - m, 1.0) : 2.0 * carlson_rg(0.0, 1.0 - m, 1.0);
    }
    DD kk{0.0, 0.0};
    DD ee{0.0, 0.0};
    complete_ke_dd(m, kk, ee);
    return to_double(k ? kk : ee);
}

/** phi = k pi + r with |r| <= pi / 2, r formed with pi as a double-double. */
double reduce_pi(double phi, double& k) {
    k = std::nearbyint(phi / kPiDd.hi);
    return to_double((DD{phi, 0.0} - two_prod(k, kPiDd.hi)) - k * kPiDd.lo);
}

/** Jacobi sn, cn, dn for 0 < m <= 1/2 by the descending Landen (AGM) scheme. */
void jacobi_unit(double u, double m, double& sn, double& cn, double& dn) {
    std::array<double, 40> a{};
    std::array<double, 40> c{};
    a[0] = 1.0;
    double b = std::sqrt(1.0 - m);
    c[0] = std::sqrt(m);
    int n = 0;
    while (n < 38 && std::fabs(c[static_cast<std::size_t>(n)]) > 1e-17) {
        auto un = static_cast<std::size_t>(n);
        a[un + 1] = 0.5 * (a[un] + b);
        c[un + 1] = 0.5 * (a[un] - b);
        b = std::sqrt(a[un] * b);
        ++n;
    }
    double phi = std::ldexp(a[static_cast<std::size_t>(n)] * u, n);
    for (int i = n; i >= 1; --i) {
        auto ui = static_cast<std::size_t>(i);
        phi = 0.5 * (phi + std::asin(c[ui] * std::sin(phi) / a[ui]));
    }
    sn = std::sin(phi);
    cn = std::cos(phi);
    // dn = sqrt(1 - m sn^2) with 1 - m sn^2 >= 1/2 for m <= 1/2: the error of sn enters
    // scaled by m sn^2 / dn^2 <= 1, so dn keeps the relative accuracy of sn.
    dn = std::sqrt(std::fma(-m * sn, sn, 1.0));
}

/**
 * Jacobi sn, cn, dn for 1/2 < m < 1 given the complementary modulus kp = sqrt(1 - m),
 * by Landen's ascending transformation (DLMF 22.7.5-22.7.7): with k = sqrt(1 - kp^2),
 * k2' = (1 - k) / (1 + k) and w = u / (1 + k2'),
 * sn(u, k) = (1 + k2') sn cn / dn, cn(u, k) = (dn^2 - k2') / ((1 - k2') dn),
 * dn(u, k) = (dn^2 + k2') / ((1 + k2') dn), all at (w, k2). The complementary modulus falls as
 * k2' = kp^2 / (1 + k)^2, about kp^2 / 4, so a few steps reach kp < 1e-8, where the expansions
 * about m = 1 to first order in kp^2 (DLMF 22.10.ii) are exact to about 1e-32. Every step is a
 * product or a sum of positive terms (dn^2 - k2' only where cn is small), so nothing is
 * ill-conditioned as m approaches 1, unlike the asin steps of the descending scheme.
 */
void jacobi_ascending(DD u, double kp, double& sn, double& cn, double& dn) {
    std::array<double, 8> steps{};
    int n = 0;
    // The argument w = u / prod (1 + k2') in double-double: dn and cn change relatively by
    // about w times the relative change of w, so a rounded w would cost several ULP.
    DD w = u;
    while (kp >= 1e-8 && n < 8) {
        double k = std::sqrt((1.0 - kp) * (1.0 + kp));
        kp = kp * kp / ((1.0 + k) * (1.0 + k));
        steps[static_cast<std::size_t>(n++)] = kp;
        w = w / two_sum(1.0, kp);
    }
    double m1 = kp * kp;
    double wh = w.hi;
    double t = std::tanh(wh);
    double ch = std::cosh(wh);
    double sech = 1.0 / ch;
    double sc = std::sinh(wh) * ch;
    // The low part of w to first order (tanh' = sech^2, sech' = -sech tanh), and the terms of
    // first order in m1 = kp^2.
    double s0 = t + sech * sech * (w.lo + 0.25 * m1 * (sc - wh));
    double c0 = sech * (1.0 - t * (w.lo + 0.25 * m1 * (sc - wh)));
    double d0 = sech * (1.0 - t * (w.lo - 0.25 * m1 * (sc + wh)));
    // The steps back up in double-double, so that their roundings do not add up.
    DD s{s0, 0.0};
    DD c{c0, 0.0};
    DD d{d0, 0.0};
    for (int i = n; i-- > 0;) {
        double q = steps[static_cast<std::size_t>(i)];
        DD d2 = d * d;
        DD next_s = s * c * two_sum(1.0, q) / d;
        DD next_c = (d2 - q) / (d * two_sum(1.0, -q));
        d = (d2 + q) / (d * two_sum(1.0, q));
        s = next_s;
        c = next_c;
    }
    sn = to_double(s);
    cn = to_double(c);
    dn = to_double(d);
}

/** K = pi / (2 AGM(1, sqrt(mc))) in double-double from the complementary parameter mc = 1 - m,
 * 0 < mc <= 1, given as a double-double. */
DD complete_k_complement_dd(DD mc) {
    DD a{1.0, 0.0};
    DD b = sqrt_dd(mc);
    for (int i = 0; i < 60; ++i) {
        DD c = (a - b) * 0.5;
        DD next = (a + b) * 0.5;
        // As in complete_ke_dd: from c_n <= 1e-17 a on, the next mean is the limit to 3e-35.
        if (std::fabs(c.hi) <= 1e-17 * a.hi) {
            a = next;
            break;
        }
        b = sqrt_dd(a * b);
        a = next;
    }
    return kPiDd / (a.hi * 2.0) - kPiDd * (a.lo / (2.0 * a.hi * a.hi));
}

/**
 * sn, cn, dn of the double-double argument u for 0 < m < 1 with the complementary parameter
 * mc = 1 - m as a double-double: u is reduced modulo 2K (K in double-double, with the sign
 * changes of sn and cn), so that the Landen schemes see |r| <= K; the ascending one takes r in
 * double-double.
 */
void jacobi_reduced(DD u, double m, DD mc, double& sn, double& cn, double& dn) {
    // sn(u + 2K) = -sn(u), cn(u + 2K) = -cn(u), dn(u + 2K) = dn(u).
    DD two_k = complete_k_complement_dd(mc) * 2.0;
    double halves = std::nearbyint(u.hi / two_k.hi);
    DD r = u;
    if (halves != 0) {
        r = (u - two_prod(halves, two_k.hi)) - halves * two_k.lo;
    }
    if (m > 0.5) {
        // The asin steps of the descending scheme lose accuracy as m grows and become
        // ill-conditioned near 1; the ascending transformation is also the faster one here.
        jacobi_ascending(r, std::sqrt(to_double(mc)), sn, cn, dn);
    } else {
        jacobi_unit(to_double(r), m, sn, cn, dn);
    }
    if (std::fmod(halves, 2.0) != 0) {
        sn = -sn;
        cn = -cn;
    }
}

/** Up to this parameter jacobi_elliptic takes the float64 Landen scheme; above, the roundings
 * of its steps would exceed 7 ULP in dn. */
constexpr double kLandenFloat64 = 0.9;

/**
 * Jacobi sn, cn, dn for 0 < m <= kLandenFloat64 and |u| <= 1e6 in float64 by the descending
 * Landen (Gauss) transformation without arcsines (DLMF 22.7.1-22.7.3): the AGM
 * a_(n+1) = (a_n + b_n) / 2, b_(n+1) = sqrt(a_n b_n), c_(n+1) = (a_n - b_n) / 2 gives the moduli
 * k_n = c_n / a_n with 1 - k_n = b_(n-1) / a_n, and prod (1 + k_n) = 1 / a_N, so the bottom
 * argument is w = u a_N. Once k_N^4 w^2 < 1e-20, the expansions to first order in k_N^2
 * (DLMF 22.10.4-22.10.6) hold at w, and the steps back up,
 * sn = (1 + k) s / (1 + k s^2), cn = c d / (1 + k s^2), dn = ((1 - k) + k c^2) / (1 + k s^2), are
 * products and quotients of positive factors. The error of w would scale with |w|, so the AGM
 * carries the low parts of a and b to first order and w is reduced modulo pi as a double-double.
 */
void jacobi_landen(double u, double m, double& sn, double& cn, double& dn) {
    DD mc = two_sum(1.0, -m);
    double ah = 1.0;
    double al = 0.0;
    double bh = std::sqrt(mc.hi);
    double bl = (std::fma(-bh, bh, mc.hi) + mc.lo) / (2.0 * bh);
    std::array<double, 12> k{};
    std::array<double, 12> kc{}; // 1 - k_n = b_(n-1) / a_n
    std::size_t n = 0;
    double bottom = std::sqrt(m);
    // The neglected terms of the expansion at the bottom are of order k_N^4 w^2.
    double reach = 1e-10 / (1.0 + std::fabs(u));
    while (bottom * bottom >= reach && n < k.size()) {
        double c = 0.5 * (ah - bh);
        DD sum = two_sum(ah, bh);
        double next_al = 0.5 * (sum.lo + al + bl);
        double ph = ah * bh;
        double pl = std::fma(ah, bh, -ph) + std::fma(ah, bl, al * bh);
        double sh = std::sqrt(ph);
        double previous_b = bh;
        bl = (std::fma(-sh, sh, ph) + pl) / (2.0 * sh);
        bh = sh;
        ah = 0.5 * sum.hi;
        al = next_al;
        bottom = c / ah;
        kc[n] = previous_b / ah;
        k[n++] = bottom;
    }
    // w = u a_N as a double-double, reduced by multiples of pi (pi in double-double).
    DD w = two_prod(u, ah) + u * al;
    double turns = std::nearbyint(w.hi / kPiDd.hi);
    double r = to_double((w - two_prod(turns, kPiDd.hi)) - turns * kPiDd.lo);
    double s = 0;
    double c = 0;
    detail::sincos(r, s, c);
    if (std::fmod(turns, 2.0) != 0) {
        s = -s;
        c = -c;
    }
    // First order in q = k_N^2 / 4; z - sin z cos z with the unreduced argument.
    double q = 0.25 * bottom * bottom;
    double secular = q * (w.hi - s * c);
    double d = std::fma(-2.0 * q * s, s, 1.0);
    double s0 = std::fma(-secular, c, s);
    c = std::fma(secular, s, c);
    s = s0;
    while (n-- > 0) {
        double kn = k[n];
        double t = kn * s * s;
        double inverse = 1.0 / (1.0 + t);
        // 1 - k s^2 = (1 - k) + k c^2, two positive terms: dn reaches down to sqrt(1 - m).
        double next_d = std::fma(kn * c, c, kc[n]) * inverse;
        s = (1.0 + kn) * s * inverse;
        c = c * d * inverse;
        d = next_d;
    }
    sn = s;
    cn = c;
    dn = d;
}

} // namespace

double carlson_rf(double x, double y, double z) {
    if (std::isnan(x) || std::isnan(y) || std::isnan(z) || x < 0 || y < 0 || z < 0) {
        return kNan;
    }
    if ((x == 0) + (y == 0) + (z == 0) > 1) {
        return kInf;
    }
    if (std::isinf(x) || std::isinf(y) || std::isinf(z)) {
        return 0.0;
    }
    double a = (x + y + z) / 3.0;
    const double a0 = a;
    const double x0 = x;
    const double y0 = y;
    double q = std::max({std::fabs(a0 - x), std::fabs(a0 - y), std::fabs(a0 - z)}) / kDeviation;
    double power = 1.0;
    for (int m = 0; m < 200 && power * q >= std::fabs(a); ++m) {
        double sx = std::sqrt(x);
        double sy = std::sqrt(y);
        double sz = std::sqrt(z);
        double lambda = sx * sy + sx * sz + sy * sz;
        x = 0.25 * (x + lambda);
        y = 0.25 * (y + lambda);
        z = 0.25 * (z + lambda);
        a = 0.25 * (a + lambda);
        power *= 0.25;
    }
    double vx = (a0 - x0) * power / a;
    double vy = (a0 - y0) * power / a;
    double vz = -(vx + vy);
    double e2 = vx * vy - vz * vz;
    double e3 = vx * vy * vz;
    // DLMF 19.36.1.
    return (1.0 - e2 / 10.0 + e3 / 14.0 + e2 * e2 / 24.0 - 3.0 * e2 * e3 / 44.0) / std::sqrt(a);
}

double carlson_rd(double x, double y, double z) {
    if (std::isnan(x) || std::isnan(y) || std::isnan(z) || x < 0 || y < 0 || !(z > 0) ||
        (x == 0 && y == 0)) {
        return (x == 0 && y == 0 && z > 0) ? kInf : kNan;
    }
    if (std::isinf(x) || std::isinf(y) || std::isinf(z)) {
        return 0.0;
    }
    double a = (x + y + 3.0 * z) / 5.0;
    const double a0 = a;
    const double x0 = x;
    const double y0 = y;
    double q = std::max({std::fabs(a0 - x), std::fabs(a0 - y), std::fabs(a0 - z)}) / kDeviation;
    double power = 1.0;
    double sum = 0;
    for (int m = 0; m < 200 && power * q >= std::fabs(a); ++m) {
        double sx = std::sqrt(x);
        double sy = std::sqrt(y);
        double sz = std::sqrt(z);
        double lambda = sx * sy + sx * sz + sy * sz;
        sum += power / (sz * (z + lambda));
        x = 0.25 * (x + lambda);
        y = 0.25 * (y + lambda);
        z = 0.25 * (z + lambda);
        a = 0.25 * (a + lambda);
        power *= 0.25;
    }
    double vx = (a0 - x0) * power / a;
    double vy = (a0 - y0) * power / a;
    double vz = -(vx + vy) / 3.0;
    return power * std::pow(a, -1.5) * series_rdj({vx, vy, vz, vz, vz}) + 3.0 * sum;
}

double carlson_rj(double x, double y, double z, double p) {
    if (std::isnan(x) || std::isnan(y) || std::isnan(z) || std::isnan(p) || x < 0 || y < 0 ||
        z < 0 || p == 0 || (x == 0) + (y == 0) + (z == 0) > 1) {
        return (p == 0 || (x == 0) + (y == 0) + (z == 0) > 1) && !std::isnan(p) ? kInf : kNan;
    }
    if (std::isinf(x) || std::isinf(y) || std::isinf(z) || std::isinf(p)) {
        return 0.0;
    }
    if (p > 0) {
        return rj_positive(x, y, z, p);
    }
    // Cauchy principal value (Carlson's transformation to q > 0) with x <= y <= z:
    // (y - p) R_J(x, y, z, p) = (q - y) R_J(x, y, z, q) - 3 R_F(x, y, z) + 3 sqrt(y) R_C(x z, p q),
    // q = y + (z - y)(y - x) / (y - p).
    std::array<double, 3> v{x, y, z};
    std::sort(v.begin(), v.end());
    double lo = v[0];
    double mid = v[1];
    double hi = v[2];
    double q = mid + (hi - mid) * (mid - lo) / (mid - p);
    // The three terms cancel for small |p|: R_F in double-double, the rest from their float64
    // values with the combination in double-double.
    DD value = two_prod(q - mid, rj_positive(lo, mid, hi, q, true)) - rf_dd(lo, mid, hi) * 3.0 +
               two_prod(3.0 * std::sqrt(mid), rc(lo * hi, p * q));
    return to_double(value / (mid - p));
}

namespace {

/** R_J with the double-double duplication for p > 0, for Legendre's Pi, whose contracts keep
 * the accuracy of that duplication. */
double rj_accurate(double x, double y, double z, double p) {
    bool regular = p > 0 && std::isfinite(x) && std::isfinite(y) && std::isfinite(z) &&
                   std::isfinite(p) && x >= 0 && y >= 0 && z >= 0 &&
                   (x == 0) + (y == 0) + (z == 0) <= 1;
    return regular ? rj_positive(x, y, z, p, true) : carlson_rj(x, y, z, p);
}

} // namespace

double carlson_rg(double x, double y, double z) {
    if (std::isnan(x) || std::isnan(y) || std::isnan(z) || x < 0 || y < 0 || z < 0) {
        return kNan;
    }
    if (std::isinf(x) || std::isinf(y) || std::isinf(z)) {
        return kInf;
    }
    // R_G = [z R_F - (x - z)(y - z) R_D / 3 + sqrt(x y / z)] / 2 with z the middle value, so that
    // all three terms are non-negative (DLMF 19.21.10).
    std::array<double, 3> v{x, y, z};
    std::sort(v.begin(), v.end());
    double lo = v[0];
    double mid = v[1];
    double hi = v[2];
    double scale = 1.0;
    if (hi > 0x1p200 || (hi < 0x1p-200 && hi > 0)) {
        // R_G is homogeneous of degree 1/2: R_G(4^-k v) = 2^-k R_G(v). Scaling hi to [1, 4)
        // keeps the products below from overflowing or underflowing; arguments that underflow
        // to zero change the result by far less than its rounding.
        int k = std::ilogb(hi) / 2;
        lo = std::ldexp(lo, -2 * k);
        mid = std::ldexp(mid, -2 * k);
        hi = std::ldexp(hi, -2 * k);
        scale = std::ldexp(1.0, k);
    }
    if (mid < hi * 0x1p-120) {
        // R_G(x, y, z) = (sqrt(z) / 2) (1 + O((y / z) log(z / y))) for x <= y << z; the formula
        // below would pass through an R_D that overflows.
        return scale * 0.5 * std::sqrt(hi);
    }
    return scale * 0.5 *
           (mid * carlson_rf(lo, hi, mid) +
            (mid - lo) * (hi - mid) * carlson_rd(lo, hi, mid) / 3.0 + std::sqrt(lo * hi / mid));
}

namespace {

/**
 * K(m) (k = true) or E(m) for 0 <= m < 1 with p = 1 - m: the fits of K and E below m = 7/8, and
 * above it the forms K = P(p) - log(p) K(p) / pi and E = P(p) - p log(p) Q(p), whose terms are
 * positive, so that the logarithmic singularity at m = 1 costs no accuracy.
 */
[[gnu::always_inline]] inline double complete_unit(double m, double p, bool k) {
    if (m < 0.875) {
        return k ? detail::piecewise_indexed<kEllipticKDirect>(m)
                 : detail::piecewise_indexed<kEllipticEDirect>(m);
    }
    double lp = -std::log(p);
    if (k) {
        return std::fma(lp * kInvPiDd.hi, detail::piecewise_indexed<kEllipticKDirect>(p),
                        detail::piecewise(kEllipticKLog, p));
    }
    return std::fma(lp * p, detail::piecewise(kEllipticELogQ, p),
                    detail::piecewise(kEllipticELog, p));
}

/**
 * K(m) or E(m) for finite m < 1 in float64. For m < 0 the imaginary-modulus transformation
 * (DLMF 19.7.5) K(m) = K(m') / sqrt(1 - m), E(m) = sqrt(1 - m) E(m') with m' = -m / (1 - m)
 * in [0, 1) and 1 - m' = 1 / (1 - m). The rounding of 1 - m = t + e enters the factor to first
 * order, sqrt(t + e) = sqrt(t) (1 + e / (2t)), so that one reciprocal serves every step.
 */
[[gnu::always_inline]] inline double complete_float64(double m, bool k) {
    // Both forms are formed and one is selected: with random arguments a branch on the sign of m
    // would be mispredicted often enough to cost more than the transformation.
    bool negative = m < 0;
    DD t = two_sum(1.0, -m);
    double p = 1.0 / t.hi;
    // m' = -m p below 1/2, else 1 - p, which rounds less; the log form needs p itself. For
    // m >= 0, t.hi = 1 - m.
    double mu = !negative ? m : (m > -1.0 ? -m * p : 1.0 - p);
    double pu = !negative ? t.hi : (m > -1.0 ? 0.5 : p);
    double v = complete_unit(mu, pu, k);
    double half_e = 0.5 * t.lo * p;
    if (k) {
        double f = v * std::sqrt(p);
        return negative ? std::fma(f, -half_e, f) : v;
    }
    // E carries the tighter contract: v sqrt(t + e) with one rounding, the square root corrected
    // by its residual t - s^2 (1/s = s p).
    double r = std::sqrt(t.hi);
    double correction = std::fma(-r, r, t.hi) * 0.5 * (r * p) + r * half_e;
    DD f = two_prod(v, r);
    return negative ? f.hi + std::fma(v, correction, f.lo) : v;
}

} // namespace

double elliptic_k(double m) {
    if (std::isnan(m) || m > 1) {
        return kNan;
    }
    if (m == 1) {
        return kInf;
    }
    if (m == -kInf) {
        return 0.0;
    }
    return complete_float64(m, true);
}

double elliptic_e(double m) {
    if (std::isnan(m) || m > 1) {
        return kNan;
    }
    if (m == 1) {
        return 1.0;
    }
    if (m == -kInf) {
        return kInf;
    }
    return complete_float64(m, false);
}

namespace {

/**
 * Pi(n | m) = cel(kc, p, 1, 1) with kc = sqrt(1 - m) > 0 and p = 1 - n > 0, by Bulirsch's Gauss
 * transformation of the general complete integral (R. Bulirsch, Numerical calculation of
 * elliptic integrals and elliptic functions III, Numer. Math. 13, 1969, 305-315): the
 * arithmetic-geometric mean of 1 and kc carries a and b along, converging quadratically, and
 * every quantity stays positive, so the roundings do not cancel. The iteration stops once the
 * means agree to 2^-28, where the next step leaves a relative error below 2^-58.
 */
double cel_pi(double kc, double p) {
    p = std::sqrt(p);
    double a = 1.0;
    double b = 1.0 / p;
    double e = kc;
    double em = 1.0;
    for (int i = 0; i < 40; ++i) {
        double f = a;
        a += b / p;
        double g = e / p;
        b = 2.0 * std::fma(f, g, b);
        p += g;
        g = em;
        em += kc;
        if (std::fabs(g - kc) <= 0x1p-28 * g) {
            break;
        }
        kc = 2.0 * std::sqrt(e);
        e = kc * em;
    }
    return 0.5 * kPiDd.hi * std::fma(a, em, b) / (em * (em + p));
}

} // namespace

double elliptic_pi(double n, double m) {
    if (std::isnan(n) || std::isnan(m) || m > 1 || n == 1) {
        return n == 1 && !(m > 1) ? kInf : kNan;
    }
    if (n < 1 && m < 1 && std::isfinite(n) && std::isfinite(m)) {
        return cel_pi(std::sqrt(1.0 - m), 1.0 - n);
    }
    // Infinite arguments and m = 1: Carlson's forms give the limits.
    double y = to_double(two_sum(1.0, -m));
    if (n < -1 && m < 0 && 4.0 * m <= n) {
        // Carlson's transformation with the distinguished argument 0 (DLMF 19.21.12 as x -> 0,
        // where the R_C term vanishes): p R_J(0, y, 1, p) + q R_J(0, y, 1, q) = 3 R_F(0, y, 1)
        // with p q = y. With p = 1 - n and q = y / (1 - n),
        // Pi(n | m) = (R_F(0, y, 1) - (n / 3) q R_J(0, y, 1, q)) / (1 - n),
        // two positive terms for n < 0, whatever the sign of m. R_F(0, y, 1) = K(m) comes from
        // the arithmetic-geometric mean in double-double. For m < 0 with 1 - m / n > 3/4 the
        // form below is the more accurate one (its negative term is then small).
        double p = 1.0 - n;
        double q = y / p;
        return (complete_accurate(m, true) - n / 3.0 * q * rj_accurate(0.0, y, 1.0, q)) / p;
    }
    if (n < 0 && (m >= 0 || 3.0 * n < 4.0 * m)) {
        // R_F(0, y, 1) + (n / 3) R_J(0, y, 1, 1 - n) cancels as n falls below -1. Carlson's
        // transformation of R_J (DLMF 19.21.12) with the distinguished argument 1, p = 1 - n and
        // q = 1 - m / n, (p - 1)(q - 1) = m, turns it into
        // Pi(n | m) = -m / (3 n) R_J(0, y, 1, q) + R_C(0, p q), R_C(0, w) = pi / (2 sqrt(w)),
        // two positive terms for m >= 0. For m < 0 the first term is negative and grows as q
        // approaches 0, so the form is used while q > 1/4 (n < 4 m / 3), where it is the more
        // accurate of the two.
        double q = 1.0 - m / n;
        return -m / (3.0 * n) * rj_accurate(0.0, y, 1.0, q) +
               0.5 * kPiDd.hi / std::sqrt((1.0 - n) * q);
    }
    return carlson_rf(0.0, y, 1.0) + n / 3.0 * rj_accurate(0.0, y, 1.0, 1.0 - n);
}

double elliptic_f(double phi, double m) {
    if (std::isnan(phi) || std::isnan(m) || std::isinf(phi)) {
        return kNan;
    }
    double k = 0;
    double r = reduce_pi(phi, k);
    double s = std::sin(r);
    double c = std::cos(r);
    double y = c * c + (1.0 - m) * s * s;
    if (y < 0 || (k != 0 && !(m < 1))) {
        return kNan;
    }
    double value = s * carlson_rf(c * c, y, 1.0);
    return k == 0 ? value : value + 2.0 * k * complete_accurate(m, true);
}

namespace {

/**
 * s R_F(x, y, 1) - m s^3 R_D(x, y, 1) / 3 for x = c^2 and y = c^2 + (1 - m) s^2 as in
 * elliptic_e_incomplete: both duplication sequences have the same arguments, so one loop serves
 * them, running until both series hold (DLMF 19.36.1 for R_F, as carlson_rf and carlson_rd).
 * Positive finite x, y and z = 1 only (not both x and y zero).
 */
double incomplete_e_terms(double x, double y, double s, double m) {
    double z = 1.0;
    double af = (x + y + z) / 3.0;
    double ad = (x + y + 3.0 * z) / 5.0;
    const double af0 = af;
    const double ad0 = ad;
    const double x0 = x;
    const double y0 = y;
    double qf = std::max({std::fabs(af0 - x), std::fabs(af0 - y), std::fabs(af0 - z)}) / kDeviation;
    double qd = std::max({std::fabs(ad0 - x), std::fabs(ad0 - y), std::fabs(ad0 - z)}) / kDeviation;
    double power = 1.0;
    double sum = 0;
    for (int i = 0; i < 200 && (power * qf >= af || power * qd >= ad); ++i) {
        double sx = std::sqrt(x);
        double sy = std::sqrt(y);
        double sz = std::sqrt(z);
        double lambda = sx * sy + sx * sz + sy * sz;
        sum += power / (sz * (z + lambda));
        x = 0.25 * (x + lambda);
        y = 0.25 * (y + lambda);
        z = 0.25 * (z + lambda);
        af = 0.25 * (af + lambda);
        ad = 0.25 * (ad + lambda);
        power *= 0.25;
    }
    double fx = (af0 - x0) * power / af;
    double fy = (af0 - y0) * power / af;
    double fz = -(fx + fy);
    double e2 = fx * fy - fz * fz;
    double e3 = fx * fy * fz;
    double rf =
        (1.0 - e2 / 10.0 + e3 / 14.0 + e2 * e2 / 24.0 - 3.0 * e2 * e3 / 44.0) / std::sqrt(af);
    double dx = (ad0 - x0) * power / ad;
    double dy = (ad0 - y0) * power / ad;
    double dz = -(dx + dy) / 3.0;
    double rd = power / (ad * std::sqrt(ad)) * series_rdj({dx, dy, dz, dz, dz}) + 3.0 * sum;
    return s * rf - m * s * s * s * rd / 3.0;
}

} // namespace

double elliptic_e_incomplete(double phi, double m) {
    if (std::isnan(phi) || std::isnan(m) || std::isinf(phi)) {
        return kNan;
    }
    double k = 0;
    double r = reduce_pi(phi, k);
    double s = std::sin(r);
    double c = std::cos(r);
    double y = c * c + (1.0 - m) * s * s;
    if (y < 0 || (k != 0 && !(m <= 1))) {
        return kNan;
    }
    double value = 0;
    if (m == 1) {
        value = s; // E(r | 1) = sin r for |r| <= pi / 2.
    } else if (m > 0.999 && m < 1) {
        // Near m = 1 and phi = pi / 2 the two terms below cancel (both grow as cos^2 r + (1 - m)
        // sin^2 r falls to 0). DLMF 19.25.10, scaled by sin^2 r through homogeneity, has three
        // non-negative terms for 0 <= m <= 1 (cos r >= 0 for |r| <= pi / 2):
        // E = (1 - m) s R_F(c^2, y, 1) + m (1 - m) s^3 R_D(c^2, 1, y) / 3 + m s c / sqrt(y).
        double m1 = to_double(two_sum(1.0, -m));
        value = m1 * s * carlson_rf(c * c, y, 1.0) +
                m * m1 * s * s * s * carlson_rd(c * c, 1.0, y) / 3.0 + m * s * c / std::sqrt(y);
    } else if (std::isfinite(y) && (c != 0 || y != 0)) {
        value = incomplete_e_terms(c * c, y, s, m);
    } else {
        value = s * carlson_rf(c * c, y, 1.0) - m * s * s * s * carlson_rd(c * c, y, 1.0) / 3.0;
    }
    if (s == 0) {
        value = r;
    }
    return k == 0 ? value : value + 2.0 * k * complete_accurate(m, false);
}

double elliptic_pi_incomplete(double n, double phi, double m) {
    if (std::isnan(n) || std::isnan(phi) || std::isnan(m) || std::isinf(phi)) {
        return kNan;
    }
    double k = 0;
    double r = reduce_pi(phi, k);
    double s = std::sin(r);
    double c = std::cos(r);
    double y = c * c + (1.0 - m) * s * s;
    double p = 1.0 - n * s * s;
    if (y < 0 || p == 0 || (k != 0 && !(m < 1 && n != 1))) {
        return p == 0 ? kInf : kNan;
    }
    double value =
        s * carlson_rf(c * c, y, 1.0) + n * s * s * s * carlson_rj(c * c, y, 1.0, p) / 3.0;
    if (s == 0) {
        value = r;
    }
    return k == 0 ? value : value + 2.0 * k * elliptic_pi(n, m);
}

void jacobi_elliptic(double u, double m, double& sn, double& cn, double& dn) {
    if (std::isnan(u) || std::isnan(m) || std::isinf(u)) {
        sn = cn = dn = kNan;
        return;
    }
    if (m == 0) {
        sn = std::sin(u);
        cn = std::cos(u);
        dn = 1.0;
        return;
    }
    if (m == 1) {
        sn = std::tanh(u);
        cn = 1.0 / std::cosh(u);
        dn = cn;
        return;
    }
    // The transformations below (DLMF 22.17.2-22.17.4 and 22.17.6-22.17.8) scale the argument by
    // sqrt(m) or sqrt(1 - m); the scaled argument and the complementary parameter of the new
    // modulus are double-doubles, so that neither the rounding of the product nor that of the new
    // parameter (which moves its period) enters the reduction modulo 2K.
    if (m > 1) {
        // Reciprocal modulus: sn(u|m) = sn(u sqrt(m) | 1/m) / sqrt(m), cn = dn(..), dn = cn(..),
        // with 1 - 1/m = (m - 1) / m.
        DD k = sqrt_dd(DD{m, 0.0});
        double s = 0;
        double c = 0;
        double d = 0;
        jacobi_reduced(k * u, 1.0 / m, two_sum(m, -1.0) / m, s, c, d);
        sn = s / k.hi;
        cn = d;
        dn = c;
        return;
    }
    if (m < 0) {
        // Imaginary modulus: with mu = -m / (1 - m), 1 - mu = 1 / (1 - m) and v = u sqrt(1 - m),
        // sn = sd(v|mu) / sqrt(1 - m), cn = cd(v|mu), dn = nd(v|mu).
        DD one_minus_m = two_sum(1.0, -m);
        DD w = sqrt_dd(one_minus_m);
        double s = 0;
        double c = 0;
        double d = 0;
        jacobi_reduced(w * u, -m / one_minus_m.hi, DD{1.0, 0.0} / one_minus_m, s, c, d);
        sn = s / (d * w.hi);
        cn = c / d;
        dn = 1.0 / d;
        return;
    }
    if (m <= kLandenFloat64 && std::fabs(u) <= 1e6) {
        jacobi_landen(u, m, sn, cn, dn);
        return;
    }
    jacobi_reduced(DD{u, 0.0}, m, two_sum(1.0, -m), sn, cn, dn);
}

void carlson_rf(const double* x, const double* y, const double* z, double* r, std::int64_t n,
                DomainCount& count) {
    detail::batch<3>(
        kDomainCarlsonRf, [](double a, double b, double c) { return carlson_rf(a, b, c); },
        {x, y, z}, r, n, count);
}

void carlson_rd(const double* x, const double* y, const double* z, double* r, std::int64_t n,
                DomainCount& count) {
    detail::batch<3>(
        kDomainCarlsonRd, [](double a, double b, double c) { return carlson_rd(a, b, c); },
        {x, y, z}, r, n, count);
}

void carlson_rg(const double* x, const double* y, const double* z, double* r, std::int64_t n,
                DomainCount& count) {
    detail::batch<3>(
        kDomainCarlsonRg, [](double a, double b, double c) { return carlson_rg(a, b, c); },
        {x, y, z}, r, n, count);
}

void carlson_rj(const double* x, const double* y, const double* z, const double* p, double* r,
                std::int64_t n, DomainCount& count) {
    detail::batch<4>(
        kDomainCarlsonRj,
        [](double a, double b, double c, double d) { return carlson_rj(a, b, c, d); }, {x, y, z, p},
        r, n, count);
}

void elliptic_k(const double* m, double* y, std::int64_t n, DomainCount& count) {
    detail::batch<1>(kDomainEllipticK, [](double a) { return elliptic_k(a); }, {m}, y, n, count);
}

void elliptic_k(const double* m, const double* phi, double* y, std::int64_t n, DomainCount& count) {
    detail::batch<2>(
        kDomainEllipticKIncomplete, [](double a, double b) { return elliptic_f(b, a); }, {m, phi},
        y, n, count);
}

void elliptic_e(const double* m, double* y, std::int64_t n, DomainCount& count) {
    detail::batch<1>(kDomainEllipticE, [](double a) { return elliptic_e(a); }, {m}, y, n, count);
}

void elliptic_e(const double* m, const double* phi, double* y, std::int64_t n, DomainCount& count) {
    detail::batch<2>(
        kDomainEllipticEIncomplete, [](double a, double b) { return elliptic_e_incomplete(b, a); },
        {m, phi}, y, n, count);
}

void elliptic_pi(const double* characteristic, const double* m, double* y, std::int64_t n,
                 DomainCount& count) {
    detail::batch<2>(
        kDomainEllipticPi, [](double a, double b) { return elliptic_pi(a, b); },
        {characteristic, m}, y, n, count);
}

void elliptic_pi(const double* characteristic, const double* m, const double* phi, double* y,
                 std::int64_t n, DomainCount& count) {
    detail::batch<3>(
        kDomainEllipticPiIncomplete,
        [](double a, double b, double c) { return elliptic_pi_incomplete(a, c, b); },
        {characteristic, m, phi}, y, n, count);
}

void jacobi_elliptic(const double* u, const double* m, double* sn, double* cn, double* dn,
                     std::int64_t n, DomainCount& count) {
    detail::batch_multi<3, 2>(
        std::tie(kDomainJacobiEllipticSn, kDomainJacobiEllipticCn, kDomainJacobiEllipticDn),
        [](double a, double b) {
            std::array<double, 3> v{};
            jacobi_elliptic(a, b, v[0], v[1], v[2]);
            return v;
        },
        {u, m}, {sn, cn, dn}, n, count);
}

} // namespace pyst::special
