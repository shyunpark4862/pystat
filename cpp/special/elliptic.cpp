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
#include "special/special.hpp"

namespace pyst::special {

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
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

/**
 * R_J for p > 0 by duplication in double-double, with the terms R_C(alpha_m, beta_m),
 * alpha = (p (sqrt x + sqrt y + sqrt z) + sqrt(x y z))^2 and beta = p (p + lambda)^2: two
 * positive arguments, where the form R_C(1, 1 + e) would cancel in 1 + e when p is small against
 * x, y, z. Double-double keeps the many steps needed for very unequal arguments from
 * accumulating roundings.
 */
double rj_positive(double x0, double y0, double z0, double p0) {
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
    for (int m = 0; m < 300 && power * q >= std::fabs(a.hi); ++m) {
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
        if (std::fabs(c.hi) <= 1e-33 * a.hi) {
            break;
        }
        DD next = (a + b) * 0.5;
        b = sqrt_dd(a * b);
        a = next;
        weight *= 2.0;
        sum = sum + c * c * weight;
    }
    k = kPiDd / (a.hi * 2.0) - kPiDd * (a.lo / (2.0 * a.hi * a.hi));
    e = k * (DD{1.0, 0.0} - sum);
}

DD complete_k_dd(double m) {
    DD k{0.0, 0.0};
    DD e{0.0, 0.0};
    complete_ke_dd(m, k, e);
    return k;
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
void jacobi_ascending(double u, double kp, double& sn, double& cn, double& dn) {
    std::array<double, 8> steps{};
    int n = 0;
    // The argument w = u / prod (1 + k2') in double-double: dn and cn change relatively by
    // about w times the relative change of w, so a rounded w would cost several ULP.
    DD w{u, 0.0};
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
    DD value = two_prod(q - mid, rj_positive(lo, mid, hi, q)) - rf_dd(lo, mid, hi) * 3.0 +
               two_prod(3.0 * std::sqrt(mid), rc(lo * hi, p * q));
    return to_double(value / (mid - p));
}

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
    if (m < -1e30) {
        // AGM(1, sqrt(1 - m)) would overflow its square; K(m) = R_F(0, 1 - m, 1).
        return carlson_rf(0.0, 1.0 - m, 1.0);
    }
    return to_double(complete_k_dd(m));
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
    if (m < -1e30) {
        return 2.0 * carlson_rg(0.0, 1.0 - m, 1.0);
    }
    DD k{0.0, 0.0};
    DD e{0.0, 0.0};
    complete_ke_dd(m, k, e);
    return to_double(e);
}

double elliptic_pi(double n, double m) {
    if (std::isnan(n) || std::isnan(m) || m > 1 || n == 1) {
        return n == 1 && !(m > 1) ? kInf : kNan;
    }
    double y = to_double(two_sum(1.0, -m));
    if (n < 0 && (m >= 0 || 3.0 * n < 4.0 * m)) {
        // R_F(0, y, 1) + (n / 3) R_J(0, y, 1, 1 - n) cancels as n falls below -1. Carlson's
        // transformation of R_J (DLMF 19.21.12) with the distinguished argument 1, p = 1 - n and
        // q = 1 - m / n, (p - 1)(q - 1) = m, turns it into
        // Pi(n | m) = -m / (3 n) R_J(0, y, 1, q) + R_C(0, p q), R_C(0, w) = pi / (2 sqrt(w)),
        // two positive terms for m >= 0. For m < 0 the first term is negative and grows as q
        // approaches 0, so the form is used while q > 1/4 (n < 4 m / 3), where it is the more
        // accurate of the two.
        double q = 1.0 - m / n;
        return -m / (3.0 * n) * carlson_rj(0.0, y, 1.0, q) +
               0.5 * kPiDd.hi / std::sqrt((1.0 - n) * q);
    }
    return carlson_rf(0.0, y, 1.0) + n / 3.0 * carlson_rj(0.0, y, 1.0, 1.0 - n);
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
    return k == 0 ? value : value + 2.0 * k * elliptic_k(m);
}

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
    double value = s * carlson_rf(c * c, y, 1.0) - m * s * s * s * carlson_rd(c * c, y, 1.0) / 3.0;
    if (s == 0) {
        value = r;
    }
    return k == 0 ? value : value + 2.0 * k * elliptic_e(m);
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
    if (m > 1) {
        // Reciprocal modulus: sn(u|m) = sn(u sqrt(m) | 1/m) / sqrt(m), cn = dn(..), dn = cn(..).
        double k = std::sqrt(m);
        double s = 0;
        double c = 0;
        double d = 0;
        jacobi_elliptic(u * k, 1.0 / m, s, c, d);
        sn = s / k;
        cn = d;
        dn = c;
        return;
    }
    if (m < 0) {
        // Imaginary modulus: with mu = -m / (1 - m) and v = u sqrt(1 - m),
        // sn = sd(v|mu) / sqrt(1 - m), cn = cd(v|mu), dn = nd(v|mu).
        double w = std::sqrt(1.0 - m);
        double s = 0;
        double c = 0;
        double d = 0;
        jacobi_elliptic(u * w, -m / (1.0 - m), s, c, d);
        sn = s / (d * w);
        cn = c / d;
        dn = 1.0 / d;
        return;
    }
    // Reduce u modulo 2K, with K in double-double: sn(u + 2K) = -sn(u), cn(u + 2K) = -cn(u),
    // dn(u + 2K) = dn(u), so that the Landen scheme sees |r| <= K.
    DD two_k = complete_k_dd(m) * 2.0;
    double halves = std::nearbyint(u / two_k.hi);
    double r = u;
    if (halves != 0) {
        r = to_double((DD{u, 0.0} - two_prod(halves, two_k.hi)) - halves * two_k.lo);
    }
    if (m > 0.5) {
        // The asin steps of the descending scheme lose accuracy as m grows and become
        // ill-conditioned near 1; the ascending transformation is also the faster one here.
        jacobi_ascending(r, std::sqrt(to_double(two_sum(1.0, -m))), sn, cn, dn);
    } else {
        jacobi_unit(r, m, sn, cn, dn);
    }
    if (std::fmod(halves, 2.0) != 0) {
        sn = -sn;
        cn = -cn;
    }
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
    std::int64_t outside = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        double a = u[i];
        double b = m[i];
        double s = 0;
        double c = 0;
        double d = 0;
        jacobi_elliptic(a, b, s, c, d);
        sn[i] = s;
        cn[i] = c;
        dn[i] = d;
        outside += counts_outside(kDomainJacobiEllipticSn, {a, b}, s) ||
                           counts_outside(kDomainJacobiEllipticCn, {a, b}, c) ||
                           counts_outside(kDomainJacobiEllipticDn, {a, b}, d)
                       ? 1
                       : 0;
    }
    count.outside += outside;
}

} // namespace pyst::special
