// SPDX-License-Identifier: MIT
/**
 * @file
 * Double-double trigonometric functions and the complex exponential and logarithm.
 */

#include "special/complex_dd.hpp"

#include <cmath>

#include "special/approx.hpp"
#include "special/kernels.hpp"

namespace pyst::special {

namespace {

/** sin r and cos r for |r| <= pi/4 by their Taylor series (error below 1e-33). */
void sincos_reduced(DD r, DD& s, DD& c) {
    DD r2 = r * r;
    DD ts = r;
    DD tc{1.0, 0.0};
    s = ts;
    c = tc;
    for (double n = 1; n < 30; ++n) {
        ts = -(ts * r2) / ((2 * n) * (2 * n + 1));
        tc = -(tc * r2) / ((2 * n - 1) * (2 * n));
        s = s + ts;
        c = c + tc;
        if (std::fabs(tc.hi) < 1e-34) {
            break;
        }
    }
}

/** Place the reduced pair in quadrant q (mod 4). */
void quadrant(double q, DD rs, DD rc, DD& s, DD& c) {
    auto k = static_cast<int>(std::fmod(std::fmod(q, 4.0) + 4.0, 4.0));
    switch (k) {
    case 0:
        s = rs;
        c = rc;
        break;
    case 1:
        s = rc;
        c = -rs;
        break;
    case 2:
        s = -rs;
        c = -rc;
        break;
    default:
        s = -rc;
        c = rs;
        break;
    }
}

} // namespace

void sincos_dd(DD t, DD& s, DD& c) {
    DD half_pi = kPiDd * 0.5;
    double k = std::nearbyint(t.hi / half_pi.hi);
    DD r = t - half_pi * k;
    // From |t| = 2^53 on, the rounding of t.hi / half_pi.hi can miss k by more than one: a second
    // step reduces the remainder, and its quadrant is added to that of k (k itself may be too large
    // for k + k2 to be exact).
    double q = k;
    if (std::fabs(r.hi) > 0.8) {
        double k2 = std::nearbyint(r.hi / half_pi.hi);
        r = r - half_pi * k2;
        q = std::fmod(k, 4.0) + k2;
    }
    DD rs{0.0, 0.0};
    DD rc{0.0, 0.0};
    sincos_reduced(r, rs, rc);
    quadrant(q, rs, rc, s, c);
}

void sincospi_dd(double x, DD& s, DD& c) {
    // x = k/2 + r with |r| <= 1/4, both exact.
    double k = std::nearbyint(2.0 * x);
    double r = std::fabs(x) >= 0x1p52 ? 0.0 : x - 0.5 * k;
    DD rs{0.0, 0.0};
    DD rc{0.0, 0.0};
    sincos_reduced(kPiDd * r, rs, rc);
    quadrant(std::fabs(k) >= 0x1p53 ? 0.0 : k, rs, rc, s, c);
}

DD atan2_dd(DD y, DD x) {
    double t = std::atan2(y.hi, x.hi);
    if (y.hi == 0 && x.hi == 0) {
        return {t, 0.0};
    }
    // One Newton step on y cos t - x sin t = 0.
    DD s{0.0, 0.0};
    DD c{0.0, 0.0};
    sincos_dd({t, 0.0}, s, c);
    DD f = y * c - x * s;
    DD g = x * c + y * s;
    return DD{t, 0.0} + f / g;
}

ComplexDd exp_split(ComplexDd z, int& e) {
    DD m = detail::exp_split(z.re, e);
    DD s{0.0, 0.0};
    DD c{0.0, 0.0};
    sincos_dd(z.im, s, c);
    return {m * c, m * s};
}

ComplexDd log_cdd(ComplexDd z) {
    int e = std::ilogb(std::fmax(std::fabs(z.re.hi), std::fabs(z.im.hi)));
    double down = std::ldexp(1.0, -e);
    DD re = z.re * down;
    DD im = z.im * down;
    // log |z| = log |z 2^-e| + e log 2.
    DD modulus = log_dd(re * re + im * im) * 0.5 + kLn2 * static_cast<double>(e);
    return {modulus, atan2_dd(z.im, z.re)};
}

} // namespace pyst::special
