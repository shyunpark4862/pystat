// SPDX-License-Identifier: MIT
/**
 * @file
 * The complex exponential and logarithm with double-double parts.
 */

#include "special/complex_dd.hpp"

#include <cmath>

#include "special/approx.hpp"
#include "special/kernels.hpp"

namespace pyst::special {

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
