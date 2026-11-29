// SPDX-License-Identifier: MIT
/**
 * @file
 * Double-double arithmetic in the two lanes of NEON vectors, with the same operations as the
 * scalar forms of base/double_double.hpp, so that a kernel evaluates two independent arguments
 * at once with the scalar bits.
 */

#pragma once

#include <arm_neon.h>

namespace pyst {

/** `value` in both lanes. */
inline float64x2_t splat(double value) {
    return vdupq_n_f64(value);
}

/** A double-double in each lane. */
struct DDPair {
    float64x2_t hi;
    float64x2_t lo;
};

/** two_sum in both lanes: a + b exactly (Knuth). */
inline DDPair two_sum_pair(float64x2_t a, float64x2_t b) {
    float64x2_t s = vaddq_f64(a, b);
    float64x2_t v = vsubq_f64(s, a);
    return {s, vaddq_f64(vsubq_f64(a, vsubq_f64(s, v)), vsubq_f64(b, v))};
}

/** quick_two_sum in both lanes: a + b exactly when a = 0 or |a| >= |b| (Dekker). */
inline DDPair quick_two_sum_pair(float64x2_t a, float64x2_t b) {
    float64x2_t s = vaddq_f64(a, b);
    return {s, vsubq_f64(b, vsubq_f64(s, a))};
}

/** two_prod in both lanes: a b exactly (fused multiply-add). */
inline DDPair two_prod_pair(float64x2_t a, float64x2_t b) {
    float64x2_t p = vmulq_f64(a, b);
    return {p, vfmaq_f64(vnegq_f64(p), a, b)};
}

/** The product of the double-doubles of the lanes, as operator* of two DD. */
inline DDPair multiply_pair(DDPair a, DDPair b) {
    DDPair p = two_prod_pair(a.hi, b.hi);
    return quick_two_sum_pair(
        p.hi, vaddq_f64(p.lo, vaddq_f64(vmulq_f64(a.hi, b.lo), vmulq_f64(a.lo, b.hi))));
}

/** The double-doubles of the lanes times float64 values, as operator* of a DD and a double. */
inline DDPair multiply_pair(DDPair a, float64x2_t b) {
    DDPair p = two_prod_pair(a.hi, b);
    return quick_two_sum_pair(p.hi, vaddq_f64(p.lo, vmulq_f64(a.lo, b)));
}

} // namespace pyst
