// SPDX-License-Identifier: MIT
/**
 * @file
 * sin, cos, sinh, cosh and tanh of complex<double> in NEON lanes, two elements per register, from
 * the float64 kernels sincos_lanes and sinh_cosh_lanes of real_math.hpp; complex<float> takes the
 * same lanes on its parts widened to double and rounds each part of the result once.
 *
 * sin(x + iy) = sin x cosh y + i cos x sinh y, cos(x + iy) = cos x cosh y - i sin x sinh y,
 * sinh(x + iy) = sinh x cos y + i cosh x sin y and cosh(x + iy) = cosh x cos y + i sinh x sin y,
 * each part one product of two values within about 0.52 ulp. tanh is tanh_parts with sinh x and
 * cosh x from sinh_cosh_lanes in place of the platform's sinh and the square root of 1 + sinh^2.
 * Elements whose sine argument reaches kSinCosReduceLimit, whose hyperbolic argument exceeds
 * kSinhCoshLimit, or that have a non-finite part, keep the scalar functions (loops::HasRareCases);
 * the scalar form of the fast path runs the lanes on one element.
 */

#pragma once

#include <cmath>
#include <complex>
#include <cstdint>

#include <arm_neon.h>

#include "array/real_math.hpp"

namespace pyst::detail {

namespace complex_trig {

using F2 = float64x2_t;

/** The functions of this file. */
enum class Kind { Sin, Cos, Sinh, Cosh, Tanh };

/** Real and imaginary parts of two lanes. */
struct Lanes {
    F2 re;
    F2 im;
};

/** tanh_parts in lanes, with sinh x and cosh x from sinh_cosh_lanes. */
inline Lanes tanh_lanes(F2 x, F2 y) {
    const SinCos2 h = sinh_cosh_lanes(x);
    const SinCos2 t = sincos_lanes(y);
    const F2 s = h.sin;
    const F2 sh = vmulq_f64(s, s);
    const F2 sl = vfmaq_f64(vnegq_f64(sh), s, s);
    const F2 ch = vmulq_f64(t.cos, t.cos);
    const F2 cl = vfmaq_f64(vnegq_f64(ch), t.cos, t.cos);
    // The denominator s^2 + cos^2 y as dh + dl by an error-free sum (Knuth).
    const F2 dh = vaddq_f64(sh, ch);
    const F2 v = vsubq_f64(dh, sh);
    const F2 dl =
        vaddq_f64(vaddq_f64(vsubq_f64(sh, vsubq_f64(dh, v)), vsubq_f64(ch, v)), vaddq_f64(sl, cl));
    const F2 inverse = vdivq_f64(vdupq_n_f64(1.0), dh);
    const F2 rh = vmulq_f64(s, h.cos);
    const F2 rl = vfmaq_f64(vnegq_f64(rh), s, h.cos);
    const F2 ih = vmulq_f64(t.sin, t.cos);
    const F2 il = vfmaq_f64(vnegq_f64(ih), t.sin, t.cos);
    F2 re = vmulq_f64(rh, inverse);
    re = vfmaq_f64(re, vaddq_f64(vfmsq_f64(rh, re, dh), vfmsq_f64(rl, re, dl)), inverse);
    F2 im = vmulq_f64(ih, inverse);
    im = vfmaq_f64(im, vaddq_f64(vfmsq_f64(ih, im, dh), vfmsq_f64(il, im, dl)), inverse);
    return {re, im};
}

/** The function K of two elements x + iy on the fast path. */
template <Kind K>
Lanes lanes(F2 x, F2 y) {
    if constexpr (K == Kind::Tanh) {
        return tanh_lanes(x, y);
    } else if constexpr (K == Kind::Sin || K == Kind::Cos) {
        const SinCos2 t = sincos_lanes(x);
        const SinCos2 h = sinh_cosh_lanes(y);
        if constexpr (K == Kind::Sin) {
            return {vmulq_f64(t.sin, h.cos), vmulq_f64(t.cos, h.sin)};
        } else {
            return {vmulq_f64(t.cos, h.cos), vnegq_f64(vmulq_f64(t.sin, h.sin))};
        }
    } else {
        const SinCos2 h = sinh_cosh_lanes(x);
        const SinCos2 t = sincos_lanes(y);
        if constexpr (K == Kind::Sinh) {
            return {vmulq_f64(h.sin, t.cos), vmulq_f64(h.cos, t.sin)};
        } else {
            return {vmulq_f64(h.cos, t.cos), vmulq_f64(h.sin, t.sin)};
        }
    }
}

/** All ones in the lanes that need the scalar function: the argument limits or non-finite parts
 * (whose comparisons fail). */
template <Kind K>
uint64x2_t rare_lanes(F2 x, F2 y) {
    const bool trig_real = K == Kind::Sin || K == Kind::Cos;
    const F2 circular = trig_real ? x : y;
    const F2 hyperbolic = trig_real ? y : x;
    const uint64x2_t inside = vandq_u64(vcaltq_f64(circular, vdupq_n_f64(kSinCosReduceLimit)),
                                        vcaleq_f64(hyperbolic, vdupq_n_f64(kSinhCoshLimit)));
    return vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(inside)));
}

/** The fast path for one element (both lanes alike). */
template <Kind K>
std::complex<double> fast(std::complex<double> v) {
    const Lanes r = lanes<K>(vdupq_n_f64(v.real()), vdupq_n_f64(v.imag()));
    return {vgetq_lane_f64(r.re, 0), vgetq_lane_f64(r.im, 0)};
}

/** Whether one element needs the scalar function. */
template <Kind K>
bool rare(std::complex<double> v) {
    return vgetq_lane_u64(rare_lanes<K>(vdupq_n_f64(v.real()), vdupq_n_f64(v.imag())), 0) != 0;
}

/** out[i] = fast(x[i]) over n elements, two at a time; whether some element is rare. */
template <Kind K>
bool fast_block(const std::complex<double>* x, std::complex<double>* out, std::int64_t n) {
    const double* in = reinterpret_cast<const double*>(x);
    double* o = reinterpret_cast<double*>(out);
    uint64x2_t any = vdupq_n_u64(0);
    std::int64_t i = 0;
    for (; i + 2 <= n; i += 2) {
        const float64x2x2_t v = vld2q_f64(in + 2 * i);
        any = vorrq_u64(any, rare_lanes<K>(v.val[0], v.val[1]));
        const Lanes r = lanes<K>(v.val[0], v.val[1]);
        vst2q_f64(o + 2 * i, (float64x2x2_t{r.re, r.im}));
    }
    bool found = vmaxvq_u32(vreinterpretq_u32_u64(any)) != 0;
    for (; i < n; ++i) {
        out[i] = fast<K>(x[i]);
        found = found || rare<K>(x[i]);
    }
    return found;
}

/**
 * The function K of complex<float> elements on the fast path: the float64 lanes on the widened
 * parts, each rounded once to float.
 */
template <Kind K>
std::complex<float> fast_float(std::complex<float> v) {
    const std::complex<double> r =
        fast<K>({static_cast<double>(v.real()), static_cast<double>(v.imag())});
    return {static_cast<float>(r.real()), static_cast<float>(r.imag())};
}

/** Whether one complex<float> element needs the scalar function. */
template <Kind K>
bool rare_float(std::complex<float> v) {
    return rare<K>({static_cast<double>(v.real()), static_cast<double>(v.imag())});
}

/** out[i] = fast_float(x[i]) over n elements, two at a time; whether some element is rare. */
template <Kind K>
bool fast_block_float(const std::complex<float>* x, std::complex<float>* out, std::int64_t n) {
    const float* in = reinterpret_cast<const float*>(x);
    float* o = reinterpret_cast<float*>(out);
    uint64x2_t any = vdupq_n_u64(0);
    std::int64_t i = 0;
    for (; i + 2 <= n; i += 2) {
        const float32x2x2_t v = vld2_f32(in + 2 * i);
        const F2 re = vcvt_f64_f32(v.val[0]);
        const F2 im = vcvt_f64_f32(v.val[1]);
        any = vorrq_u64(any, rare_lanes<K>(re, im));
        const Lanes r = lanes<K>(re, im);
        vst2_f32(o + 2 * i, (float32x2x2_t{vcvt_f32_f64(r.re), vcvt_f32_f64(r.im)}));
    }
    bool found = vmaxvq_u32(vreinterpretq_u32_u64(any)) != 0;
    for (; i < n; ++i) {
        out[i] = fast_float<K>(x[i]);
        found = found || rare_float<K>(x[i]);
    }
    return found;
}

} // namespace complex_trig

} // namespace pyst::detail
