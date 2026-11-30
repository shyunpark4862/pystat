// SPDX-License-Identifier: MIT
/**
 * @file
 * Loop tables of the arithmetic operators and of the real binary functions (atan2, hypot,
 * copysign, nextafter).
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include <arm_neon.h>

#include "array/complex_elementary.hpp"
#include "array/complex_power.hpp"
#include "array/elementwise_ops.hpp"
#include "array/real_lanes.hpp"

namespace pyst::detail {

namespace {

using real_lanes::F2;

/** Floor division with Python's rounding; the caller has excluded a zero divisor. */
template <class T>
T floor_div(T x, T y) {
    if constexpr (std::is_signed_v<T>) {
        if (x == std::numeric_limits<T>::min() && y == T(-1)) {
            return x; // the quotient wraps
        }
        T q = static_cast<T>(x / y);
        if ((x % y != 0) && ((x < 0) != (y < 0))) {
            q = static_cast<T>(q - 1);
        }
        return q;
    } else {
        return static_cast<T>(x / y);
    }
}

/** Remainder whose sign follows the divisor; the caller has excluded a zero divisor. */
template <class T>
T floor_mod(T x, T y) {
    if constexpr (std::is_signed_v<T>) {
        if (y == T(-1)) {
            return 0;
        }
        T r = static_cast<T>(x % y);
        if (r != 0 && ((r < 0) != (y < 0))) {
            r = static_cast<T>(r + y);
        }
        return r;
    } else {
        return static_cast<T>(x % y);
    }
}

template <class T>
T int_pow(T base, T exponent) {
    T result = 1;
    using U = std::make_unsigned_t<T>;
    U e = static_cast<U>(exponent);
    while (e != 0) {
        if ((e & 1U) != 0) {
            result = wrap_mul(result, base);
        }
        base = wrap_mul(base, base);
        e = static_cast<U>(e >> 1U);
    }
    return result;
}

// Floating-point floor division and remainder with Python's rules (sign of the divisor), and
// IEEE results instead of errors for a zero divisor.
template <class T>
T float_mod(T x, T y) {
    if (y == T(0)) {
        return std::numeric_limits<T>::quiet_NaN();
    }
    T m = std::fmod(x, y);
    if (m != T(0)) {
        if ((y < T(0)) != (m < T(0))) {
            m += y;
        }
    } else {
        m = std::copysign(T(0), y);
    }
    return m;
}

template <class T>
T float_floor_div(T x, T y) {
    if (y == T(0)) {
        return x / y;
    }
    T m = std::fmod(x, y);
    T d = (x - m) / y;
    if (m != T(0) && ((y < T(0)) != (m < T(0)))) {
        d -= T(1);
    }
    if (d != T(0)) {
        T f = std::floor(d);
        if (d - f > T(0.5)) {
            f += T(1);
        }
        return f;
    }
    return std::copysign(T(0), x / y);
}

struct Add {
    template <class T>
    T operator()(T x, T y) const {
        if constexpr (is_int_v<T>) {
            return wrap_add(x, y);
        } else {
            return x + y;
        }
    }
};

struct Subtract {
    template <class T>
    T operator()(T x, T y) const {
        if constexpr (is_int_v<T>) {
            return wrap_sub(x, y);
        } else {
            return x - y;
        }
    }
};

/**
 * (a + ib)(c + id) = (ac - bd) + i(ad + bc), each part with one fused multiply-add, so that it is
 * within one ulp of the product's modulus. When both parts are nan, the product of C99 Annex G
 * (which recovers infinities) replaces it.
 */
template <class P>
std::complex<P> complex_multiply(std::complex<P> x, std::complex<P> y) {
    const P a = x.real(), b = x.imag(), c = y.real(), d = y.imag();
    const P re = std::fma(a, c, -(b * d));
    const P im = std::fma(a, d, b * c);
    if (std::isnan(re) && std::isnan(im)) [[unlikely]] {
        return x * y;
    }
    return {re, im};
}

/**
 * complex_multiply over n elements (steps of 0 or 1 element): chunks of products without
 * branches, which the compiler vectorizes, then the Annex G product where both parts are nan.
 */
template <class P>
void complex_multiply_block(const std::complex<P>* a, std::int64_t a_step, const std::complex<P>* b,
                            std::int64_t b_step, std::complex<P>* out, std::int64_t n) {
    constexpr std::int64_t kChunk = 256;
    P local[2 * kChunk];
    // Products go straight to `out` unless it is an operand, whose elements the Annex G pass
    // may still need; then they go through a chunk on the stack.
    const bool aliased = static_cast<const void*>(out) == static_cast<const void*>(a) ||
                         static_cast<const void*>(out) == static_cast<const void*>(b);
    auto run = [&]<int A, int B>(std::int64_t start, std::int64_t m) {
        const P* x = reinterpret_cast<const P*>(a + start * A);
        const P* y = reinterpret_cast<const P*>(b + start * B);
        P* buffer = aliased ? local : reinterpret_cast<P*>(out + start);
        int nans = 0;
        std::int64_t i = 0;
        // NEON: parts deinterleaved by the two-register loads and the same fused operations per
        // lane. The running maximum is nan once some part is nan (NEON's maximum propagates
        // nan); the Annex G pass then tests each element.
        if constexpr (std::is_same_v<P, double>) {
            float64x2_t seen = vdupq_n_f64(0.0);
            for (; i + 2 <= m; i += 2) {
                const float64x2x2_t u =
                    A ? vld2q_f64(x + 2 * i) : float64x2x2_t{vdupq_n_f64(x[0]), vdupq_n_f64(x[1])};
                const float64x2x2_t v =
                    B ? vld2q_f64(y + 2 * i) : float64x2x2_t{vdupq_n_f64(y[0]), vdupq_n_f64(y[1])};
                float64x2x2_t r;
                r.val[0] = vfmaq_f64(vnegq_f64(vmulq_f64(u.val[1], v.val[1])), u.val[0], v.val[0]);
                r.val[1] = vfmaq_f64(vmulq_f64(u.val[1], v.val[0]), u.val[0], v.val[1]);
                vst2q_f64(buffer + 2 * i, r);
                seen = vmaxq_f64(seen, vmaxq_f64(r.val[0], r.val[1]));
            }
            nans += std::isnan(vmaxvq_f64(seen)) ? 1 : 0;
        } else {
            float32x4_t seen = vdupq_n_f32(0.0F);
            for (; i + 4 <= m; i += 4) {
                const float32x4x2_t u =
                    A ? vld2q_f32(x + 2 * i) : float32x4x2_t{vdupq_n_f32(x[0]), vdupq_n_f32(x[1])};
                const float32x4x2_t v =
                    B ? vld2q_f32(y + 2 * i) : float32x4x2_t{vdupq_n_f32(y[0]), vdupq_n_f32(y[1])};
                float32x4x2_t r;
                r.val[0] = vfmaq_f32(vnegq_f32(vmulq_f32(u.val[1], v.val[1])), u.val[0], v.val[0]);
                r.val[1] = vfmaq_f32(vmulq_f32(u.val[1], v.val[0]), u.val[0], v.val[1]);
                vst2q_f32(buffer + 2 * i, r);
                seen = vmaxq_f32(seen, vmaxq_f32(r.val[0], r.val[1]));
            }
            nans += std::isnan(vmaxvq_f32(seen)) ? 1 : 0;
        }
        for (; i < m; ++i) {
            const P xr = x[2 * i * A], xi = x[2 * i * A + 1];
            const P yr = y[2 * i * B], yi = y[2 * i * B + 1];
            const P re = std::fma(xr, yr, -(xi * yi));
            const P im = std::fma(xr, yi, xi * yr);
            buffer[2 * i] = re;
            buffer[2 * i + 1] = im;
            nans += static_cast<int>(re != re) & static_cast<int>(im != im);
        }
        if (nans != 0) {
            for (std::int64_t j = 0; j < m; ++j) {
                if (std::isnan(buffer[2 * j]) && std::isnan(buffer[2 * j + 1])) {
                    const std::complex<P> r = a[(start + j) * A] * b[(start + j) * B];
                    buffer[2 * j] = r.real();
                    buffer[2 * j + 1] = r.imag();
                }
            }
        }
        if (aliased) {
            std::memcpy(out + start, buffer, static_cast<std::size_t>(m) * sizeof(std::complex<P>));
        }
    };
    loops::for_block_steps(a_step, b_step, n, kChunk, run);
}

struct Multiply {
    template <class T>
    T operator()(T x, T y) const {
        if constexpr (is_int_v<T>) {
            return wrap_mul(x, y);
        } else if constexpr (is_complex_v<T>) {
            return complex_multiply(x, y);
        } else {
            return x * y;
        }
    }

    template <class T>
        requires is_complex_v<T>
    void block(const T* a, std::int64_t a_step, const T* b, std::int64_t b_step, T* out,
               std::int64_t n) const {
        complex_multiply_block(a, a_step, b, b_step, out, n);
    }
};

struct TrueDivide {
    template <class T>
    T operator()(T x, T y) const {
        if constexpr (is_complex_v<T>) {
            return complex_divide(x, y);
        } else {
            return x / y;
        }
    }

    void block(const std::complex<double>* a, std::int64_t a_step, const std::complex<double>* b,
               std::int64_t b_step, std::complex<double>* out, std::int64_t n) const {
        complex_divide_block(a, a_step, b, b_step, out, n);
    }
};

/**
 * Floor quotients (Remainder false) or floor remainders of int32 and int64 over n elements, with
 * steps of 0 or 1 element and nonzero divisors, by float64 division, which has a vector form
 * where integer division has none. For |x| < 2^52 both operands convert exactly, and the rounding
 * of x / y moves it by less than |x / y| 2^-53 < 1 / (2 |y|), while a quotient that is not an
 * integer lies at least 1 / |y| from every integer: floor of the rounded quotient is the floor
 * quotient. The remainder is x - q y in wrapping arithmetic. Elements of int64 blocks with a
 * larger |x| take floor_div and floor_mod. Both give the values of floor_div and floor_mod,
 * including the wrapped quotient of the most negative value by -1.
 */
template <bool Modulo, class T>
void floor_division_block(const T* a, std::int64_t a_step, const T* b, std::int64_t b_step, T* out,
                          std::int64_t n) {
    constexpr std::int64_t kChunk = 256;
    constexpr std::int64_t kExact = std::int64_t{1} << 52;
    auto run = [&]<int A, int B>(std::int64_t start, std::int64_t m) {
        const T* x = a + start * A;
        const T* y = b + start * B;
        T* r = out + start;
        if constexpr (std::is_same_v<T, std::int64_t>) {
            bool small = true;
            for (std::int64_t i = 0; i < m; ++i) {
                small &= x[i * A] > -kExact && x[i * A] < kExact;
            }
            if (!small) {
                for (std::int64_t i = 0; i < m; ++i) {
                    r[i] = Modulo ? floor_mod(x[i * A], y[i * B]) : floor_div(x[i * A], y[i * B]);
                }
                return;
            }
        }
        for (std::int64_t i = 0; i < m; ++i) {
            const T xi = x[i * A], yi = y[i * B];
            const auto q = static_cast<std::int64_t>(
                std::floor(static_cast<double>(xi) / static_cast<double>(yi)));
            if constexpr (Modulo) {
                r[i] =
                    static_cast<T>(static_cast<std::uint64_t>(xi) -
                                   static_cast<std::uint64_t>(q) * static_cast<std::uint64_t>(yi));
            } else {
                r[i] = static_cast<T>(q);
            }
        }
    };
    loops::for_block_steps(a_step, b_step, n, kChunk, run);
}

/**
 * Floor quotients (Remainder false) or floor remainders of float32 and float64 over n elements,
 * with the values of float_floor_div and float_mod, without their fmod. With f = floor(x / y),
 * rounded, the floor quotient is f or f - 1, the latter when x / y lies just below the integer it
 * rounded up to; r = fma(-f, y, x) has the sign of x - f y exactly, which tells the two apart,
 * and is that difference rounded once, so r or r + y is the floor remainder rounded once, as
 * fmod (exact) plus y is. Quotients of 2^(digits - 1) or more, infinities, nan and a zero divisor
 * send their chunk to the scalar functions.
 */
template <bool Modulo, class T>
void float_floor_division_block(const T* a, std::int64_t a_step, const T* b, std::int64_t b_step,
                                T* out, std::int64_t n) {
    constexpr std::int64_t kChunk = 256;
    constexpr T kLarge = T(1) / std::numeric_limits<T>::epsilon() / T(2);
    auto run = [&]<int A, int B>(std::int64_t start, std::int64_t m) {
        const T* x = a + start * A;
        const T* y = b + start * B;
        // Results go through a buffer when out is an operand, which the scalar path reads again.
        std::array<T, kChunk> buffer;
        T* o = out + start;
        const bool aliased = o == x || o == y;
        T* r = aliased ? buffer.data() : o;
        bool usual = true;
        for (std::int64_t i = 0; i < m; ++i) {
            const T xi = x[i * A], yi = y[i * B];
            const T q = xi / yi;
            usual &= std::abs(q) < kLarge && yi != T(0);
            const T f = std::floor(q);
            const T rem = std::fma(-f, yi, xi);
            const bool down = rem != T(0) && (std::signbit(rem) != std::signbit(yi));
            if constexpr (Modulo) {
                const T mod = down ? rem + yi : rem;
                r[i] = mod == T(0) ? std::copysign(T(0), yi) : mod;
            } else {
                const T d = down ? f - T(1) : f;
                r[i] = d == T(0) ? std::copysign(T(0), q) : d;
            }
        }
        if (!usual) {
            for (std::int64_t i = 0; i < m; ++i) {
                o[i] = Modulo ? float_mod(x[i * A], y[i * B]) : float_floor_div(x[i * A], y[i * B]);
            }
        } else if (aliased) {
            std::copy_n(buffer.data(), m, o);
        }
    };
    loops::for_block_steps(a_step, b_step, n, kChunk, run);
}

template <class T>
concept DivisionWord = std::is_same_v<T, std::int32_t> || std::is_same_v<T, std::int64_t>;

template <class T>
concept FloatDivisionWord = std::is_same_v<T, float> || std::is_same_v<T, double>;

struct FloorDivide {
    template <class T>
    T operator()(T x, T y) const {
        if constexpr (is_int_v<T>) {
            return floor_div(x, y);
        } else {
            return float_floor_div(x, y);
        }
    }

    template <DivisionWord T>
    void block(const T* a, std::int64_t a_step, const T* b, std::int64_t b_step, T* out,
               std::int64_t n) const {
        floor_division_block<false>(a, a_step, b, b_step, out, n);
    }

    template <FloatDivisionWord T>
    void block(const T* a, std::int64_t a_step, const T* b, std::int64_t b_step, T* out,
               std::int64_t n) const {
        float_floor_division_block<false>(a, a_step, b, b_step, out, n);
    }
};

struct Remainder {
    template <class T>
    T operator()(T x, T y) const {
        if constexpr (is_int_v<T>) {
            return floor_mod(x, y);
        } else {
            return float_mod(x, y);
        }
    }

    template <DivisionWord T>
    void block(const T* a, std::int64_t a_step, const T* b, std::int64_t b_step, T* out,
               std::int64_t n) const {
        floor_division_block<true>(a, a_step, b, b_step, out, n);
    }

    template <FloatDivisionWord T>
    void block(const T* a, std::int64_t a_step, const T* b, std::int64_t b_step, T* out,
               std::int64_t n) const {
        float_floor_division_block<true>(a, a_step, b, b_step, out, n);
    }
};

struct Power {
    template <class T>
    T operator()(T x, T y) const {
        if constexpr (is_int_v<T>) {
            return int_pow(x, y);
        } else if constexpr (std::is_same_v<T, std::complex<float>>) {
            return complex_power::power_float(x, y);
        } else if constexpr (std::is_same_v<T, std::complex<double>>) {
            return complex_power::power(x, y);
        } else if constexpr (std::is_same_v<T, double>) {
            return real_lanes::binary_one(x, y, kernel, rare);
        } else {
            return std::pow(x, y);
        }
    }

    // float64 in NEON lanes (real_lanes::power); its special values go to the platform library.
    static constexpr auto kernel = [](F2 x, F2 y, F2& r) {
        return real_lanes::power(x, y, r);
    };
    static constexpr auto rare = [](double x, double y) {
        return std::pow(x, y);
    };

    void block(const double* a, std::int64_t a_step, const double* b, std::int64_t b_step,
               double* out, std::int64_t n) const {
        real_lanes::binary_block(a, a_step, b, b_step, out, n, kernel, rare);
    }

    /** The complex dtypes evaluate two elements at a time (complex_power::power_block). */
    template <class T>
        requires is_complex_v<T>
    void block(const T* a, std::int64_t a_step, const T* b, std::int64_t b_step, T* out,
               std::int64_t n) const {
        complex_power::power_block(a, a_step, b, b_step, out, n);
    }
};

struct Atan2 {
    template <class T>
    T operator()(T x, T y) const {
        return std::atan2(x, y);
    }
};

struct Hypot {
    template <class T>
    T operator()(T x, T y) const {
        return std::hypot(x, y);
    }
};

struct CopySign {
    template <class T>
    T operator()(T x, T y) const {
        return std::copysign(x, y);
    }
};

struct NextAfter {
    template <class T>
    T operator()(T x, T y) const {
        return std::nextafter(x, y);
    }
};

// Costs are work per element in units of one addition (iterate.hpp), measured roughly on the
// target machine; they only set block sizes and the serial threshold.

template <class C>
const BinaryLoop* arithmetic_for(Binary op) {
    if constexpr (is_complex_v<C>) {
        switch (op) {
        case Binary::Add:
            return &kBinaryLoop<C, C, Add, 1>;
        case Binary::Subtract:
            return &kBinaryLoop<C, C, Subtract, 1>;
        case Binary::Multiply:
            return &kBinaryLoop<C, C, Multiply, 2>;
        case Binary::TrueDivide:
            return &kBinaryLoop<C, C, TrueDivide, 32>;
        case Binary::Power:
            return &kBinaryLoop<C, C, Power, 128>;
        default:
            return nullptr;
        }
    } else if constexpr (std::is_floating_point_v<C>) {
        switch (op) {
        case Binary::Add:
            return &kBinaryLoop<C, C, Add, 1>;
        case Binary::Subtract:
            return &kBinaryLoop<C, C, Subtract, 1>;
        case Binary::Multiply:
            return &kBinaryLoop<C, C, Multiply, 1>;
        case Binary::TrueDivide:
            return &kBinaryLoop<C, C, TrueDivide, 1>;
        case Binary::FloorDivide:
            return &kBinaryLoop<C, C, FloorDivide, 32>;
        case Binary::Remainder:
            return &kBinaryLoop<C, C, Remainder, 32>;
        case Binary::Power:
            return &kBinaryLoop<C, C, Power, 32>;
        default:
            return nullptr;
        }
    } else if constexpr (is_int_v<C>) {
        switch (op) {
        case Binary::Add:
            return &kBinaryLoop<C, C, Add, 1>;
        case Binary::Subtract:
            return &kBinaryLoop<C, C, Subtract, 1>;
        case Binary::Multiply:
            return &kBinaryLoop<C, C, Multiply, 1>;
        case Binary::FloorDivide:
            return &kBinaryLoop<C, C, FloorDivide, 4>;
        case Binary::Remainder:
            return &kBinaryLoop<C, C, Remainder, 4>;
        case Binary::Power:
            return &kBinaryLoop<C, C, Power, 8>;
        default:
            return nullptr;
        }
    } else {
        return nullptr;
    }
}

template <class C>
const BinaryLoop* function_for(Binary op) {
    if constexpr (std::is_floating_point_v<C>) {
        switch (op) {
        case Binary::Atan2:
            return &kBinaryLoop<C, C, Atan2, 64>;
        case Binary::Hypot:
            return &kBinaryLoop<C, C, Hypot, 8>;
        case Binary::CopySign:
            return &kBinaryLoop<C, C, CopySign, 1>;
        case Binary::NextAfter:
            return &kBinaryLoop<C, C, NextAfter, 32>;
        default:
            return nullptr;
        }
    } else {
        return nullptr;
    }
}

} // namespace

const BinaryLoop* arithmetic_loop(Binary op, DType compute) {
    return visit_numeric(compute, [&]<class C>() { return arithmetic_for<C>(op); });
}

const BinaryLoop* function_loop(Binary op, DType compute) {
    return visit_numeric(compute, [&]<class C>() { return function_for<C>(op); });
}

} // namespace pyst::detail
