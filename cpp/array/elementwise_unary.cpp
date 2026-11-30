// SPDX-License-Identifier: MIT
/**
 * @file
 * Loop tables of the unary operations on bool, integer and real dtypes.
 */

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#include <arm_neon.h>

#include "array/elementwise_ops.hpp"
#include "array/real_lanes.hpp"
#include "array/real_math.hpp"

namespace pyst::detail {

namespace {

struct Identity {
    template <class T>
    T operator()(T v) const {
        return v;
    }
};

struct Zero {
    template <class T>
    T operator()(T) const {
        return T(0);
    }
};

template <bool Value>
struct Constant {
    template <class T>
    bool operator()(T) const {
        return Value;
    }
};

struct Negative {
    template <class T>
    T operator()(T v) const {
        if constexpr (is_int_v<T>) {
            return wrap_sub(T(0), v);
        } else {
            return -v;
        }
    }
};

struct Absolute {
    template <class T>
    T operator()(T v) const {
        if constexpr (std::is_floating_point_v<T>) {
            return std::fabs(v);
        } else if constexpr (std::is_signed_v<T>) {
            return v < 0 ? wrap_sub(T(0), v) : v;
        } else {
            return v;
        }
    }
};

struct Invert {
    template <class T>
    T operator()(T v) const {
        if constexpr (std::is_same_v<T, bool>) {
            return !v;
        } else {
            return static_cast<T>(~v);
        }
    }
};

struct Sign {
    template <class T>
    T operator()(T v) const {
        if constexpr (std::is_floating_point_v<T>) {
            return std::isnan(v) ? v : (v > T(0) ? T(1) : (v < T(0) ? T(-1) : v));
        } else {
            return static_cast<T>((v > 0) - (v < 0));
        }
    }
};

struct Angle {
    template <class T>
    T operator()(T v) const {
        return std::atan2(T(0), v);
    }
};

/** The kinds of float64 classification that classify_block computes. */
enum class Kind { Nan, Inf, Finite };

/**
 * out[i] = whether x[i] is nan, infinite or finite, sixteen float64 at a time: one comparison
 * per two lanes (of the magnitude, for infinite and finite), and the masks narrowed to one byte
 * per element by taking their low halves.
 */
template <Kind K>
void classify_block(const double* x, bool* out, std::int64_t n) {
    const float64x2_t inf = vdupq_n_f64(std::numeric_limits<double>::infinity());
    // All ones where the element is (Inf, Finite) or is not (Nan) of the kind.
    auto mask = [&](std::int64_t at) {
        const float64x2_t v = vld1q_f64(x + at);
        if constexpr (K == Kind::Nan) {
            return vreinterpretq_u32_u64(vceqq_f64(v, v));
        } else if constexpr (K == Kind::Inf) {
            return vreinterpretq_u32_u64(vcageq_f64(v, inf));
        } else {
            return vreinterpretq_u32_u64(vcaltq_f64(v, inf));
        }
    };
    auto halves = [](uint32x4_t a, uint32x4_t b) {
        return vreinterpretq_u16_u32(vuzp1q_u32(a, b));
    };
    const uint8x16_t one = vdupq_n_u8(1);
    std::int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const uint16x8_t q0 = halves(mask(i), mask(i + 2)), q1 = halves(mask(i + 4), mask(i + 6));
        const uint16x8_t q2 = halves(mask(i + 8), mask(i + 10));
        const uint16x8_t q3 = halves(mask(i + 12), mask(i + 14));
        const uint8x16_t b0 = vreinterpretq_u8_u16(vuzp1q_u16(q0, q1));
        const uint8x16_t b1 = vreinterpretq_u8_u16(vuzp1q_u16(q2, q3));
        const uint8x16_t bytes = vuzp1q_u8(b0, b1);
        const uint8x16_t r = K == Kind::Nan ? vbicq_u8(one, bytes) : vandq_u8(bytes, one);
        vst1q_u8(reinterpret_cast<std::uint8_t*>(out + i), r);
    }
    for (; i < n; ++i) {
        out[i] = K == Kind::Nan   ? std::isnan(x[i])
                 : K == Kind::Inf ? std::isinf(x[i])
                                  : std::isfinite(x[i]);
    }
}

struct IsNan {
    template <class T>
    bool operator()(T v) const {
        return std::isnan(v);
    }
    void block(const double* x, bool* out, std::int64_t n) const {
        classify_block<Kind::Nan>(x, out, n);
    }
};

struct IsInf {
    template <class T>
    bool operator()(T v) const {
        return std::isinf(v);
    }
    void block(const double* x, bool* out, std::int64_t n) const {
        classify_block<Kind::Inf>(x, out, n);
    }
};

struct IsFinite {
    template <class T>
    bool operator()(T v) const {
        return std::isfinite(v);
    }
    void block(const double* x, bool* out, std::int64_t n) const {
        classify_block<Kind::Finite>(x, out, n);
    }
};

struct BitCount {
    template <class T>
    T operator()(T v) const {
        return static_cast<T>(std::popcount(static_cast<std::make_unsigned_t<T>>(v)));
    }
};

// The functions of <cmath>, one functor each so that every call resolves to the overload of T.
#define PYST_CMATH_FUNCTOR(Name, fn)                                                               \
    struct Name {                                                                                  \
        template <class T>                                                                         \
        T operator()(T v) const {                                                                  \
            return std::fn(v);                                                                     \
        }                                                                                          \
    }

PYST_CMATH_FUNCTOR(Exp, exp);
PYST_CMATH_FUNCTOR(Expm1, expm1);
PYST_CMATH_FUNCTOR(Log, log);
PYST_CMATH_FUNCTOR(Log1p, log1p);
PYST_CMATH_FUNCTOR(Log2, log2);
PYST_CMATH_FUNCTOR(Log10, log10);
PYST_CMATH_FUNCTOR(Sqrt, sqrt);
PYST_CMATH_FUNCTOR(Cbrt, cbrt);
PYST_CMATH_FUNCTOR(Sin, sin);
PYST_CMATH_FUNCTOR(Cos, cos);
PYST_CMATH_FUNCTOR(Asin, asin);
PYST_CMATH_FUNCTOR(Acos, acos);
PYST_CMATH_FUNCTOR(Atan, atan);
PYST_CMATH_FUNCTOR(Sinh, sinh);
PYST_CMATH_FUNCTOR(Cosh, cosh);
PYST_CMATH_FUNCTOR(Tan, tan);
PYST_CMATH_FUNCTOR(Acosh, acosh);
PYST_CMATH_FUNCTOR(Floor, floor);
PYST_CMATH_FUNCTOR(Ceil, ceil);
PYST_CMATH_FUNCTOR(Trunc, trunc);
PYST_CMATH_FUNCTOR(Rint, nearbyint);

#undef PYST_CMATH_FUNCTOR

// The platform tan reaches 3 ulp for float64 (contracts/array.toml), so float64 has its own
// kernel, whose large arguments stay out of the vectorized loop (loops::HasRareCases); the
// float32 version of the platform is within one ulp.
struct TanF64 {
    double operator()(double v) const { return tan_f64(v); }
    double fast(double v) const { return tan_f64_reduced(v); }
    bool rare(double v) const { return tan_f64_is_large(v); }
    double slow(double v) const { return tan_f64_large(v); }
};

// asinh and atanh of float64 in NEON lanes (real_lanes), with the platform library for the lanes
// the kernels leave and for float32.
constexpr auto asinh_lanes = [](real_lanes::F2 x, real_lanes::F2& r) {
    return real_lanes::asinh(x, r);
};
constexpr auto atanh_lanes = [](real_lanes::F2 x, real_lanes::F2& r) {
    return real_lanes::atanh(x, r);
};
constexpr auto asinh_library = [](double v) {
    return std::asinh(v);
};
constexpr auto atanh_library = [](double v) {
    return std::atanh(v);
};

struct Asinh {
    template <class T>
    T operator()(T v) const {
        if constexpr (std::is_same_v<T, double>) {
            return real_lanes::unary_one(v, asinh_lanes, asinh_library);
        } else {
            return std::asinh(v);
        }
    }
    void block(const double* x, double* out, std::int64_t n) const {
        real_lanes::unary_block(x, out, n, asinh_lanes, asinh_library);
    }
};

struct Atanh {
    template <class T>
    T operator()(T v) const {
        if constexpr (std::is_same_v<T, double>) {
            return real_lanes::unary_one(v, atanh_lanes, atanh_library);
        } else {
            return std::atanh(v);
        }
    }
    void block(const double* x, double* out, std::int64_t n) const {
        real_lanes::unary_block(x, out, n, atanh_lanes, atanh_library);
    }
};

// Costs are work per element in units of one addition (iterate.hpp).
constexpr std::int32_t kCheap = 1;
constexpr std::int32_t kLibm = 16;
// float32 functions evaluate four lanes per vector, at about half the cost of float64 ones.
template <class C>
constexpr std::int32_t kLibmOf = std::is_same_v<C, float> ? kLibm / 2 : kLibm;
constexpr std::int32_t kAtan2 = 64;

template <class C>
const UnaryLoop* float_unary(Unary op) {
    switch (op) {
    case Unary::Negative:
        return &kUnaryLoop<C, C, Negative, kCheap>;
    case Unary::Absolute:
        return &kUnaryLoop<C, C, Absolute, kCheap>;
    case Unary::Real:
    case Unary::Conj:
        return &kUnaryLoop<C, C, Identity, kCheap>;
    case Unary::Imag:
        return &kUnaryLoop<C, C, Zero, kCheap>;
    case Unary::Angle:
        return &kUnaryLoop<C, C, Angle, kAtan2>;
    case Unary::Sign:
        return &kUnaryLoop<C, C, Sign, kCheap>;
    case Unary::IsNan:
        return &kUnaryLoop<C, bool, IsNan, kCheap>;
    case Unary::IsInf:
        return &kUnaryLoop<C, bool, IsInf, kCheap>;
    case Unary::IsFinite:
        return &kUnaryLoop<C, bool, IsFinite, kCheap>;
    case Unary::Exp:
        return &kUnaryLoop<C, C, Exp, kLibmOf<C>>;
    case Unary::Expm1:
        return &kUnaryLoop<C, C, Expm1, kLibmOf<C>>;
    case Unary::Log:
        return &kUnaryLoop<C, C, Log, kLibmOf<C>>;
    case Unary::Log1p:
        return &kUnaryLoop<C, C, Log1p, kLibmOf<C>>;
    case Unary::Log2:
        return &kUnaryLoop<C, C, Log2, kLibmOf<C>>;
    case Unary::Log10:
        return &kUnaryLoop<C, C, Log10, kLibmOf<C>>;
    case Unary::Sqrt:
        return &kUnaryLoop<C, C, Sqrt, kCheap>;
    case Unary::Cbrt:
        return &kUnaryLoop<C, C, Cbrt, kLibmOf<C>>;
    case Unary::Sin:
        if constexpr (std::is_same_v<C, float>) {
            return &kUnaryLoop<C, C, SinF32, kLibmOf<C>>;
        } else {
            return &kUnaryLoop<C, C, Sin, kLibmOf<C>>;
        }
    case Unary::Cos:
        if constexpr (std::is_same_v<C, float>) {
            return &kUnaryLoop<C, C, CosF32, kLibmOf<C>>;
        } else {
            return &kUnaryLoop<C, C, Cos, kLibmOf<C>>;
        }
    case Unary::Tan:
        if constexpr (std::is_same_v<C, double>) {
            return &kUnaryLoop<C, C, TanF64, kLibmOf<C>>;
        } else {
            return &kUnaryLoop<C, C, Tan, kLibmOf<C>>;
        }
    case Unary::Asin:
        return &kUnaryLoop<C, C, Asin, kLibmOf<C>>;
    case Unary::Acos:
        return &kUnaryLoop<C, C, Acos, kLibmOf<C>>;
    case Unary::Atan:
        return &kUnaryLoop<C, C, Atan, kLibmOf<C>>;
    case Unary::Sinh:
        return &kUnaryLoop<C, C, Sinh, kLibmOf<C>>;
    case Unary::Cosh:
        return &kUnaryLoop<C, C, Cosh, kLibmOf<C>>;
    case Unary::Tanh:
        if constexpr (std::is_same_v<C, float>) {
            return &kUnaryLoop<C, C, TanhF32, kLibmOf<C>>;
        } else {
            return &kUnaryLoop<C, C, TanhF64, kLibmOf<C>>;
        }
    case Unary::Asinh:
        return &kUnaryLoop<C, C, Asinh, kLibmOf<C>>;
    case Unary::Acosh:
        return &kUnaryLoop<C, C, Acosh, kLibmOf<C>>;
    case Unary::Atanh:
        return &kUnaryLoop<C, C, Atanh, kLibmOf<C>>;
    case Unary::Floor:
        return &kUnaryLoop<C, C, Floor, kCheap>;
    case Unary::Ceil:
        return &kUnaryLoop<C, C, Ceil, kCheap>;
    case Unary::Trunc:
        return &kUnaryLoop<C, C, Trunc, kCheap>;
    case Unary::Rint:
        return &kUnaryLoop<C, C, Rint, kCheap>;
    default:
        return nullptr;
    }
}

template <class C>
const UnaryLoop* int_unary(Unary op) {
    switch (op) {
    case Unary::Negative:
        return &kUnaryLoop<C, C, Negative, kCheap>;
    case Unary::Absolute:
        return &kUnaryLoop<C, C, Absolute, kCheap>;
    case Unary::Invert:
        return &kUnaryLoop<C, C, Invert, kCheap>;
    case Unary::Real:
    case Unary::Conj:
    case Unary::Floor:
    case Unary::Ceil:
    case Unary::Trunc:
    case Unary::Rint:
        return &kUnaryLoop<C, C, Identity, kCheap>;
    case Unary::Imag:
        return &kUnaryLoop<C, C, Zero, kCheap>;
    case Unary::Sign:
        return &kUnaryLoop<C, C, Sign, kCheap>;
    case Unary::IsNan:
    case Unary::IsInf:
        return &kUnaryLoop<C, bool, Constant<false>, kCheap>;
    case Unary::IsFinite:
        return &kUnaryLoop<C, bool, Constant<true>, kCheap>;
    case Unary::BitCount:
        return &kUnaryLoop<C, C, BitCount, kCheap>;
    default:
        return nullptr;
    }
}

/** The unary operations that keep bool input bool; unary_dtypes computes the others in int64. */
const UnaryLoop* bool_unary(Unary op) {
    using C = bool;
    switch (op) {
    case Unary::Invert:
        return &kUnaryLoop<C, C, Invert, kCheap>;
    case Unary::IsNan:
    case Unary::IsInf:
        return &kUnaryLoop<C, bool, Constant<false>, kCheap>;
    case Unary::IsFinite:
        return &kUnaryLoop<C, bool, Constant<true>, kCheap>;
    default:
        return nullptr;
    }
}

} // namespace

const UnaryLoop* real_unary_loop(Unary op, DType compute) {
    return visit_numeric(compute, [&]<class C>() -> const UnaryLoop* {
        if constexpr (std::is_floating_point_v<C>) {
            return float_unary<C>(op);
        } else if constexpr (is_int_v<C>) {
            return int_unary<C>(op);
        } else if constexpr (std::is_same_v<C, bool>) {
            return bool_unary(op);
        } else {
            return nullptr;
        }
    });
}

} // namespace pyst::detail
