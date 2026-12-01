// SPDX-License-Identifier: MIT
/**
 * @file
 * Loop tables of the unary operations on complex dtypes.
 */

#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>

#include "array/complex_elementary.hpp"
#include "array/complex_math.hpp"
#include "array/complex_trig.hpp"
#include "array/elementwise_ops.hpp"

namespace pyst::detail {

namespace {

struct Negative {
    template <class C>
    C operator()(C v) const {
        return -v;
    }
};

struct Absolute {
    template <class C>
    typename C::value_type operator()(C v) const {
        return std::abs(v);
    }
};

struct Real {
    template <class C>
    typename C::value_type operator()(C v) const {
        return v.real();
    }
};

struct Imag {
    template <class C>
    typename C::value_type operator()(C v) const {
        return v.imag();
    }
};

struct Conj {
    template <class C>
    C operator()(C v) const {
        return std::conj(v);
    }
};

struct Angle {
    template <class C>
    typename C::value_type operator()(C v) const {
        return std::arg(v);
    }
};

struct Sign {
    template <class C>
    C operator()(C v) const {
        using P = typename C::value_type;
        P m = std::abs(v);
        return m == P(0) ? C(0, 0) : v / m;
    }
};

struct IsNan {
    template <class C>
    bool operator()(C v) const {
        return is_nan(v);
    }
};

struct IsInf {
    template <class C>
    bool operator()(C v) const {
        return std::isinf(v.real()) || std::isinf(v.imag());
    }
};

struct IsFinite {
    template <class C>
    bool operator()(C v) const {
        return std::isfinite(v.real()) && std::isfinite(v.imag());
    }
};

// The vectorized pass computes complex_sqrt_fast inside its range; zeros, non-finite values and
// parts outside the range take complex_sqrt (loops::HasRareCases).
struct Sqrt {
    template <class C>
    C operator()(C v) const {
        return rare(v) ? slow(v) : fast(v);
    }
    template <class C>
    C fast(C v) const {
        return complex_sqrt_fast(v);
    }
    template <class C>
    bool rare(C v) const {
        return complex_sqrt_rare(v);
    }
    template <class C>
    C slow(C v) const {
        return complex_sqrt(v);
    }
    template <class C>
    bool fast_block(const C* x, C* out, std::int64_t n) const {
        return complex_sqrt_fast_block(x, out, n);
    }
};

// The functions of <complex>, complex_math.hpp and complex_elementary.hpp, one functor each.
#define PYST_COMPLEX_FUNCTOR(Name, fn)                                                             \
    struct Name {                                                                                  \
        template <class C>                                                                         \
        C operator()(C v) const {                                                                  \
            return fn(v);                                                                          \
        }                                                                                          \
    }

PYST_COMPLEX_FUNCTOR(Exp, std::exp);
PYST_COMPLEX_FUNCTOR(Log, complex_log);
PYST_COMPLEX_FUNCTOR(Log10, complex_log10);
PYST_COMPLEX_FUNCTOR(Tan, complex_tan);
PYST_COMPLEX_FUNCTOR(Tanh, complex_tanh);
PYST_COMPLEX_FUNCTOR(Asin, complex_asin);
PYST_COMPLEX_FUNCTOR(Acos, complex_acos);
PYST_COMPLEX_FUNCTOR(Atan, complex_atan);
PYST_COMPLEX_FUNCTOR(Asinh, complex_asinh);
PYST_COMPLEX_FUNCTOR(Acosh, complex_acosh);
PYST_COMPLEX_FUNCTOR(Atanh, complex_atanh);

#undef PYST_COMPLEX_FUNCTOR

/**
 * sin, cos, sinh, cosh or tanh of complex<double> by the lanes of complex_trig.hpp, with the
 * elements beyond their limits left to the scalar functions (loops::HasRareCases).
 */
template <complex_trig::Kind K>
struct TrigF64 {
    using C = std::complex<double>;
    C operator()(C v) const { return rare(v) ? slow(v) : fast(v); }
    C fast(C v) const { return complex_trig::fast<K>(v); }
    bool rare(C v) const { return complex_trig::rare<K>(v); }
    C slow(C v) const {
        using enum complex_trig::Kind;
        if constexpr (K == Sin) {
            return std::sin(v);
        } else if constexpr (K == Cos) {
            return std::cos(v);
        } else if constexpr (K == Sinh) {
            return std::sinh(v);
        } else if constexpr (K == Cosh) {
            return std::cosh(v);
        } else {
            return complex_tanh(v);
        }
    }
    bool fast_block(const C* x, C* out, std::int64_t n) const {
        return complex_trig::fast_block<K>(x, out, n);
    }
};

/**
 * sin, cos, sinh or cosh of complex<float> by the float64 lanes of complex_trig.hpp, each
 * part rounded once, with the elements beyond their limits left to the scalar functions of
 * complex<float> (loops::HasRareCases).
 */
template <complex_trig::Kind K>
struct TrigF32 {
    using C = std::complex<float>;
    C operator()(C v) const { return rare(v) ? slow(v) : fast(v); }
    C fast(C v) const { return complex_trig::fast_float<K>(v); }
    bool rare(C v) const { return complex_trig::rare_float<K>(v); }
    C slow(C v) const {
        using enum complex_trig::Kind;
        if constexpr (K == Sin) {
            return std::sin(v);
        } else if constexpr (K == Cos) {
            return std::cos(v);
        } else if constexpr (K == Sinh) {
            return std::sinh(v);
        } else {
            static_assert(K == Cosh);
            return std::cosh(v);
        }
    }
    bool fast_block(const C* x, C* out, std::int64_t n) const {
        return complex_trig::fast_block_float<K>(x, out, n);
    }
};

/**
 * asin, acos, asinh or acosh of complex<float> by complex_math::asin_family_lanes, with the
 * non-finite elements left to the scalar functions (loops::HasRareCases).
 */
template <complex_math::AsinFamily K>
struct AsinFamilyF32 {
    using C = std::complex<float>;
    C operator()(C v) const { return rare(v) ? slow(v) : fast(v); }
    C fast(C v) const { return complex_math::asin_family_float<K>(v); }
    bool rare(C v) const { return !(std::isfinite(v.real()) && std::isfinite(v.imag())); }
    C slow(C v) const {
        using enum complex_math::AsinFamily;
        if constexpr (K == Asin) {
            return complex_asin(v);
        } else if constexpr (K == Acos) {
            return complex_acos(v);
        } else if constexpr (K == Asinh) {
            return complex_asinh(v);
        } else {
            return complex_acosh(v);
        }
    }
    bool fast_block(const C* x, C* out, std::int64_t n) const {
        return complex_math::asin_family_float_block<K>(x, out, n);
    }
};

// Costs are work per element in units of one addition (iterate.hpp).
constexpr std::int32_t kCheap = 1;
constexpr std::int32_t kModulus = 8;
constexpr std::int32_t kRoot = 32;
constexpr std::int32_t kFunction = 64;

template <class C>
const UnaryLoop* complex_unary(Unary op) {
    using P = typename C::value_type;
    switch (op) {
    case Unary::Negative:
        return &kUnaryLoop<C, C, Negative, kCheap>;
    case Unary::Absolute:
        return &kUnaryLoop<C, P, Absolute, kModulus>;
    case Unary::Real:
        return &kUnaryLoop<C, P, Real, kCheap>;
    case Unary::Imag:
        return &kUnaryLoop<C, P, Imag, kCheap>;
    case Unary::Conj:
        return &kUnaryLoop<C, C, Conj, kCheap>;
    case Unary::Angle:
        return &kUnaryLoop<C, P, Angle, kFunction>;
    case Unary::Sign:
        return &kUnaryLoop<C, C, Sign, kModulus>;
    case Unary::IsNan:
        return &kUnaryLoop<C, bool, IsNan, kCheap>;
    case Unary::IsInf:
        return &kUnaryLoop<C, bool, IsInf, kCheap>;
    case Unary::IsFinite:
        return &kUnaryLoop<C, bool, IsFinite, kCheap>;
    case Unary::Exp:
        return &kUnaryLoop<C, C, Exp, kFunction>;
    case Unary::Log:
        return &kUnaryLoop<C, C, Log, kFunction>;
    case Unary::Log10:
        return &kUnaryLoop<C, C, Log10, kFunction>;
    case Unary::Sqrt:
        return &kUnaryLoop<C, C, Sqrt, kRoot>;
    case Unary::Sin:
        if constexpr (std::is_same_v<C, std::complex<double>>) {
            return &kUnaryLoop<C, C, TrigF64<complex_trig::Kind::Sin>, kFunction>;
        } else {
            return &kUnaryLoop<C, C, TrigF32<complex_trig::Kind::Sin>, kFunction>;
        }
    case Unary::Cos:
        if constexpr (std::is_same_v<C, std::complex<double>>) {
            return &kUnaryLoop<C, C, TrigF64<complex_trig::Kind::Cos>, kFunction>;
        } else {
            return &kUnaryLoop<C, C, TrigF32<complex_trig::Kind::Cos>, kFunction>;
        }
    case Unary::Tan:
        return &kUnaryLoop<C, C, Tan, kFunction>;
    case Unary::Asin:
        if constexpr (std::is_same_v<C, std::complex<float>>) {
            return &kUnaryLoop<C, C, AsinFamilyF32<complex_math::AsinFamily::Asin>, kFunction>;
        } else {
            return &kUnaryLoop<C, C, Asin, kFunction>;
        }
    case Unary::Acos:
        if constexpr (std::is_same_v<C, std::complex<float>>) {
            return &kUnaryLoop<C, C, AsinFamilyF32<complex_math::AsinFamily::Acos>, kFunction>;
        } else {
            return &kUnaryLoop<C, C, Acos, kFunction>;
        }
    case Unary::Atan:
        return &kUnaryLoop<C, C, Atan, kFunction>;
    case Unary::Sinh:
        if constexpr (std::is_same_v<C, std::complex<double>>) {
            return &kUnaryLoop<C, C, TrigF64<complex_trig::Kind::Sinh>, kFunction>;
        } else {
            return &kUnaryLoop<C, C, TrigF32<complex_trig::Kind::Sinh>, kFunction>;
        }
    case Unary::Cosh:
        if constexpr (std::is_same_v<C, std::complex<double>>) {
            return &kUnaryLoop<C, C, TrigF64<complex_trig::Kind::Cosh>, kFunction>;
        } else {
            return &kUnaryLoop<C, C, TrigF32<complex_trig::Kind::Cosh>, kFunction>;
        }
    case Unary::Tanh:
        if constexpr (std::is_same_v<C, std::complex<double>>) {
            return &kUnaryLoop<C, C, TrigF64<complex_trig::Kind::Tanh>, kFunction>;
        } else {
            return &kUnaryLoop<C, C, Tanh, kFunction>;
        }
    case Unary::Asinh:
        if constexpr (std::is_same_v<C, std::complex<float>>) {
            return &kUnaryLoop<C, C, AsinFamilyF32<complex_math::AsinFamily::Asinh>, kFunction>;
        } else {
            return &kUnaryLoop<C, C, Asinh, kFunction>;
        }
    case Unary::Acosh:
        if constexpr (std::is_same_v<C, std::complex<float>>) {
            return &kUnaryLoop<C, C, AsinFamilyF32<complex_math::AsinFamily::Acosh>, kFunction>;
        } else {
            return &kUnaryLoop<C, C, Acosh, kFunction>;
        }
    case Unary::Atanh:
        return &kUnaryLoop<C, C, Atanh, kFunction>;
    default:
        return nullptr;
    }
}

} // namespace

const UnaryLoop* complex_unary_loop(Unary op, DType compute) {
    if (compute == DType::Complex64) {
        return complex_unary<std::complex<float>>(op);
    }
    if (compute == DType::Complex128) {
        return complex_unary<std::complex<double>>(op);
    }
    return nullptr;
}

} // namespace pyst::detail
