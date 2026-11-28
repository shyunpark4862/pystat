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
#include "array/elementwise_ops.hpp"

namespace pyst::detail {

namespace {

/**
 * Principal square root of a complex number without cancellation (Kahan, Branch Cuts for Complex
 * Elementary Functions, 1987): the larger component comes from sqrt((|x| + |z|) / 2) and the
 * smaller one from a division, so purely imaginary and negative real inputs give exact zeros.
 */
template <class P>
std::complex<P> complex_sqrt(std::complex<P> z) {
    P x = z.real(), y = z.imag();
    if (std::isinf(y)) {
        return {std::numeric_limits<P>::infinity(), y};
    }
    // C99 G.6.4.2: sqrt(+inf + i nan) = +inf + i nan and sqrt(-inf + i nan) = nan +- i inf.
    if (std::isinf(x) && std::isnan(y)) {
        return x > P(0) ? std::complex<P>{x, y} : std::complex<P>{y, -x};
    }
    if (std::isnan(x) || std::isnan(y)) {
        return {std::numeric_limits<P>::quiet_NaN(), std::numeric_limits<P>::quiet_NaN()};
    }
    if (x == P(0) && y == P(0)) {
        return {P(0), y};
    }
    if (std::isinf(x)) {
        return x > P(0) ? std::complex<P>{x, std::copysign(P(0), y)}
                        : std::complex<P>{P(0), std::copysign(-x, y)};
    }
    // Tiny arguments are scaled up and huge ones down by an even power of two, so that |x| / 2
    // and hypot(x, y) / 2 neither underflow nor overflow (sqrt(z 4^k) = sqrt(z) 2^k).
    constexpr int kScale = std::numeric_limits<P>::max_exponent - 24;
    P m = std::fmax(std::fabs(x), std::fabs(y));
    if (m < std::ldexp(P(1), std::numeric_limits<P>::min_exponent + 4)) {
        std::complex<P> r = complex_sqrt(
            std::complex<P>{std::ldexp(x, 2 * (kScale / 2)), std::ldexp(y, 2 * (kScale / 2))});
        return {std::ldexp(r.real(), -(kScale / 2)), std::ldexp(r.imag(), -(kScale / 2))};
    }
    if (m > std::ldexp(P(1), std::numeric_limits<P>::max_exponent - 4)) {
        std::complex<P> r = complex_sqrt(std::complex<P>{std::ldexp(x, -4), std::ldexp(y, -4)});
        return {std::ldexp(r.real(), 2), std::ldexp(r.imag(), 2)};
    }
    // Halves keep |x| + hypot(x, y) from overflowing.
    P t = std::sqrt((std::fabs(x) / P(2)) + std::hypot(x, y) / P(2));
    if (x >= P(0)) {
        return {t, y / (P(2) * t)};
    }
    return {std::fabs(y) / (P(2) * t), std::copysign(t, y)};
}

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

struct Sqrt {
    template <class C>
    C operator()(C v) const {
        return complex_sqrt(v);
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
PYST_COMPLEX_FUNCTOR(Sin, std::sin);
PYST_COMPLEX_FUNCTOR(Cos, std::cos);
PYST_COMPLEX_FUNCTOR(Tan, complex_tan);
PYST_COMPLEX_FUNCTOR(Asin, complex_asin);
PYST_COMPLEX_FUNCTOR(Acos, complex_acos);
PYST_COMPLEX_FUNCTOR(Atan, complex_atan);
PYST_COMPLEX_FUNCTOR(Sinh, std::sinh);
PYST_COMPLEX_FUNCTOR(Cosh, std::cosh);
PYST_COMPLEX_FUNCTOR(Tanh, complex_tanh);
PYST_COMPLEX_FUNCTOR(Asinh, complex_asinh);
PYST_COMPLEX_FUNCTOR(Acosh, complex_acosh);
PYST_COMPLEX_FUNCTOR(Atanh, complex_atanh);

#undef PYST_COMPLEX_FUNCTOR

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
        return &kUnaryLoop<C, C, Sin, kFunction>;
    case Unary::Cos:
        return &kUnaryLoop<C, C, Cos, kFunction>;
    case Unary::Tan:
        return &kUnaryLoop<C, C, Tan, kFunction>;
    case Unary::Asin:
        return &kUnaryLoop<C, C, Asin, kFunction>;
    case Unary::Acos:
        return &kUnaryLoop<C, C, Acos, kFunction>;
    case Unary::Atan:
        return &kUnaryLoop<C, C, Atan, kFunction>;
    case Unary::Sinh:
        return &kUnaryLoop<C, C, Sinh, kFunction>;
    case Unary::Cosh:
        return &kUnaryLoop<C, C, Cosh, kFunction>;
    case Unary::Tanh:
        return &kUnaryLoop<C, C, Tanh, kFunction>;
    case Unary::Asinh:
        return &kUnaryLoop<C, C, Asinh, kFunction>;
    case Unary::Acosh:
        return &kUnaryLoop<C, C, Acosh, kFunction>;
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
