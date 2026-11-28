// SPDX-License-Identifier: MIT
/**
 * @file
 * Kernels of the element-wise operations.
 */

#include "array/elementwise.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <numbers>
#include <type_traits>
#include <vector>

#include "array/cast.hpp"
#include "array/complex_math.hpp"
#include "array/iterate.hpp"
#include "array/string_heap.hpp"
#include "base/error.hpp"

namespace pyst {

namespace {

template <class T>
inline constexpr bool is_complex_v = false;
template <class T>
inline constexpr bool is_complex_v<std::complex<T>> = true;

template <class T>
inline constexpr bool is_int_v = std::is_integral_v<T> && !std::is_same_v<T, bool>;

/** Call `f.template operator()<T>()` with the C++ element type of `d` (numeric dtypes). */
template <class F>
decltype(auto) visit(DType d, F&& f) {
    switch (d) {
    case DType::Bool:
        return f.template operator()<bool>();
    case DType::UInt8:
        return f.template operator()<std::uint8_t>();
    case DType::Int32:
        return f.template operator()<std::int32_t>();
    case DType::Int64:
        return f.template operator()<std::int64_t>();
    case DType::Float32:
        return f.template operator()<float>();
    case DType::Float64:
        return f.template operator()<double>();
    case DType::Complex64:
        return f.template operator()<std::complex<float>>();
    case DType::Complex128:
    case DType::String:
        break;
    }
    return f.template operator()<std::complex<double>>();
}

template <class T>
T load(const char* p) {
    T v;
    std::memcpy(&v, p, sizeof(T));
    return v;
}

template <class T>
void store(char* p, T v) {
    std::memcpy(p, &v, sizeof(T));
}

bool is_int_dtype(DType d) {
    return d == DType::UInt8 || d == DType::Int32 || d == DType::Int64;
}
bool is_float_dtype(DType d) {
    return d == DType::Float32 || d == DType::Float64;
}
bool is_complex_dtype(DType d) {
    return d == DType::Complex64 || d == DType::Complex128;
}

[[noreturn]] void undefined(const std::string& name, DType a) {
    throw TypeError(name + ": not defined for dtype " + std::string(info(a).name));
}

[[noreturn]] void undefined(const std::string& name, DType a, DType b) {
    throw TypeError(name + ": not defined for dtypes " + std::string(info(a).name) + " and " +
                    std::string(info(b).name));
}

// ---------------------------------------------------------------------------------------------
// Integer arithmetic that wraps instead of overflowing.

template <class T>
T wrap_add(T x, T y) {
    using U = std::make_unsigned_t<T>;
    return static_cast<T>(static_cast<U>(static_cast<U>(x) + static_cast<U>(y)));
}
template <class T>
T wrap_sub(T x, T y) {
    using U = std::make_unsigned_t<T>;
    return static_cast<T>(static_cast<U>(static_cast<U>(x) - static_cast<U>(y)));
}
template <class T>
T wrap_mul(T x, T y) {
    using U = std::make_unsigned_t<T>;
    using W = std::conditional_t<(sizeof(U) < sizeof(unsigned)), unsigned, U>;
    return static_cast<T>(
        static_cast<U>(static_cast<W>(static_cast<U>(x)) * static_cast<W>(static_cast<U>(y))));
}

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

template <class T>
T shift_left(T x, T count) {
    if (count >= static_cast<T>(sizeof(T) * 8)) {
        return 0;
    }
    using U = std::make_unsigned_t<T>;
    return static_cast<T>(static_cast<U>(static_cast<U>(x) << static_cast<U>(count)));
}

template <class T>
T shift_right(T x, T count) {
    if (count >= static_cast<T>(sizeof(T) * 8)) {
        if constexpr (std::is_signed_v<T>) {
            return x < 0 ? T(-1) : T(0);
        } else {
            return 0;
        }
    }
    return static_cast<T>(x >> count);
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

template <class T>
bool is_nan(T v) {
    if constexpr (is_complex_v<T>) {
        return std::isnan(v.real()) || std::isnan(v.imag());
    } else if constexpr (std::is_floating_point_v<T>) {
        return std::isnan(v);
    } else {
        return false;
    }
}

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
    // Tiny arguments are scaled up by an even power of two first, so that |x| / 2 and
    // hypot(x, y) / 2 do not underflow (sqrt(z 4^k) = sqrt(z) 2^k).
    constexpr int kScale = std::numeric_limits<P>::max_exponent - 24;
    if (std::fmax(std::fabs(x), std::fabs(y)) <
        std::ldexp(P(1), std::numeric_limits<P>::min_exponent + 4)) {
        std::complex<P> r = complex_sqrt(
            std::complex<P>{std::ldexp(x, 2 * (kScale / 2)), std::ldexp(y, 2 * (kScale / 2))});
        return {std::ldexp(r.real(), -(kScale / 2)), std::ldexp(r.imag(), -(kScale / 2))};
    }
    // Halves keep |x| + hypot(x, y) from overflowing.
    P t = std::sqrt((std::fabs(x) / P(2)) + std::hypot(x, y) / P(2));
    if (x >= P(0)) {
        return {t, y / (P(2) * t)};
    }
    return {std::fabs(y) / (P(2) * t), std::copysign(t, y)};
}

/** Ordering used by Maximum and Minimum: complex values compare by real part, then imaginary. */
template <class T>
bool less(T x, T y) {
    if constexpr (is_complex_v<T>) {
        return x.real() < y.real() || (x.real() == y.real() && x.imag() < y.imag());
    } else {
        return x < y;
    }
}

// ---------------------------------------------------------------------------------------------
// Running a kernel over broadcast operands.

/** Bring `a` to dtype `d`, by a temporary copy when it differs. */
NDArray as_dtype(const NDArray& a, DType d) {
    if (a.dtype() == d) {
        return a;
    }
    // TODO: convert block by block inside the kernel loop instead of through a temporary; this
    // is an optimization step of the benchmark cycle.
    WarningFlags ignored;
    return cast(a, d, ignored);
}

/** Byte range [lo, hi) that a view touches. */
std::pair<const char*, const char*> byte_range(const NDArray& a) {
    const char* lo = a.data();
    const char* hi = a.data() + a.itemsize();
    for (std::size_t d = 0; d < a.shape().size(); ++d) {
        if (a.shape()[d] == 0) {
            return {a.data(), a.data()};
        }
        std::int64_t span = a.strides()[d] * (a.shape()[d] - 1);
        (span < 0 ? lo : hi) += span;
    }
    return {lo, hi};
}

/**
 * True when writing `out` element by element could change elements of `in` not yet read: the
 * byte ranges intersect and `in` (broadcast to the result shape) is not the very same view.
 */
bool unsafe_overlap(const NDArray& out, const NDArray& in) {
    auto [olo, ohi] = byte_range(out);
    auto [ilo, ihi] = byte_range(in);
    if (olo == ohi || ilo == ihi || ohi <= ilo || ihi <= olo) {
        return false;
    }
    return !(in.data() == out.data() && in.itemsize() == out.itemsize() &&
             broadcast_strides(in, out.shape()) == out.strides());
}

NDArray prepare_out(const Shape& shape, DType dtype, const NDArray* out, const std::string& name) {
    if (out == nullptr) {
        return NDArray::allocate(dtype, shape);
    }
    if (out->shape() != shape || out->dtype() != dtype) {
        throw ValueError(name + ": out must have the result's shape and dtype " +
                         std::string(info(dtype).name));
    }
    if (!out->writeable()) {
        throw ValueError(name + ": out is read-only");
    }
    return *out;
}

template <class C, class R, class Op>
void run_binary(const NDArray& a, const NDArray& b, const NDArray& r, Op op) {
    std::array<char*, 3> base{r.data(), a.data(), b.data()};
    std::array<Shape, 3> strides{r.strides(), broadcast_strides(a, r.shape()),
                                 broadcast_strides(b, r.shape())};
    strided_loop<3>(
        r.shape(), base, strides,
        [&](std::int64_t, std::array<char*, 3> p, std::array<std::int64_t, 3> s, std::int64_t n) {
            for (std::int64_t i = 0; i < n; ++i) {
                store<R>(p[0] + i * s[0], op(load<C>(p[1] + i * s[1]), load<C>(p[2] + i * s[2])));
            }
        });
}

template <class C, class R, class Op>
void run_unary(const NDArray& x, const NDArray& r, Op op) {
    std::array<char*, 2> base{r.data(), x.data()};
    std::array<Shape, 2> strides{r.strides(), broadcast_strides(x, r.shape())};
    strided_loop<2>(
        r.shape(), base, strides,
        [&](std::int64_t, std::array<char*, 2> p, std::array<std::int64_t, 2> s, std::int64_t n) {
            for (std::int64_t i = 0; i < n; ++i) {
                store<R>(p[0] + i * s[0], op(load<C>(p[1] + i * s[1])));
            }
        });
}

/** True when some element of `a` (of integer type T) satisfies `pred`. */
template <class T, class Pred>
bool any_of(const NDArray& a, Pred pred) {
    std::vector<char> found(static_cast<std::size_t>(loop_blocks_upper_bound(a.shape())), 0);
    std::array<char*, 1> base{a.data()};
    std::array<Shape, 1> strides{a.strides()};
    strided_loop<1>(a.shape(), base, strides,
                    [&](std::int64_t block, std::array<char*, 1> p, std::array<std::int64_t, 1> s,
                        std::int64_t n) {
                        for (std::int64_t i = 0; i < n; ++i) {
                            if (pred(load<T>(p[0] + i * s[0]))) {
                                found[static_cast<std::size_t>(block)] = 1;
                                return;
                            }
                        }
                    });
    for (char f : found) {
        if (f != 0) {
            return true;
        }
    }
    return false;
}

} // namespace

// ---------------------------------------------------------------------------------------------
// dtype rules

void binary_dtypes(Binary op, DType a, DType b, const std::string& name, DType& compute,
                   DType& result) {
    auto joint = promote(a, b);
    if (!joint) {
        undefined(name, a, b);
    }
    DType c = *joint;
    if (c == DType::String) {
        // Strings only compare (UTF-8 byte order, which is code point order).
        bool comparison = op == Binary::Equal || op == Binary::NotEqual || op == Binary::Less ||
                          op == Binary::LessEqual || op == Binary::Greater ||
                          op == Binary::GreaterEqual;
        if (!comparison) {
            throw TypeError(name + ": not defined for strings; pyst.strings.concat joins them");
        }
        compute = DType::String;
        result = DType::Bool;
        return;
    }
    bool both_bool = a == DType::Bool && b == DType::Bool;
    switch (op) {
    case Binary::Add:
    case Binary::Subtract:
    case Binary::Multiply:
    case Binary::Power:
        compute = result = both_bool ? DType::Int64 : c;
        return;
    case Binary::TrueDivide:
        compute = result = (c == DType::Bool || is_int_dtype(c)) ? DType::Float64 : c;
        return;
    case Binary::FloorDivide:
    case Binary::Remainder:
        if (is_complex_dtype(c)) {
            undefined(name, a, b);
        }
        compute = result = both_bool ? DType::Int64 : c;
        return;
    case Binary::Equal:
    case Binary::NotEqual:
        compute = c;
        result = DType::Bool;
        return;
    case Binary::Less:
    case Binary::LessEqual:
    case Binary::Greater:
    case Binary::GreaterEqual:
        if (is_complex_dtype(c)) {
            throw TypeError(name + ": complex numbers have no order; compare real or imag parts");
        }
        compute = c;
        result = DType::Bool;
        return;
    case Binary::BitAnd:
    case Binary::BitOr:
    case Binary::BitXor:
        if (!(c == DType::Bool || is_int_dtype(c))) {
            undefined(name, a, b);
        }
        compute = result = c;
        return;
    case Binary::LeftShift:
    case Binary::RightShift:
        if (!is_int_dtype(c)) {
            undefined(name, a, b);
        }
        compute = result = c;
        return;
    case Binary::Maximum:
    case Binary::Minimum:
        compute = result = c;
        return;
    case Binary::Atan2:
    case Binary::Hypot:
    case Binary::CopySign:
    case Binary::NextAfter:
        if (is_complex_dtype(c)) {
            undefined(name, a, b);
        }
        compute = result = is_float_dtype(c) ? c : DType::Float64;
        return;
    }
}

void unary_dtypes(Unary op, DType x, const std::string& name, DType& compute, DType& result) {
    if (x == DType::String) {
        undefined(name, x);
    }
    DType real_of = x == DType::Complex64 ? DType::Float32 : DType::Float64;
    DType floating = (x == DType::Bool || is_int_dtype(x)) ? DType::Float64 : x;
    switch (op) {
    case Unary::Negative:
        compute = result = x == DType::Bool ? DType::Int64 : x;
        return;
    case Unary::Absolute:
        compute = x;
        result = is_complex_dtype(x) ? real_of : x;
        return;
    case Unary::Invert:
        if (!(x == DType::Bool || is_int_dtype(x))) {
            undefined(name, x);
        }
        compute = result = x;
        return;
    case Unary::Exp:
    case Unary::Log:
    case Unary::Log10:
    case Unary::Sqrt:
    case Unary::Sin:
    case Unary::Cos:
    case Unary::Tan:
    case Unary::Asin:
    case Unary::Acos:
    case Unary::Atan:
    case Unary::Sinh:
    case Unary::Cosh:
    case Unary::Tanh:
    case Unary::Asinh:
    case Unary::Acosh:
    case Unary::Atanh:
        compute = result = floating;
        return;
    case Unary::Expm1:
    case Unary::Log1p:
    case Unary::Log2:
    case Unary::Cbrt:
        if (is_complex_dtype(x)) {
            undefined(name, x);
        }
        compute = result = floating;
        return;
    case Unary::Floor:
    case Unary::Ceil:
    case Unary::Trunc:
    case Unary::Rint:
        if (is_complex_dtype(x) || x == DType::Bool) {
            undefined(name, x);
        }
        compute = result = x;
        return;
    case Unary::Sign:
        if (x == DType::Bool) {
            undefined(name, x);
        }
        compute = result = x;
        return;
    case Unary::IsNan:
    case Unary::IsInf:
    case Unary::IsFinite:
        compute = x;
        result = DType::Bool;
        return;
    case Unary::Real:
    case Unary::Imag:
    case Unary::Angle:
        compute = x;
        result = is_complex_dtype(x) ? real_of : (op == Unary::Angle ? floating : x);
        return;
    case Unary::Conj:
        compute = result = x;
        return;
    case Unary::BitCount:
        if (!is_int_dtype(x)) {
            undefined(name, x);
        }
        compute = result = x;
        return;
    }
}

// ---------------------------------------------------------------------------------------------
// Binary operations

NDArray binary(Binary op, const NDArray& a_in, const NDArray& b_in, const NDArray* out,
               const std::string& name, NanPolicy nan) {
    if (out != nullptr && (unsafe_overlap(*out, a_in) || unsafe_overlap(*out, b_in))) {
        // An out that overlaps an input: compute into a separate array, then copy.
        NDArray r = binary(op, a_in, b_in, nullptr, name, nan);
        prepare_out(r.shape(), r.dtype(), out, name);
        WarningFlags ignored;
        cast_into(r, *out, ignored);
        return *out;
    }
    DType compute, result;
    binary_dtypes(op, a_in.dtype(), b_in.dtype(), name, compute, result);
    Shape shape = broadcast_shapes(a_in.shape(), b_in.shape(), name.c_str());
    NDArray a = as_dtype(a_in, compute);
    NDArray b = as_dtype(b_in, compute);
    NDArray r = prepare_out(shape, result, out, name);

    if (compute == DType::String) {
        const StringHeap* ha = a.strings().get();
        const StringHeap* hb = b.strings().get();
        run_binary<StringElement, bool>(a, b, r, [&](StringElement x, StringElement y) {
            int c = string_of(x, ha).compare(string_of(y, hb));
            switch (op) {
            case Binary::Equal:
                return c == 0;
            case Binary::NotEqual:
                return c != 0;
            case Binary::Less:
                return c < 0;
            case Binary::LessEqual:
                return c <= 0;
            case Binary::Greater:
                return c > 0;
            default:
                return c >= 0;
            }
        });
        return r;
    }

    visit(compute, [&]<class C>() {
        if constexpr (is_int_v<C>) {
            if (op == Binary::FloorDivide || op == Binary::Remainder) {
                if (any_of<C>(b, [](C v) { return v == 0; })) {
                    throw ZeroDivisionError(name + ": integer division by zero");
                }
            }
            if constexpr (std::is_signed_v<C>) {
                if (op == Binary::Power && any_of<C>(b, [](C v) { return v < 0; })) {
                    throw ValueError(name + ": integers to negative integer powers are not "
                                            "integers; convert to a float dtype first");
                }
                if ((op == Binary::LeftShift || op == Binary::RightShift) &&
                    any_of<C>(b, [](C v) { return v < 0; })) {
                    throw ValueError(name + ": shift counts must be non-negative");
                }
            }
        }
        if (nan == NanPolicy::Raise && (op == Binary::Maximum || op == Binary::Minimum)) {
            if (any_of<C>(a, [](C v) { return is_nan(v); }) ||
                any_of<C>(b, [](C v) { return is_nan(v); })) {
                throw ValueError(name + ": the input contains nan and nan=\"raise\"");
            }
        }
        switch (op) {
        case Binary::Equal:
            run_binary<C, bool>(a, b, r, [](C x, C y) { return x == y; });
            return;
        case Binary::NotEqual:
            run_binary<C, bool>(a, b, r, [](C x, C y) { return x != y; });
            return;
        case Binary::Maximum:
        case Binary::Minimum: {
            bool maximum = op == Binary::Maximum;
            bool omit = nan == NanPolicy::Omit;
            run_binary<C, C>(a, b, r, [maximum, omit](C x, C y) {
                if (is_nan(x) || is_nan(y)) {
                    return omit ? (is_nan(x) ? y : x) : (is_nan(x) ? x : y);
                }
                return maximum ? (less(x, y) ? y : x) : (less(y, x) ? y : x);
            });
            return;
        }
        default:
            break;
        }
        if constexpr (is_complex_v<C>) {
            switch (op) {
            case Binary::Add:
                run_binary<C, C>(a, b, r, [](C x, C y) { return x + y; });
                break;
            case Binary::Subtract:
                run_binary<C, C>(a, b, r, [](C x, C y) { return x - y; });
                break;
            case Binary::Multiply:
                run_binary<C, C>(a, b, r, [](C x, C y) { return x * y; });
                break;
            case Binary::TrueDivide:
                run_binary<C, C>(a, b, r, [](C x, C y) { return x / y; });
                break;
            case Binary::Power:
                run_binary<C, C>(a, b, r, [](C x, C y) { return std::pow(x, y); });
                break;
            default:
                undefined(name, a_in.dtype(), b_in.dtype());
            }
        } else if constexpr (std::is_floating_point_v<C>) {
            switch (op) {
            case Binary::Add:
                run_binary<C, C>(a, b, r, [](C x, C y) { return x + y; });
                break;
            case Binary::Subtract:
                run_binary<C, C>(a, b, r, [](C x, C y) { return x - y; });
                break;
            case Binary::Multiply:
                run_binary<C, C>(a, b, r, [](C x, C y) { return x * y; });
                break;
            case Binary::TrueDivide:
                run_binary<C, C>(a, b, r, [](C x, C y) { return x / y; });
                break;
            case Binary::FloorDivide:
                run_binary<C, C>(a, b, r, [](C x, C y) { return float_floor_div(x, y); });
                break;
            case Binary::Remainder:
                run_binary<C, C>(a, b, r, [](C x, C y) { return float_mod(x, y); });
                break;
            case Binary::Power:
                run_binary<C, C>(a, b, r, [](C x, C y) { return std::pow(x, y); });
                break;
            case Binary::Less:
                run_binary<C, bool>(a, b, r, [](C x, C y) { return x < y; });
                break;
            case Binary::LessEqual:
                run_binary<C, bool>(a, b, r, [](C x, C y) { return x <= y; });
                break;
            case Binary::Greater:
                run_binary<C, bool>(a, b, r, [](C x, C y) { return x > y; });
                break;
            case Binary::GreaterEqual:
                run_binary<C, bool>(a, b, r, [](C x, C y) { return x >= y; });
                break;
            case Binary::Atan2:
                run_binary<C, C>(a, b, r, [](C x, C y) { return std::atan2(x, y); });
                break;
            case Binary::Hypot:
                run_binary<C, C>(a, b, r, [](C x, C y) { return std::hypot(x, y); });
                break;
            case Binary::CopySign:
                run_binary<C, C>(a, b, r, [](C x, C y) { return std::copysign(x, y); });
                break;
            case Binary::NextAfter:
                run_binary<C, C>(a, b, r, [](C x, C y) { return std::nextafter(x, y); });
                break;
            default:
                undefined(name, a_in.dtype(), b_in.dtype());
            }
        } else if constexpr (is_int_v<C>) {
            switch (op) {
            case Binary::Add:
                run_binary<C, C>(a, b, r, [](C x, C y) { return wrap_add(x, y); });
                break;
            case Binary::Subtract:
                run_binary<C, C>(a, b, r, [](C x, C y) { return wrap_sub(x, y); });
                break;
            case Binary::Multiply:
                run_binary<C, C>(a, b, r, [](C x, C y) { return wrap_mul(x, y); });
                break;
            case Binary::FloorDivide:
                run_binary<C, C>(a, b, r, [](C x, C y) { return floor_div(x, y); });
                break;
            case Binary::Remainder:
                run_binary<C, C>(a, b, r, [](C x, C y) { return floor_mod(x, y); });
                break;
            case Binary::Power:
                run_binary<C, C>(a, b, r, [](C x, C y) { return int_pow(x, y); });
                break;
            case Binary::Less:
                run_binary<C, bool>(a, b, r, [](C x, C y) { return x < y; });
                break;
            case Binary::LessEqual:
                run_binary<C, bool>(a, b, r, [](C x, C y) { return x <= y; });
                break;
            case Binary::Greater:
                run_binary<C, bool>(a, b, r, [](C x, C y) { return x > y; });
                break;
            case Binary::GreaterEqual:
                run_binary<C, bool>(a, b, r, [](C x, C y) { return x >= y; });
                break;
            case Binary::BitAnd:
                run_binary<C, C>(a, b, r, [](C x, C y) { return static_cast<C>(x & y); });
                break;
            case Binary::BitOr:
                run_binary<C, C>(a, b, r, [](C x, C y) { return static_cast<C>(x | y); });
                break;
            case Binary::BitXor:
                run_binary<C, C>(a, b, r, [](C x, C y) { return static_cast<C>(x ^ y); });
                break;
            case Binary::LeftShift:
                run_binary<C, C>(a, b, r, [](C x, C y) { return shift_left(x, y); });
                break;
            case Binary::RightShift:
                run_binary<C, C>(a, b, r, [](C x, C y) { return shift_right(x, y); });
                break;
            default:
                undefined(name, a_in.dtype(), b_in.dtype());
            }
        } else {
            // bool
            switch (op) {
            case Binary::BitAnd:
                run_binary<C, C>(a, b, r, [](C x, C y) { return x && y; });
                break;
            case Binary::BitOr:
                run_binary<C, C>(a, b, r, [](C x, C y) { return x || y; });
                break;
            case Binary::BitXor:
                run_binary<C, C>(a, b, r, [](C x, C y) { return x != y; });
                break;
            case Binary::Less:
                run_binary<C, bool>(a, b, r, [](C x, C y) { return !x && y; });
                break;
            case Binary::LessEqual:
                run_binary<C, bool>(a, b, r, [](C x, C y) { return !x || y; });
                break;
            case Binary::Greater:
                run_binary<C, bool>(a, b, r, [](C x, C y) { return x && !y; });
                break;
            case Binary::GreaterEqual:
                run_binary<C, bool>(a, b, r, [](C x, C y) { return x || !y; });
                break;
            default:
                undefined(name, a_in.dtype(), b_in.dtype());
            }
        }
    });
    return r;
}

// ---------------------------------------------------------------------------------------------
// Unary operations

NDArray unary(Unary op, const NDArray& x_in, const NDArray* out, const std::string& name) {
    if (out != nullptr && unsafe_overlap(*out, x_in)) {
        NDArray r = unary(op, x_in, nullptr, name);
        prepare_out(r.shape(), r.dtype(), out, name);
        WarningFlags ignored;
        cast_into(r, *out, ignored);
        return *out;
    }
    DType compute, result;
    unary_dtypes(op, x_in.dtype(), name, compute, result);
    NDArray x = as_dtype(x_in, compute);
    NDArray r = prepare_out(x.shape(), result, out, name);

    visit(compute, [&]<class C>() {
        if constexpr (is_complex_v<C>) {
            using P = typename C::value_type;
            switch (op) {
            case Unary::Negative:
                run_unary<C, C>(x, r, [](C v) { return -v; });
                return;
            case Unary::Absolute:
                run_unary<C, P>(x, r, [](C v) { return std::abs(v); });
                return;
            case Unary::Real:
                run_unary<C, P>(x, r, [](C v) { return v.real(); });
                return;
            case Unary::Imag:
                run_unary<C, P>(x, r, [](C v) { return v.imag(); });
                return;
            case Unary::Conj:
                run_unary<C, C>(x, r, [](C v) { return std::conj(v); });
                return;
            case Unary::Angle:
                run_unary<C, P>(x, r, [](C v) { return std::arg(v); });
                return;
            case Unary::Sign:
                run_unary<C, C>(x, r, [](C v) {
                    P m = std::abs(v);
                    return m == P(0) ? C(0, 0) : v / m;
                });
                return;
            case Unary::IsNan:
                run_unary<C, bool>(x, r, [](C v) { return is_nan(v); });
                return;
            case Unary::IsInf:
                run_unary<C, bool>(
                    x, r, [](C v) { return std::isinf(v.real()) || std::isinf(v.imag()); });
                return;
            case Unary::IsFinite:
                run_unary<C, bool>(
                    x, r, [](C v) { return std::isfinite(v.real()) && std::isfinite(v.imag()); });
                return;
            case Unary::Exp:
                run_unary<C, C>(x, r, [](C v) { return std::exp(v); });
                return;
            case Unary::Log:
                run_unary<C, C>(x, r, [](C v) { return std::log(v); });
                return;
            case Unary::Log10:
                run_unary<C, C>(x, r, [](C v) { return std::log10(v); });
                return;
            case Unary::Sqrt:
                run_unary<C, C>(x, r, [](C v) { return complex_sqrt(v); });
                return;
            case Unary::Sin:
                run_unary<C, C>(x, r, [](C v) { return std::sin(v); });
                return;
            case Unary::Cos:
                run_unary<C, C>(x, r, [](C v) { return std::cos(v); });
                return;
            case Unary::Tan:
                run_unary<C, C>(x, r, [](C v) { return std::tan(v); });
                return;
            case Unary::Asin:
                run_unary<C, C>(x, r, [](C v) { return detail::complex_asin(v); });
                return;
            case Unary::Acos:
                run_unary<C, C>(x, r, [](C v) { return detail::complex_acos(v); });
                return;
            case Unary::Atan:
                run_unary<C, C>(x, r, [](C v) { return detail::complex_atan(v); });
                return;
            case Unary::Sinh:
                run_unary<C, C>(x, r, [](C v) { return std::sinh(v); });
                return;
            case Unary::Cosh:
                run_unary<C, C>(x, r, [](C v) { return std::cosh(v); });
                return;
            case Unary::Tanh:
                run_unary<C, C>(x, r, [](C v) { return std::tanh(v); });
                return;
            case Unary::Asinh:
                run_unary<C, C>(x, r, [](C v) { return detail::complex_asinh(v); });
                return;
            case Unary::Acosh:
                run_unary<C, C>(x, r, [](C v) { return detail::complex_acosh(v); });
                return;
            case Unary::Atanh:
                run_unary<C, C>(x, r, [](C v) { return detail::complex_atanh(v); });
                return;
            default:
                undefined(name, x_in.dtype());
            }
        } else if constexpr (std::is_floating_point_v<C>) {
            switch (op) {
            case Unary::Negative:
                run_unary<C, C>(x, r, [](C v) { return -v; });
                return;
            case Unary::Absolute:
                run_unary<C, C>(x, r, [](C v) { return std::fabs(v); });
                return;
            case Unary::Real:
            case Unary::Conj:
                run_unary<C, C>(x, r, [](C v) { return v; });
                return;
            case Unary::Imag:
                run_unary<C, C>(x, r, [](C) { return C(0); });
                return;
            case Unary::Angle:
                run_unary<C, C>(x, r, [](C v) { return std::atan2(C(0), v); });
                return;
            case Unary::Sign:
                run_unary<C, C>(x, r, [](C v) {
                    return std::isnan(v) ? v : (v > C(0) ? C(1) : (v < C(0) ? C(-1) : v));
                });
                return;
            case Unary::IsNan:
                run_unary<C, bool>(x, r, [](C v) { return std::isnan(v); });
                return;
            case Unary::IsInf:
                run_unary<C, bool>(x, r, [](C v) { return std::isinf(v); });
                return;
            case Unary::IsFinite:
                run_unary<C, bool>(x, r, [](C v) { return std::isfinite(v); });
                return;
            case Unary::Exp:
                run_unary<C, C>(x, r, [](C v) { return std::exp(v); });
                return;
            case Unary::Expm1:
                run_unary<C, C>(x, r, [](C v) { return std::expm1(v); });
                return;
            case Unary::Log:
                run_unary<C, C>(x, r, [](C v) { return std::log(v); });
                return;
            case Unary::Log1p:
                run_unary<C, C>(x, r, [](C v) { return std::log1p(v); });
                return;
            case Unary::Log2:
                run_unary<C, C>(x, r, [](C v) { return std::log2(v); });
                return;
            case Unary::Log10:
                run_unary<C, C>(x, r, [](C v) { return std::log10(v); });
                return;
            case Unary::Sqrt:
                run_unary<C, C>(x, r, [](C v) { return std::sqrt(v); });
                return;
            case Unary::Cbrt:
                run_unary<C, C>(x, r, [](C v) { return std::cbrt(v); });
                return;
            case Unary::Sin:
                run_unary<C, C>(x, r, [](C v) { return std::sin(v); });
                return;
            case Unary::Cos:
                run_unary<C, C>(x, r, [](C v) { return std::cos(v); });
                return;
            case Unary::Tan:
                run_unary<C, C>(x, r, [](C v) { return std::tan(v); });
                return;
            case Unary::Asin:
                run_unary<C, C>(x, r, [](C v) { return std::asin(v); });
                return;
            case Unary::Acos:
                run_unary<C, C>(x, r, [](C v) { return std::acos(v); });
                return;
            case Unary::Atan:
                run_unary<C, C>(x, r, [](C v) { return std::atan(v); });
                return;
            case Unary::Sinh:
                run_unary<C, C>(x, r, [](C v) { return std::sinh(v); });
                return;
            case Unary::Cosh:
                run_unary<C, C>(x, r, [](C v) { return std::cosh(v); });
                return;
            case Unary::Tanh:
                run_unary<C, C>(x, r, [](C v) { return std::tanh(v); });
                return;
            case Unary::Asinh:
                run_unary<C, C>(x, r, [](C v) { return std::asinh(v); });
                return;
            case Unary::Acosh:
                run_unary<C, C>(x, r, [](C v) { return std::acosh(v); });
                return;
            case Unary::Atanh:
                run_unary<C, C>(x, r, [](C v) { return std::atanh(v); });
                return;
            case Unary::Floor:
                run_unary<C, C>(x, r, [](C v) { return std::floor(v); });
                return;
            case Unary::Ceil:
                run_unary<C, C>(x, r, [](C v) { return std::ceil(v); });
                return;
            case Unary::Trunc:
                run_unary<C, C>(x, r, [](C v) { return std::trunc(v); });
                return;
            case Unary::Rint:
                run_unary<C, C>(x, r, [](C v) { return std::nearbyint(v); });
                return;
            default:
                undefined(name, x_in.dtype());
            }
        } else if constexpr (is_int_v<C>) {
            switch (op) {
            case Unary::Negative:
                run_unary<C, C>(x, r, [](C v) { return wrap_sub(C(0), v); });
                return;
            case Unary::Absolute:
                run_unary<C, C>(x, r, [](C v) {
                    if constexpr (std::is_signed_v<C>) {
                        return v < 0 ? wrap_sub(C(0), v) : v;
                    } else {
                        return v;
                    }
                });
                return;
            case Unary::Invert:
                run_unary<C, C>(x, r, [](C v) { return static_cast<C>(~v); });
                return;
            case Unary::Real:
            case Unary::Conj:
            case Unary::Floor:
            case Unary::Ceil:
            case Unary::Trunc:
            case Unary::Rint:
                run_unary<C, C>(x, r, [](C v) { return v; });
                return;
            case Unary::Imag:
                run_unary<C, C>(x, r, [](C) { return C(0); });
                return;
            case Unary::Sign:
                run_unary<C, C>(x, r, [](C v) { return static_cast<C>((v > 0) - (v < 0)); });
                return;
            case Unary::IsNan:
            case Unary::IsInf:
                run_unary<C, bool>(x, r, [](C) { return false; });
                return;
            case Unary::IsFinite:
                run_unary<C, bool>(x, r, [](C) { return true; });
                return;
            case Unary::BitCount:
                run_unary<C, C>(x, r, [](C v) {
                    return static_cast<C>(std::popcount(static_cast<std::make_unsigned_t<C>>(v)));
                });
                return;
            default:
                undefined(name, x_in.dtype());
            }
        } else {
            // bool
            switch (op) {
            case Unary::Absolute:
            case Unary::Real:
            case Unary::Conj:
                run_unary<C, C>(x, r, [](C v) { return v; });
                return;
            case Unary::Imag:
                run_unary<C, C>(x, r, [](C) { return false; });
                return;
            case Unary::Invert:
                run_unary<C, C>(x, r, [](C v) { return !v; });
                return;
            case Unary::IsNan:
            case Unary::IsInf:
                run_unary<C, bool>(x, r, [](C) { return false; });
                return;
            case Unary::IsFinite:
                run_unary<C, bool>(x, r, [](C) { return true; });
                return;
            default:
                undefined(name, x_in.dtype());
            }
        }
    });
    return r;
}

} // namespace pyst
