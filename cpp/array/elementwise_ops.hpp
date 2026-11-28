// SPDX-License-Identifier: MIT
/**
 * @file
 * Scalar semantics shared by the element-wise kernel families, and the lookup functions of their
 * loop tables. Internal to cpp/array.
 */

#pragma once

#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "array/elementwise.hpp"
#include "array/loops.hpp"

namespace pyst::detail {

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

/** True for nan, and for complex values with a nan part. */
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

// ---------------------------------------------------------------------------------------------
// Loop tables of the kernel families, one translation unit each. A null result means that the
// operation is not defined for the compute dtype.

/** Add, Subtract, Multiply, TrueDivide, FloorDivide, Remainder and Power (elementwise_arith). */
const BinaryLoop* arithmetic_loop(Binary op, DType compute);

/** Atan2, Hypot, CopySign and NextAfter (elementwise_arith). */
const BinaryLoop* function_loop(Binary op, DType compute);

/** The comparisons, Maximum and Minimum, and the bitwise operations (elementwise_compare). */
const BinaryLoop* comparison_loop(Binary op, DType compute, NanPolicy nan);

/** Unary operations on bool, integer and real dtypes (elementwise_unary). */
const UnaryLoop* real_unary_loop(Unary op, DType compute);

/** Unary operations on complex dtypes (elementwise_unary_complex). */
const UnaryLoop* complex_unary_loop(Unary op, DType compute);

} // namespace pyst::detail
