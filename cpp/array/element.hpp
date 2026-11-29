// SPDX-License-Identifier: MIT
/**
 * @file
 * Element types and scalar semantics shared by the kernels of cpp/array: type traits, the dtype
 * visitor, wrapping integer arithmetic, the nan test and the search for an element that matches
 * a predicate. Internal to cpp/array.
 */

#pragma once

#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "array/iterate.hpp"
#include "array/ndarray.hpp"
#include "base/dtype.hpp"

namespace pyst::detail {

template <class T>
inline constexpr bool is_complex_v = false;
template <class T>
inline constexpr bool is_complex_v<std::complex<T>> = true;

template <class T>
inline constexpr bool is_int_v = std::is_integral_v<T> && !std::is_same_v<T, bool>;

/**
 * Call `f.template operator()<T>()` with the C++ element type of `d`.
 *
 * @pre `d` is not `string` (which would get complex128).
 */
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
// Arithmetic that wraps for integers instead of overflowing (two's complement, conventions
// section 3); other types compute as usual.

template <class T>
T wrap_add(T x, T y) {
    if constexpr (is_int_v<T>) {
        using U = std::make_unsigned_t<T>;
        return static_cast<T>(static_cast<U>(static_cast<U>(x) + static_cast<U>(y)));
    } else {
        return x + y;
    }
}

template <class T>
T wrap_sub(T x, T y) {
    if constexpr (is_int_v<T>) {
        using U = std::make_unsigned_t<T>;
        return static_cast<T>(static_cast<U>(static_cast<U>(x) - static_cast<U>(y)));
    } else {
        return x - y;
    }
}

template <class T>
T wrap_mul(T x, T y) {
    if constexpr (is_int_v<T>) {
        // Types narrower than unsigned would promote to int, whose overflow is undefined.
        using U = std::make_unsigned_t<T>;
        using W = std::conditional_t<(sizeof(U) < sizeof(unsigned)), unsigned, U>;
        return static_cast<T>(
            static_cast<U>(static_cast<W>(static_cast<U>(x)) * static_cast<W>(static_cast<U>(y))));
    } else {
        return x * y;
    }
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

/**
 * True when some element of `a` (numeric) satisfies `pred`, called with the element in the C++
 * type of `a`'s own dtype. Blocks run in parallel for large arrays; once a block finds one, the
 * blocks that start later skip their elements. Each block tests all of its elements without
 * branching on them, so that contiguous runs vectorize.
 */
template <class Pred>
bool any_element(const NDArray& a, Pred pred) {
    return visit(a.dtype(), [&]<class T>() {
        constexpr std::int64_t kCost = 1;
        std::atomic<bool> found{false};
        strided_loop<1>(
            a.shape(), {a.data()}, {a.strides()},
            [&](std::int64_t, const std::array<char*, 1>& p, const std::array<std::int64_t, 1>& s,
                std::int64_t n) {
                if (found.load(std::memory_order_relaxed)) {
                    return;
                }
                bool any = false;
                if (s[0] == static_cast<std::int64_t>(sizeof(T))) {
                    const T* q = reinterpret_cast<const T*>(p[0]);
                    for (std::int64_t i = 0; i < n; ++i) {
                        any |= static_cast<bool>(pred(q[i]));
                    }
                } else {
                    for (std::int64_t i = 0; i < n; ++i) {
                        T v;
                        std::memcpy(&v, p[0] + i * s[0], sizeof(T));
                        any |= static_cast<bool>(pred(v));
                    }
                }
                if (any) {
                    found.store(true, std::memory_order_relaxed);
                }
            },
            kCost);
        return found.load();
    });
}

} // namespace pyst::detail
