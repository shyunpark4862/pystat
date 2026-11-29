// SPDX-License-Identifier: MIT
/**
 * @file
 * Element types and dtypes of the floating-point kernels shared by pystat.linalg and
 * pystat.sparse: conjugation, the real and complex dtypes of a precision, and buffers to arrays.
 */

#pragma once

#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#include "array/ndarray.hpp"
#include "linalg/lapack.hpp"

namespace pyst::linalg::detail {

using lapack::Int;
using lapack::Real;

/** An index as a size, for subscripts of standard containers. */
inline std::size_t u(std::int64_t i) {
    return static_cast<std::size_t>(i);
}

// The bindings name the visitor as linalg::detail::visit_float.
using pyst::visit_float;

template <class T>
T conj_of(T v) {
    if constexpr (is_complex_v<T>) {
        return std::conj(v);
    } else {
        return v;
    }
}

/** Conjugate n values in place (nothing for real types). */
template <class T>
void conjugate(T* v, std::int64_t n) {
    if constexpr (is_complex_v<T>) {
        for (std::int64_t i = 0; i < n; ++i) {
            v[i] = std::conj(v[i]);
        }
    }
}

/** Whether all n values are finite: x - x is 0 exactly for finite x and nan otherwise. */
template <class T>
bool all_finite(const T* p, std::int64_t n) {
    using R = Real<T>;
    const R* r = reinterpret_cast<const R*>(p);
    std::int64_t count = is_complex_v<T> ? 2 * n : n;
    bool bad = false;
    for (std::int64_t i = 0; i < count; ++i) {
        bad |= !(r[i] - r[i] == R(0));
    }
    return !bad;
}

inline bool is_complex(DType d) {
    return d == DType::Complex64 || d == DType::Complex128;
}

/** Whether d is of single precision (float32 or complex64). */
inline bool is_single(DType d) {
    return d == DType::Float32 || d == DType::Complex64;
}

/** The computation dtype of a numeric dtype: floating dtypes stay, the others become float64. */
inline DType float_dtype(DType d) {
    switch (d) {
    case DType::Float32:
    case DType::Float64:
    case DType::Complex64:
    case DType::Complex128:
        return d;
    default:
        return DType::Float64;
    }
}

/** The real dtype of the precision of d: float32 for float32 and complex64, else float64. */
inline DType real_dtype(DType d) {
    return is_single(d) ? DType::Float32 : DType::Float64;
}

/** The complex dtype of the precision of d: complex64 for float32 and complex64, else
 * complex128. */
inline DType complex_dtype(DType d) {
    return is_single(d) ? DType::Complex64 : DType::Complex128;
}

/** The unit roundoff (machine epsilon) of the precision of d. */
inline double epsilon_of(DType d) {
    return is_single(d) ? static_cast<double>(std::numeric_limits<float>::epsilon())
                        : std::numeric_limits<double>::epsilon();
}

/** A one-dimensional array of dtype d holding a copy of v (d's element type must be V). */
template <class V>
NDArray to_array(const std::vector<V>& v, DType d) {
    NDArray a = NDArray::allocate(d, {static_cast<std::int64_t>(v.size())});
    if (!v.empty()) {
        std::memcpy(a.data(), v.data(), v.size() * sizeof(V));
    }
    return a;
}

} // namespace pyst::linalg::detail
