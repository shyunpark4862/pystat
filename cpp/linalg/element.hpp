// SPDX-License-Identifier: MIT
/**
 * @file
 * Element types and dtypes of the floating-point kernels shared by pystat.linalg and
 * pystat.sparse: dispatch from a dtype to its element type, conjugation, the real and complex
 * dtypes of a precision, and buffers to arrays.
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
using lapack::kComplex;
using lapack::Real;

/** An index as a size, for subscripts of standard containers. */
inline std::size_t u(std::int64_t i) {
    return static_cast<std::size_t>(i);
}

/**
 * Call f.template operator()<T>() with T the element type of the floating dtype d; any other
 * dtype calls it with double (callers convert such input to float64 first).
 */
template <class F>
decltype(auto) visit_float(DType d, F&& f) {
    switch (d) {
    case DType::Float32:
        return f.template operator()<float>();
    case DType::Complex64:
        return f.template operator()<std::complex<float>>();
    case DType::Complex128:
        return f.template operator()<std::complex<double>>();
    default:
        return f.template operator()<double>();
    }
}

/** The dtype of the element type T (float, double or their complex types). */
template <class T>
constexpr DType dtype_of() {
    if constexpr (std::is_same_v<T, float>) {
        return DType::Float32;
    } else if constexpr (std::is_same_v<T, double>) {
        return DType::Float64;
    } else if constexpr (std::is_same_v<T, std::complex<float>>) {
        return DType::Complex64;
    } else {
        return DType::Complex128;
    }
}

template <class T>
T conj_of(T v) {
    if constexpr (kComplex<T>) {
        return std::conj(v);
    } else {
        return v;
    }
}

/** Conjugate n values in place (nothing for real types). */
template <class T>
void conjugate(T* v, std::int64_t n) {
    if constexpr (kComplex<T>) {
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
    std::int64_t count = kComplex<T> ? 2 * n : n;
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
