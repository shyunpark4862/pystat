// SPDX-License-Identifier: MIT
/**
 * @file
 * CSR and function maps (operator.hpp). The CSR product runs rows in fixed blocks, one thread per
 * row, so its bits do not depend on the thread count.
 */

#include "linalg/operator.hpp"

#include <algorithm>
#include <complex>
#include <string>
#include <type_traits>

#include "base/error.hpp"
#include "base/thread_pool.hpp"

namespace pyst::linalg {

namespace {

/** f.template operator()<T>() for the floating dtype d. */
template <class F>
void visit_float(DType d, F&& f) {
    switch (d) {
    case DType::Float32:
        f.template operator()<float>();
        break;
    case DType::Complex64:
        f.template operator()<std::complex<float>>();
        break;
    case DType::Complex128:
        f.template operator()<std::complex<double>>();
        break;
    default:
        f.template operator()<double>();
    }
}

template <class T>
T conjugate(T v) {
    if constexpr (std::is_floating_point_v<T>) {
        return v;
    } else {
        return std::conj(v);
    }
}

/** y = a x (conj(a) x for `conj`) for CSR arrays of dtype T. */
template <class T>
void spmv(std::int64_t rows, const std::int64_t* p, const std::int32_t* ix, const T* v, const T* x,
          T* y, bool conj) {
    auto block = [&](std::int64_t lo, std::int64_t hi) {
        for (std::int64_t i = lo; i < hi; ++i) {
            T s{};
            if (conj) {
                for (std::int64_t t = p[i]; t < p[i + 1]; ++t) {
                    s += conjugate(v[t]) * x[ix[t]];
                }
            } else {
                for (std::int64_t t = p[i]; t < p[i + 1]; ++t) {
                    s += v[t] * x[ix[t]];
                }
            }
            y[i] = s;
        }
    };
    std::int64_t work = p[rows] + rows;
    if (work < (std::int64_t{1} << 16)) {
        block(0, rows);
        return;
    }
    std::int64_t per = std::max<std::int64_t>(1, (std::int64_t{1} << 15) * rows / work);
    parallel_for((rows + per - 1) / per,
                 [&](std::int64_t b) { block(b * per, std::min(rows, (b + 1) * per)); });
}

} // namespace

LinearMap LinearMap::csr(std::int64_t rows, std::int64_t cols, DType dtype, NDArray indptr,
                         NDArray indices, NDArray values, NDArray t_indptr, NDArray t_indices,
                         NDArray t_values) {
    LinearMap m;
    m.rows = rows;
    m.cols = cols;
    m.dtype = dtype;
    visit_float(dtype, [&]<class T>() {
        m.forward_ = [rows, indptr, indices, values](const void* x, void* y) {
            spmv(rows, reinterpret_cast<const std::int64_t*>(indptr.data()),
                 reinterpret_cast<const std::int32_t*>(indices.data()),
                 reinterpret_cast<const T*>(values.data()), static_cast<const T*>(x),
                 static_cast<T*>(y), false);
        };
        if (t_indptr.buffer()) {
            m.adjoint_ = [cols, t_indptr, t_indices, t_values](const void* x, void* y) {
                spmv(cols, reinterpret_cast<const std::int64_t*>(t_indptr.data()),
                     reinterpret_cast<const std::int32_t*>(t_indices.data()),
                     reinterpret_cast<const T*>(t_values.data()), static_cast<const T*>(x),
                     static_cast<T*>(y), true);
            };
        }
    });
    return m;
}

LinearMap LinearMap::function(std::int64_t rows, std::int64_t cols, DType dtype,
                              MapFunction forward, MapFunction adjoint) {
    LinearMap m;
    m.rows = rows;
    m.cols = cols;
    m.dtype = dtype;
    m.forward_ = std::move(forward);
    m.adjoint_ = std::move(adjoint);
    return m;
}

bool LinearMap::has_adjoint() const {
    return static_cast<bool>(adjoint_);
}

void LinearMap::check_type(std::size_t size, bool adjoint) const {
    if (size != static_cast<std::size_t>(info(dtype).itemsize)) {
        throw ValueError("LinearMap: applied with a buffer of another dtype than " +
                         std::string(info(dtype).name));
    }
    if (adjoint && !adjoint_) {
        throw TypeError("LinearOperator: the operator's adjoint is not available; give the "
                        "LinearOperator an rmatvec");
    }
}

} // namespace pyst::linalg
