// SPDX-License-Identifier: MIT
/**
 * @file
 * CSR and function maps (operator.hpp). The CSR product is csr_matvec (csr.hpp): rows are
 * independent sums in double precision, so its bits do not depend on the thread count.
 */

#include "linalg/operator.hpp"

#include <algorithm>
#include <complex>
#include <string>
#include <type_traits>

#include "base/error.hpp"
#include "linalg/csr.hpp"
#include "linalg/element.hpp"

namespace pyst::linalg {

LinearMap LinearMap::csr(std::int64_t rows, std::int64_t cols, DType dtype, NDArray indptr,
                         NDArray indices, NDArray values, NDArray t_indptr, NDArray t_indices,
                         NDArray t_values) {
    LinearMap m;
    m.rows = rows;
    m.cols = cols;
    m.dtype = dtype;
    detail::visit_float(dtype, [&]<class T>() {
        m.forward_ = [rows, indptr, indices, values](const void* x, void* y) {
            detail::csr_matvec(rows, reinterpret_cast<const std::int64_t*>(indptr.data()),
                               reinterpret_cast<const std::int32_t*>(indices.data()),
                               reinterpret_cast<const T*>(values.data()), static_cast<const T*>(x),
                               static_cast<T*>(y));
        };
        if (t_indptr.buffer()) {
            m.adjoint_ = [cols, t_indptr, t_indices, t_values](const void* x, void* y) {
                detail::csr_matvec<true>(cols,
                                         reinterpret_cast<const std::int64_t*>(t_indptr.data()),
                                         reinterpret_cast<const std::int32_t*>(t_indices.data()),
                                         reinterpret_cast<const T*>(t_values.data()),
                                         static_cast<const T*>(x), static_cast<T*>(y));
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
