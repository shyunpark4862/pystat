// SPDX-License-Identifier: MIT
/**
 * @file
 * Krylov methods for linear systems and least squares (docs/design/sparse.md section 9). The
 * operator and the preconditioner are callbacks on one-dimensional arrays, so sparse, dense
 * and user-defined operators share the methods.
 */

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "array/ndarray.hpp"
#include "sparse/matrix.hpp"

namespace pyst::sparse {

/** A linear operator of the given shape and dtype: y = apply(x), and its adjoint if known. */
struct Operator {
    std::int64_t rows = 0;
    std::int64_t cols = 0;
    DType dtype = DType::Float64;
    std::function<NDArray(const NDArray&)> apply;
    std::function<NDArray(const NDArray&)> adjoint; // empty when not available
    std::optional<SparseMatrix> matrix;             // set for sparse matrices: products run inline
};

struct IterativeOptions {
    std::string method;
    std::optional<double> rtol;
    double atol = 0;
    std::optional<std::int64_t> max_iter;
    std::optional<std::int64_t> restart;
    NDArray x0; // empty for zero
    const Operator* preconditioner = nullptr;
};

struct IterativeResult {
    NDArray x;
    bool converged = false;
    std::int64_t iterations = 0;
    double residual_norm = 0;
};

/** cg, minres, gmres or bicgstab on a x = b. */
IterativeResult iterative_solve(const Operator& a, const NDArray& b, const IterativeOptions& o);

/** LSMR on min ||a x - b||^2 + damp^2 ||x||^2. */
IterativeResult lsmr(const Operator& a, const NDArray& b, double damp, std::optional<double> rtol,
                     std::optional<double> normal_rtol, std::optional<std::int64_t> max_iter,
                     const NDArray& x0);

} // namespace pyst::sparse
