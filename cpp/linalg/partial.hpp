// SPDX-License-Identifier: MIT
/**
 * @file
 * Truncated decompositions of large matrices given through products (docs/design/linalg.md
 * section 9): partial_eigh (thick-restart Lanczos), partial_eig (Krylov-Schur) and partial_svd
 * (thick-restart Golub-Kahan-Lanczos bidiagonalization, or randomized range finding).
 */

#pragma once

#include <complex>
#include <cstdint>
#include <optional>
#include <string>

#include "array/ndarray.hpp"
#include "linalg/operator.hpp"
#include "random/philox.hpp"

namespace pyst::linalg {

struct PartialOptions {
    std::int64_t k = 1;
    std::string which;
    std::optional<double> tol;
    std::optional<std::int64_t> max_iter;
    NDArray v0; // empty: a random start vector from `draws`
    random::Draws draws;
    DType precision = DType::Float64; // the input's precision, for the default tolerance
    // Shift-invert: the operator is (a - sigma I)^-1 and eigenvalues map back as sigma + 1/theta.
    bool shift_invert = false;
    std::complex<double> sigma = 0;
    // The public function, for messages.
    const char* function = "partial_eig";
};

struct PartialResult {
    NDArray w; // eigenvalues or singular values
    NDArray v; // eigenvectors (columns) or right singular vectors as rows of vh
    NDArray u; // left singular vectors (partial_svd)
    bool converged = false;
};

/** ValueError unless 1 <= k <= n (n the order, or the smaller dimension for partial_svd). */
void check_k(std::int64_t k, std::int64_t n, const char* function);

/** k eigenpairs of a Hermitian operator. */
PartialResult partial_eigh(const Operator& a, const PartialOptions& o);

/** k eigenpairs of a general operator. */
PartialResult partial_eig(const Operator& a, const PartialOptions& o);

/** k singular triplets: method "lanczos" (needs the adjoint) or "randomized". */
PartialResult partial_svd(const Operator& a, const PartialOptions& o, const std::string& method,
                          std::int64_t oversamples, std::int64_t power_iterations);

} // namespace pyst::linalg
