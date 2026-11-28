// SPDX-License-Identifier: MIT
/**
 * @file
 * The block 1-norm estimator (Higham and Tisseur 2000) and the action of the matrix exponential
 * (Al-Mohy and Higham 2011) on operators (docs/design/sparse.md section 9).
 */

#pragma once

#include <complex>
#include <cstdint>
#include <optional>
#include <vector>

#include "array/ndarray.hpp"
#include "linalg/operator.hpp"

namespace pyst::sparse {

/** An estimate of ||a||_1 from products with a and a^H; never larger than the norm. */
double one_norm_estimate(const linalg::Operator& a, std::int64_t blocks);

/** What the caller knows about a: the mean of its diagonal and the 1-norm of a - mu I. */
struct ExpmShift {
    std::complex<double> mu = 0;
    std::optional<double> norm1; // empty: estimated from products
};

/**
 * exp(t a) @ b for b of shape (n,) or (n, k). With `times`, the result has a leading axis of
 * len(times), computed by steps between the sorted times. Computed in float64 or complex128 and
 * returned in `out`.
 */
NDArray expm_multiply(const linalg::Operator& a, const NDArray& b, double t,
                      const std::vector<double>* times, const ExpmShift& shift, DType out);

} // namespace pyst::sparse
