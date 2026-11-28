// SPDX-License-Identifier: MIT
/**
 * @file
 * Direct factorizations of sparse matrices (docs/design/sparse.md section 7): the Factor object,
 * its symbolic analysis, and the functions that use it.
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "array/ndarray.hpp"
#include "sparse/matrix.hpp"

namespace pyst::sparse {

/** The symbolic analysis of a symmetric factorization: ordering, supernodes and their rows. */
struct Symbolic {
    std::int64_t n = 0;
    std::vector<std::int32_t> perm;      // new index -> original index
    std::vector<std::int64_t> super;     // first column of each supernode, and n
    std::vector<std::int64_t> rows_ptr;  // rows of supernode s: rows[rows_ptr[s] .. rows_ptr[s+1])
    std::vector<std::int32_t> rows;      // sorted; the supernode's own columns come first
    std::vector<std::int64_t> value_ptr; // dense block of s: nrow x ncol column-major
    std::vector<std::int32_t> col_super; // supernode of each column
    // Where each stored entry of the input goes: an offset into the values (or -1 for entries of
    // the upper triangle, which are not read), and whether it is conjugated on the way.
    std::vector<std::int64_t> amap;
    std::vector<char> aconj;
    // The supernode tree, and the lower triangle of the permuted matrix by columns (new
    // numbering): rows, the input entry each comes from, and whether it is conjugated.
    std::vector<std::int64_t> sparent;
    std::vector<std::int64_t> lptr;
    std::vector<std::int32_t> lrow;
    std::vector<std::int64_t> lsrc;
    std::vector<char> lconj;
    // The input pattern, for refactorize.
    bool a_csr = true;
    NDArray a_indptr;
    NDArray a_indices;

    std::int64_t supernodes() const { return static_cast<std::int64_t>(super.size()) - 1; }
};

/** A factorization: kind, dtype, the shared symbolic analysis and the numeric values. */
struct Factor {
    std::string kind;
    std::string ordering;
    std::int64_t rows = 0;
    std::int64_t cols = 0;
    DType dtype = DType::Float64;
    std::shared_ptr<const Symbolic> symbolic;
    NDArray values;
    // Arrays of kinds whose structure is decided during the numeric phase (ldlt: fronts and
    // pivots), in a fixed order documented by each kind.
    std::vector<NDArray> parts;

    /** Stored entries of the factors. */
    std::int64_t nnz() const;
};

/** Factor `a` (kind "cholesky" or "ldlt"; ordering "default", "amd" or "natural"). */
Factor factorize(const SparseMatrix& a, const std::string& kind, const std::string& ordering,
                 const char* function = "factorize");

/** ILU(0) (kind "lu") or IC(0) (kind "cholesky") on a's pattern, for preconditioning. */
Factor incomplete_factorize(const SparseMatrix& a, const std::string& kind);

/** A new factorization of a matrix with the same pattern, reusing the symbolic analysis. */
Factor refactorize(const Factor& f, const SparseMatrix& a);

/** The solution of a x = b (or a^T x = b) for b of shape (n,) or (n, k). */
NDArray factor_solve(const Factor& f, const NDArray& b, bool transpose);

/** sign and log|det| of the factored matrix as 0-d arrays. */
void factor_logdet(const Factor& f, NDArray& sign, NDArray& logabsdet);

} // namespace pyst::sparse
