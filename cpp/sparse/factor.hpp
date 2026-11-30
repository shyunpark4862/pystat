// SPDX-License-Identifier: MIT
/**
 * @file
 * Direct factorizations of sparse matrices (docs/design/sparse.md section 7): the Factor object,
 * its symbolic analysis, and the functions that use it.
 */

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <variant>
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

/** The kinds of factorization; their public names are given by factor_kind_name. */
enum class FactorKind { Cholesky, Ldlt, Lu, Qr, IncompleteLu, IncompleteCholesky };

/** The public name of a kind: "cholesky", "ldlt", "lu", "qr", "incomplete_lu" or
 * "incomplete_cholesky". */
const char* factor_kind_name(FactorKind kind);

/** The kind with the public name `name`, or nothing for an unknown name. */
std::optional<FactorKind> factor_kind_from_name(const std::string& name);

// The arrays of each kind besides Factor::values, documented in the file that computes them.
// to_arrays gives them in the order of the saved state; from_arrays takes that order back and
// throws ValueError when the number of arrays, their dimensions or their dtypes do not match
// (dtype is the factor's). Scalars are saved as one-element arrays.

/** Cholesky keeps its supernodal blocks in Factor::values only (cholesky.cpp). */
struct CholeskyParts {
    std::vector<NDArray> to_arrays() const;
    static CholeskyParts from_arrays(const std::vector<NDArray>& arrays, DType dtype);
};

/** LDL^H fronts and pivots, and a's values for iterative refinement (ldlt.cpp). */
struct LdltParts {
    NDArray front_ptr, idx, npiv, lptr, psize, d, e, a_values;
    // Derived from a_values and the symbolic analysis by derive_parts, not saved: a in the
    // factor's numbering as rows of both triangles (offsets, columns, values), for the residuals
    // of iterative refinement, and ||a||_inf.
    NDArray a_ptr, a_col, a_row_values;
    double a_norm = 0;

    std::vector<NDArray> to_arrays() const;
    static LdltParts from_arrays(const std::vector<NDArray>& arrays, DType dtype);
};

/** The unit lower and the upper factor by columns, the row pivoting, and the column order when
 * it differs from the analysis's (lu.cpp, lu_front.cpp). */
struct LuParts {
    NDArray Lp, Li, Lx, Up, Ui, Ux, pinv, q;

    std::vector<NDArray> to_arrays() const;
    static LuParts from_arrays(const std::vector<NDArray>& arrays, DType dtype);
};

/** The fronts of a multifrontal QR: their columns and rows, Householder vectors and rows of R,
 * and the shape of the factored matrix (qr.cpp). */
struct QrParts {
    NDArray front, cols_ptr, cols, rows_ptr, rows, h_ptr, vlen, tau, v_ptr, v, r_ptr, r;
    std::int64_t m = 0;
    bool transposed = false;

    std::vector<NDArray> to_arrays() const;
    static QrParts from_arrays(const std::vector<NDArray>& arrays, DType dtype);
};

/** ILU(0) factors on a's pattern, CSR (incomplete.cpp). */
struct IncompleteLuParts {
    NDArray indptr, indices, values, diag;

    std::vector<NDArray> to_arrays() const;
    static IncompleteLuParts from_arrays(const std::vector<NDArray>& arrays, DType dtype);
};

/** The IC(0) lower factor on a's pattern, CSR (incomplete.cpp). */
struct IncompleteCholeskyParts {
    NDArray indptr, indices, values;

    std::vector<NDArray> to_arrays() const;
    static IncompleteCholeskyParts from_arrays(const std::vector<NDArray>& arrays, DType dtype);
};

using FactorParts = std::variant<CholeskyParts, LdltParts, LuParts, QrParts, IncompleteLuParts,
                                 IncompleteCholeskyParts>;

/** A factorization: kind, dtype, the shared symbolic analysis and the numeric values. */
struct Factor {
    FactorKind kind = FactorKind::Cholesky;
    std::string ordering;
    std::int64_t rows = 0;
    std::int64_t cols = 0;
    DType dtype = DType::Float64;
    std::shared_ptr<const Symbolic> symbolic;
    NDArray values;
    // The arrays decided during the numeric phase; the alternative always matches kind.
    FactorParts parts;

    /** Stored entries of the factors. */
    std::int64_t nnz() const;
};

/** The arrays of a symbolic analysis in the order of the saved state: perm, super, rows_ptr,
 * rows, value_ptr, col_super, amap, aconj, a_indptr, a_indices, sparent, lptr, lrow, lsrc and
 * lconj. */
std::vector<NDArray> symbolic_to_arrays(const Symbolic& s);

/** The symbolic analysis of order n from symbolic_to_arrays's arrays; ValueError when their
 * number, dimensions or dtypes do not match. */
std::shared_ptr<Symbolic> symbolic_from_arrays(std::int64_t n, bool a_csr,
                                               const std::vector<NDArray>& arrays);

/** The arrays of f's parts in the order of the saved state. */
std::vector<NDArray> parts_to_arrays(const Factor& f);

/** The parts of a factor of `kind` and `dtype` from parts_to_arrays's arrays; ValueError when
 * they do not match. */
FactorParts parts_from_arrays(FactorKind kind, DType dtype, const std::vector<NDArray>& arrays);

/** Rebuild what f's parts derive from its saved arrays and its symbolic analysis, after a
 * numeric phase or a restore. */
void derive_parts(Factor& f);

/** Factor `a` (kind "cholesky" or "ldlt"; ordering "default", "amd" or "natural"). */
Factor factorize(const SparseMatrix& a, const std::string& kind, const std::string& ordering,
                 const char* function = "factorize");

/** ILU(0) (kind "lu") or IC(0) (kind "cholesky") on a's pattern, for preconditioning. */
Factor incomplete_factorize(const SparseMatrix& a, const std::string& kind);

/** A new factorization of a matrix with the same pattern, reusing the symbolic analysis. */
Factor refactorize(const Factor& f, const SparseMatrix& a);

/** The solution of a x = b (or a^H x = b, a^T x = b for real a) for b of shape (n,) or (n, k).
 */
NDArray factor_solve(const Factor& f, const NDArray& b, bool transpose);

/** sign and log|det| of the factored matrix as 0-d arrays. */
void factor_logdet(const Factor& f, NDArray& sign, NDArray& logabsdet);

} // namespace pyst::sparse
