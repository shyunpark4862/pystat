// SPDX-License-Identifier: MIT
/**
 * @file
 * The compressed sparse matrix (docs/design/sparse.md section 1): CSR or CSC storage in three
 * arrays, always in canonical form (sorted minor indices, no duplicates).
 */

#pragma once

#include <complex>
#include <cstdint>
#include <string>
#include <vector>

#include "array/ndarray.hpp"
#include "base/warnings.hpp"
#include "random/philox.hpp"

namespace pyst::sparse {

/** Largest extent of either dimension: minor indices are int32. */
inline constexpr std::int64_t kMaxExtent = (std::int64_t{1} << 31) - 1;

/**
 * A two-dimensional sparse matrix. `data` (any numeric dtype), `indices` (int32) and `indptr`
 * (int64, major + 1 entries) are one-dimensional and C-contiguous; line i of the major axis
 * (rows for CSR, columns for CSC) holds the stored values data[indptr[i]:indptr[i+1]] at minor
 * positions indices[indptr[i]:indptr[i+1]], strictly increasing.
 */
struct SparseMatrix {
    std::int64_t rows = 0;
    std::int64_t cols = 0;
    bool csr = true;
    NDArray data;
    NDArray indices;
    NDArray indptr;

    std::int64_t major() const { return csr ? rows : cols; }
    std::int64_t minor() const { return csr ? cols : rows; }
    std::int64_t nnz() const { return data.size(); }
    DType dtype() const { return data.dtype(); }

    const std::int64_t* ptr() const { return reinterpret_cast<const std::int64_t*>(indptr.data()); }
    const std::int32_t* idx() const {
        return reinterpret_cast<const std::int32_t*>(indices.data());
    }

    /** The transpose as a view: the same arrays with the other format. */
    SparseMatrix transposed() const { return {cols, rows, !csr, data, indices, indptr}; }
};

/**
 * Block boundaries over the major lines of a scatter kernel (products of CSC matrices and
 * reductions across the compressed axis), where each block adds into its own buffer of `width`
 * entries and the buffers are combined in block order. A block holds at least
 * max(2^18, 4 width) stored values, so the buffers stay below a quarter of the data and the
 * boundaries depend only on the matrix, never on the thread count.
 */
std::vector<std::int64_t> scatter_blocks(const std::int64_t* indptr, std::int64_t lines,
                                         std::int64_t width);

/** Run f.template operator()<T>() with T the element type of numeric dtype d. */
template <class F>
decltype(auto) visit_numeric(DType d, F&& f) {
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
    default:
        return f.template operator()<std::complex<double>>();
    }
}

/** Empty storage arrays (zeroed indptr) for a matrix of the given shape and nnz. */
SparseMatrix allocate(std::int64_t rows, std::int64_t cols, bool csr, DType d, std::int64_t nnz);

/** The other format of the same matrix (an O(nnz) stable transposition of the storage). */
SparseMatrix asformat(const SparseMatrix& a, bool csr);

/** A copy with values converted to dtype d by the casting rules. */
SparseMatrix astype(const SparseMatrix& a, DType d, WarningFlags& flags);

/** A deep copy. */
SparseMatrix copy(const SparseMatrix& a);

/** Check a shape for a sparse matrix (non-negative, below 2^31). */
void check_shape(std::int64_t rows, std::int64_t cols, const char* function);

/** "csr" or "csc" to the csr flag. */
bool parse_format(const std::string& format, const char* function);

/** The matrix from triplets; duplicates are summed in input order. `values` has one value per
 * triplet or a single value. */
SparseMatrix from_coordinates(const NDArray& rows, const NDArray& cols, const NDArray& values,
                              std::int64_t m, std::int64_t n, bool csr);

/** The matrix from compressed arrays, checked for canonical form. */
SparseMatrix from_components(const NDArray& values, const NDArray& indices, const NDArray& indptr,
                             std::int64_t m, std::int64_t n, bool csr);

/** The nonzero entries of a two-dimensional array. */
SparseMatrix from_dense(const NDArray& x, bool csr);

/** The dense C-contiguous array. */
NDArray to_dense(const SparseMatrix& a);

/** Rows, columns (int64) and values of the stored entries, in storage order. */
void coordinates(const SparseMatrix& a, NDArray& rows, NDArray& cols, NDArray& values);

/** The matrix with the given diagonals: row t of `diagonals` holds diagonal offsets[t] from its
 * first entry on. */
SparseMatrix from_diagonals(const NDArray& diagonals, const NDArray& offsets, std::int64_t m,
                            std::int64_t n, bool csr);

/** round(density m n) distinct uniform positions with values uniform on [0, 1). */
SparseMatrix random(std::int64_t m, std::int64_t n, double density, DType d, bool csr,
                    const random::Draws& draws);

} // namespace pyst::sparse
