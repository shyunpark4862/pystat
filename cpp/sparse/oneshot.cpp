// SPDX-License-Identifier: MIT
/**
 * @file
 * One-shot sparse solves (docs/design/sparse.md section 8).
 */

#include "sparse/oneshot.hpp"

#include <complex>
#include <limits>
#include <string>

#include "array/cast.hpp"
#include "base/error.hpp"
#include "sparse/factor.hpp"
#include "sparse/factor_detail.hpp"

namespace pyst::sparse {

namespace {

using namespace detail;

DType float_dtype(DType a, DType b) {
    DType d = promote(a, b).value_or(DType::Float64);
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

/** Row-oriented substitution with the lower (or upper) triangle of the CSR matrix t. */
template <class T>
void substitute(const SparseMatrix& t, const T* tv, T* x, std::int64_t k, bool lower, bool unit,
                const char* function) {
    std::int64_t n = t.rows;
    const std::int64_t* p = t.ptr();
    const std::int32_t* ix = t.idx();
    for (std::int64_t s = 0; s < n; ++s) {
        std::int64_t i = lower ? s : n - 1 - s;
        T diag = unit ? T(1) : T{};
        T* xi = x + i * k;
        for (std::int64_t q = p[i]; q < p[i + 1]; ++q) {
            std::int64_t j = ix[q];
            if (j == i) {
                if (!unit) {
                    diag = tv[q];
                }
            } else if (lower ? j < i : j > i) {
                const T* xj = x + j * k;
                for (std::int64_t c = 0; c < k; ++c) {
                    xi[c] -= tv[q] * xj[c];
                }
            }
        }
        if (diag == T{}) {
            throw LinAlgError(std::string(function) +
                              ": the triangular matrix is singular (zero "
                              "diagonal entry at " +
                              std::to_string(i) +
                              "); it has no unique solution, so for a least-squares solution use "
                              "iterative_least_squares");
        }
        if (!unit) {
            for (std::int64_t c = 0; c < k; ++c) {
                xi[c] /= diag;
            }
        }
    }
}

NDArray triangular(const SparseMatrix& a, const NDArray& b, bool lower, bool transpose, bool unit) {
    const char* function = "solve";
    // a^T is the transposed view: its lower triangle is a's upper one.
    SparseMatrix t = transpose ? a.transposed() : a;
    bool tri_lower = transpose ? !lower : lower;
    if (!t.csr) {
        t = asformat(t, true);
    }
    DType d = float_dtype(a.dtype(), b.dtype());
    WarningFlags ignored;
    NDArray x = cast(b.c_contiguous() ? b : b.copy(), d, ignored);
    if (x.data() == b.data()) {
        x = x.copy();
    }
    NDArray tv = cast(t.data, d, ignored);
    std::int64_t k = b.ndim() == 2 ? b.shape()[1] : 1;
    visit_float(d, [&]<class T>() {
        substitute<T>(t, reinterpret_cast<const T*>(tv.data()), reinterpret_cast<T*>(x.data()), k,
                      tri_lower, unit, function);
    });
    return x;
}

void check_b(const SparseMatrix& a, const NDArray& b, std::int64_t rows, const char* function) {
    if (b.ndim() != 1 && b.ndim() != 2) {
        throw ValueError(std::string(function) + ": b must have one or two dimensions, got " +
                         std::to_string(b.ndim()) + "; pass b of shape (n,) or (n, k)");
    }
    if (b.shape()[0] != rows) {
        throw ValueError(std::string(function) + ": b has " + std::to_string(b.shape()[0]) +
                         " rows, a has " + std::to_string(rows) + "; pass b with " +
                         std::to_string(rows) + " rows");
    }
    if (b.dtype() == DType::String) {
        throw TypeError(std::string(function) +
                        ": b must be numeric; convert numbers stored as text with "
                        "b.astype(pyst.float64)");
    }
    (void)a;
}

} // namespace

NDArray solve(const SparseMatrix& a, const NDArray& b, linalg::Structure structure, bool transpose,
              bool unit_diagonal) {
    const char* function = "solve";
    if (a.rows != a.cols) {
        throw ValueError("solve: a must be square, got (" + std::to_string(a.rows) + ", " +
                         std::to_string(a.cols) + "); use least_squares for rectangular systems");
    }
    check_b(a, b, a.rows, function);
    using linalg::Structure;
    if (structure == Structure::Lower || structure == Structure::Upper) {
        return triangular(a, b, structure == Structure::Lower, transpose, unit_diagonal);
    }
    if (unit_diagonal) {
        throw ValueError("solve: unit_diagonal applies to structure=\"lower\" or \"upper\" "
                         "only; pass one of these or omit unit_diagonal");
    }
    bool complex = a.dtype() == DType::Complex64 || a.dtype() == DType::Complex128;
    std::string kind = "lu";
    if (structure == Structure::PositiveDefinite) {
        kind = "cholesky";
    } else if (structure == Structure::Hermitian ||
               (structure == Structure::Symmetric && !complex)) {
        kind = "ldlt";
    }
    Factor f = factorize(a, kind, "default", "solve");
    return factor_solve(f, b, transpose);
}

NDArray least_squares(const SparseMatrix& a, const NDArray& b) {
    check_b(a, b, a.rows, "least_squares");
    Factor f = factorize(a, "qr", "default", "least_squares");
    return factor_solve(f, b, false);
}

void logdet(const SparseMatrix& a, NDArray& sign, NDArray& logabsdet) {
    if (a.rows != a.cols) {
        throw ValueError("logdet: a must be square, got (" + std::to_string(a.rows) + ", " +
                         std::to_string(a.cols) + "); pass an n x n matrix");
    }
    try {
        Factor f = factorize(a, "lu", "default", "logdet");
        factor_logdet(f, sign, logabsdet);
    } catch (const LinAlgError&) {
        // A singular matrix has determinant 0: sign 0 and log|det| = -inf, as for dense input.
        bool complex = a.dtype() == DType::Complex64 || a.dtype() == DType::Complex128;
        DType real = a.dtype() == DType::Float32 || a.dtype() == DType::Complex64 ? DType::Float32
                                                                                  : DType::Float64;
        WarningFlags ignored;
        NDArray z = NDArray::allocate(DType::Float64, {});
        *reinterpret_cast<double*>(z.data()) = 0.0;
        sign = cast(
            z, complex ? (real == DType::Float32 ? DType::Complex64 : DType::Complex128) : real,
            ignored);
        *reinterpret_cast<double*>(z.data()) = -std::numeric_limits<double>::infinity();
        logabsdet = cast(z, real, ignored);
    }
}

} // namespace pyst::sparse
