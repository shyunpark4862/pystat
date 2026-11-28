// SPDX-License-Identifier: MIT
/**
 * @file
 * Incomplete factorizations on the matrix's own pattern, for preconditioning
 * (docs/design/sparse.md section 9): ILU(0) and IC(0), serial in row order.
 *
 * IncompleteLuParts, in the order of the saved state: indptr (int64), indices (int32), values (L
 * strictly below the diagonal with unit diagonal implied, U on and above it, CSR with sorted
 * rows), diag (int64, position of each diagonal entry). IncompleteCholeskyParts: indptr, indices,
 * values (the lower factor L, CSR, the diagonal last in each row). The factor's values are
 * empty.
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <vector>

#include "array/cast.hpp"
#include "base/error.hpp"
#include "sparse/factor.hpp"
#include "sparse/factor_detail.hpp"

namespace pyst::sparse::detail {

namespace {

template <class T>
NDArray to_ndarray(const std::vector<T>& v, DType d) {
    NDArray a = NDArray::allocate(d, {static_cast<std::int64_t>(v.size())});
    if (!v.empty()) {
        std::memcpy(a.data(), v.data(), v.size() * sizeof(T));
    }
    return a;
}

template <class T>
const T* data_of(const NDArray& a) {
    return reinterpret_cast<const T*>(a.data());
}

template <class T>
void ilu0(const SparseMatrix& a, Factor& out, const char* function) {
    std::int64_t n = a.rows;
    std::vector<std::int64_t> ptr(a.ptr(), a.ptr() + n + 1);
    std::vector<std::int32_t> idx(a.idx(), a.idx() + a.nnz());
    std::vector<T> v(reinterpret_cast<const T*>(a.data.data()),
                     reinterpret_cast<const T*>(a.data.data()) + a.nnz());
    std::vector<std::int64_t> diag(u(n), -1);
    for (std::int64_t i = 0; i < n; ++i) {
        for (std::int64_t t = ptr[u(i)]; t < ptr[u(i + 1)]; ++t) {
            if (idx[u(t)] == i) {
                diag[u(i)] = t;
            }
        }
        if (diag[u(i)] < 0) {
            throw LinAlgError(std::string(function) + ": row " + std::to_string(i) +
                              " has no stored diagonal entry; ILU(0) keeps a's pattern, so the "
                              "store every diagonal entry of 'a'");
        }
    }
    std::vector<std::int64_t> where(u(n), -1);
    for (std::int64_t i = 0; i < n; ++i) {
        for (std::int64_t t = ptr[u(i)]; t < ptr[u(i + 1)]; ++t) {
            where[u(idx[u(t)])] = t;
        }
        for (std::int64_t t = ptr[u(i)]; t < ptr[u(i + 1)] && idx[u(t)] < i; ++t) {
            std::int64_t k = idx[u(t)];
            T pivot = v[u(diag[u(k)])];
            if (pivot == T{}) {
                throw LinAlgError(std::string(function) + ": zero pivot at row " +
                                  std::to_string(k) +
                                  " of ILU(0); shift the diagonal, or factor exactly with "
                                  "factorize(a, kind=\"lu\"), which pivots");
            }
            v[u(t)] /= pivot;
            T lik = v[u(t)];
            for (std::int64_t q = diag[u(k)] + 1; q < ptr[u(k + 1)]; ++q) {
                std::int64_t w = where[u(idx[u(q)])];
                if (w >= 0) {
                    v[u(w)] -= lik * v[u(q)];
                }
            }
        }
        for (std::int64_t t = ptr[u(i)]; t < ptr[u(i + 1)]; ++t) {
            where[u(idx[u(t)])] = -1;
        }
        if (v[u(diag[u(i)])] == T{}) {
            throw LinAlgError(std::string(function) + ": zero pivot at row " + std::to_string(i) +
                              " of ILU(0); shift the diagonal, or factor exactly with "
                              "factorize(a, kind=\"lu\"), which pivots");
        }
    }
    out.values = NDArray::allocate(out.dtype, {0});
    out.parts = IncompleteLuParts{.indptr = to_ndarray(ptr, DType::Int64),
                                  .indices = to_ndarray(idx, DType::Int32),
                                  .values = to_ndarray(v, out.dtype),
                                  .diag = to_ndarray(diag, DType::Int64)};
}

template <class T>
void ic0(const SparseMatrix& a, Factor& out, const char* function) {
    std::int64_t n = a.rows;
    // The lower triangle (j <= i) by rows.
    std::vector<std::int64_t> ptr{0};
    std::vector<std::int32_t> idx;
    std::vector<T> v;
    const T* av = reinterpret_cast<const T*>(a.data.data());
    for (std::int64_t i = 0; i < n; ++i) {
        bool has_diag = false;
        for (std::int64_t t = a.ptr()[i]; t < a.ptr()[i + 1]; ++t) {
            std::int64_t j = a.idx()[t];
            if (j <= i) {
                idx.push_back(static_cast<std::int32_t>(j));
                v.push_back(av[t]);
                has_diag = has_diag || j == i;
            }
        }
        if (!has_diag) {
            throw LinAlgError(std::string(function) + ": row " + std::to_string(i) +
                              " has no stored diagonal entry, and IC(0) keeps the pattern of 'a'; "
                              "store every diagonal entry of 'a'");
        }
        ptr.push_back(static_cast<std::int64_t>(idx.size()));
    }
    // Row i: l_ik = (a_ik - sum_{j<k} l_ij conj(l_kj)) / l_kk, l_ii = sqrt(a_ii - sum |l_ij|^2),
    // on the pattern of a's lower triangle.
    std::vector<std::int64_t> where(u(n), -1);
    for (std::int64_t i = 0; i < n; ++i) {
        std::int64_t s = ptr[u(i)], e = ptr[u(i + 1)];
        for (std::int64_t t = s; t < e; ++t) {
            where[u(idx[u(t)])] = t;
        }
        for (std::int64_t t = s; t < e - 1; ++t) {
            std::int64_t k = idx[u(t)];
            T sum = v[u(t)];
            // Entries j < k of row k against row i.
            for (std::int64_t q = ptr[u(k)]; q < ptr[u(k + 1)] - 1; ++q) {
                std::int64_t w = where[u(idx[u(q)])];
                if (w >= 0 && w < t) {
                    sum -= v[u(w)] * conj_of(v[u(q)]);
                }
            }
            v[u(t)] = sum / v[u(ptr[u(k + 1)] - 1)];
        }
        lp::Real<T> d = std::real(v[u(e - 1)]);
        for (std::int64_t t = s; t < e - 1; ++t) {
            d -= std::norm(v[u(t)]);
        }
        if (!(d > 0)) {
            throw LinAlgError(std::string(function) + ": IC(0) breaks down at row " +
                              std::to_string(i) +
                              " (the matrix is not positive definite, or not enough so for its "
                              "pattern); use kind=\"lu\" or shift the diagonal");
        }
        v[u(e - 1)] = T(std::sqrt(d));
        for (std::int64_t t = s; t < e; ++t) {
            where[u(idx[u(t)])] = -1;
        }
    }
    out.values = NDArray::allocate(out.dtype, {0});
    out.parts = IncompleteCholeskyParts{.indptr = to_ndarray(ptr, DType::Int64),
                                        .indices = to_ndarray(idx, DType::Int32),
                                        .values = to_ndarray(v, out.dtype)};
}

template <class T, class B>
void solve_ilu(const Factor& f, B* y, std::int64_t k, bool transpose) {
    std::int64_t n = f.rows;
    const IncompleteLuParts& parts = std::get<IncompleteLuParts>(f.parts);
    const std::int64_t* p = data_of<std::int64_t>(parts.indptr);
    const std::int32_t* ix = data_of<std::int32_t>(parts.indices);
    const T* v = data_of<T>(parts.values);
    const std::int64_t* dg = data_of<std::int64_t>(parts.diag);
    auto row = [&](std::int64_t i) {
        return y + i * k;
    };
    if (!transpose) {
        for (std::int64_t i = 0; i < n; ++i) {
            B* yi = row(i);
            for (std::int64_t t = p[i]; t < dg[i]; ++t) {
                B l = widen<B>(v[t]);
                const B* yj = row(ix[t]);
                for (std::int64_t c = 0; c < k; ++c) {
                    yi[c] -= l * yj[c];
                }
            }
        }
        for (std::int64_t i = n - 1; i >= 0; --i) {
            B* yi = row(i);
            for (std::int64_t t = dg[i] + 1; t < p[i + 1]; ++t) {
                B w = widen<B>(v[t]);
                const B* yj = row(ix[t]);
                for (std::int64_t c = 0; c < k; ++c) {
                    yi[c] -= w * yj[c];
                }
            }
            B d = widen<B>(v[dg[i]]);
            for (std::int64_t c = 0; c < k; ++c) {
                yi[c] /= d;
            }
        }
        return;
    }
    // a^T ~ U^T L^T: U^T forward by columns of U (rows of the stored matrix), then L^T backward.
    for (std::int64_t i = 0; i < n; ++i) {
        B* yi = row(i);
        B d = widen<B>(v[dg[i]]);
        for (std::int64_t c = 0; c < k; ++c) {
            yi[c] /= d;
        }
        for (std::int64_t t = dg[i] + 1; t < p[i + 1]; ++t) {
            B w = widen<B>(v[t]);
            B* yj = row(ix[t]);
            for (std::int64_t c = 0; c < k; ++c) {
                yj[c] -= w * yi[c];
            }
        }
    }
    for (std::int64_t i = n - 1; i >= 0; --i) {
        const B* yi = row(i);
        for (std::int64_t t = p[i]; t < dg[i]; ++t) {
            B l = widen<B>(v[t]);
            B* yj = row(ix[t]);
            for (std::int64_t c = 0; c < k; ++c) {
                yj[c] -= l * yi[c];
            }
        }
    }
}

template <class T, class B>
void solve_ic(const Factor& f, B* y, std::int64_t k) {
    std::int64_t n = f.rows;
    const IncompleteCholeskyParts& parts = std::get<IncompleteCholeskyParts>(f.parts);
    const std::int64_t* p = data_of<std::int64_t>(parts.indptr);
    const std::int32_t* ix = data_of<std::int32_t>(parts.indices);
    const T* v = data_of<T>(parts.values);
    auto row = [&](std::int64_t i) {
        return y + i * k;
    };
    for (std::int64_t i = 0; i < n; ++i) {
        B* yi = row(i);
        for (std::int64_t t = p[i]; t < p[i + 1] - 1; ++t) {
            B l = widen<B>(v[t]);
            const B* yj = row(ix[t]);
            for (std::int64_t c = 0; c < k; ++c) {
                yi[c] -= l * yj[c];
            }
        }
        B d = widen<B>(v[p[i + 1] - 1]);
        for (std::int64_t c = 0; c < k; ++c) {
            yi[c] /= d;
        }
    }
    for (std::int64_t i = n - 1; i >= 0; --i) {
        B* yi = row(i);
        B d = widen<B>(conj_of(v[p[i + 1] - 1]));
        for (std::int64_t c = 0; c < k; ++c) {
            yi[c] /= d;
        }
        for (std::int64_t t = p[i]; t < p[i + 1] - 1; ++t) {
            B l = widen<B>(conj_of(v[t]));
            B* yj = row(ix[t]);
            for (std::int64_t c = 0; c < k; ++c) {
                yj[c] -= l * yi[c];
            }
        }
    }
}

} // namespace

void incomplete_numeric(Factor& out, const SparseMatrix& a_in, const char* function) {
    SparseMatrix a = a_in.csr ? a_in : asformat(a_in, true);
    if (a.dtype() != out.dtype) {
        WarningFlags ignored;
        a = astype(a, out.dtype, ignored);
    }
    visit_float(out.dtype, [&]<class T>() {
        if (out.kind == FactorKind::IncompleteLu) {
            ilu0<T>(a, out, function);
        } else {
            ic0<T>(a, out, function);
        }
    });
}

void incomplete_solve(const Factor& f, NDArray& work, std::int64_t k, bool transpose) {
    visit_float(f.dtype, [&]<class T>() {
        visit_float(work.dtype(), [&]<class B>() {
            if constexpr ((kIsComplex<B> || !kIsComplex<T>) &&
                          sizeof(lp::Real<B>) >= sizeof(lp::Real<T>)) {
                B* y = reinterpret_cast<B*>(work.data());
                if (f.kind == FactorKind::IncompleteLu) {
                    solve_ilu<T, B>(f, y, k, transpose);
                } else {
                    solve_ic<T, B>(f, y, k);
                }
            }
        });
    });
}

std::int64_t incomplete_nnz(const Factor& f) {
    return f.kind == FactorKind::IncompleteLu
               ? std::get<IncompleteLuParts>(f.parts).indices.size()
               : std::get<IncompleteCholeskyParts>(f.parts).indices.size();
}

} // namespace pyst::sparse::detail
