// SPDX-License-Identifier: MIT
/**
 * @file
 * Multifrontal LU with threshold partial pivoting on the symmetric analysis of a + a^T
 * (docs/design/sparse.md section 7), for matrices whose pattern is nearly symmetric.
 *
 * Each supernode of the elimination tree of a + a^T is a dense square front: its columns and
 * rows (fully summed) and the rows below them, column-major. The front gathers the entries of a
 * in its columns and rows and the contribution blocks of its children (extend-add), eliminates
 * its fully summed columns, and passes the Schur complement of the rest up the tree. The pivot
 * of a column is the entry of largest magnitude among the fully summed rows (the first on
 * ties), accepted when it is at least kThreshold times the largest magnitude in the whole
 * column; a column without an acceptable pivot is delayed, with a row, to the parent front,
 * where it is fully summed again (Duff and Reid 1983). A root cannot delay: there the
 * factorization stops and the caller takes the Gilbert-Peierls path. The fully summed panel is
 * eliminated in blocks of columns; the rest of the front is updated by triangular solves and
 * matrix products (BLAS-3, Accelerate). Serial, so the result does not depend on the thread
 * count.
 *
 * The factors are written in the format of lu.cpp (LuParts): L by columns with the rows as
 * pivot positions, U by columns with the diagonal last, pinv, and q, the column eliminated at
 * each position (delays reorder the analysis's columns).
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <vector>

#include <Accelerate/Accelerate.h>

#include "array/cast.hpp"
#include "sparse/factor.hpp"
#include "sparse/factor_detail.hpp"

namespace pyst::sparse::detail {

namespace {

/** A pivot must be at least this fraction of the largest magnitude in its column (Duff, Erisman
 * and Reid, Direct Methods for Sparse Matrices, 1986, section 7.8: growth per step at most
 * 1 + 1/kThreshold). 1 is partial pivoting, as in the column-by-column factorization: smaller
 * values were measured to lose up to 5 n eps of backward error on convection-diffusion grids
 * of 90 000 rows (0.1), against 0.04 n eps here. */
constexpr double kThreshold = 1.0;

/** Fully summed columns eliminated together before the rest of the panel is updated. */
constexpr std::int64_t kPanel = 32;

/** c (m x n) -= a (m x k) b (k x n), column-major. */
template <class T>
void gemm_minus(std::int64_t m, std::int64_t n, std::int64_t k, const T* a, std::int64_t lda,
                const T* b, std::int64_t ldb, T* c, std::int64_t ldc) {
    if (m == 0 || n == 0 || k == 0) {
        return;
    }
    if (m * n * k < 4096) {
        for (std::int64_t j = 0; j < n; ++j) {
            for (std::int64_t p = 0; p < k; ++p) {
                T v = b[p + j * ldb];
                if (v == T{}) {
                    continue;
                }
                for (std::int64_t i = 0; i < m; ++i) {
                    c[i + j * ldc] -= a[i + p * lda] * v;
                }
            }
        }
        return;
    }
    auto M = static_cast<int>(m), N = static_cast<int>(n), K = static_cast<int>(k);
    auto LA = static_cast<int>(lda), LB = static_cast<int>(ldb), LC = static_cast<int>(ldc);
    if constexpr (std::is_same_v<T, double>) {
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, M, N, K, -1.0, a, LA, b, LB, 1.0, c,
                    LC);
    } else if constexpr (std::is_same_v<T, float>) {
        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, M, N, K, -1.0f, a, LA, b, LB, 1.0f,
                    c, LC);
    } else if constexpr (std::is_same_v<T, std::complex<double>>) {
        T minus(-1), one(1);
        cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, M, N, K, &minus, a, LA, b, LB, &one,
                    c, LC);
    } else {
        T minus(-1), one(1);
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, M, N, K, &minus, a, LA, b, LB, &one,
                    c, LC);
    }
}

/** b (m x n) = l^-1 b for unit lower triangular l (m x m), column-major. */
template <class T>
void trsm_unit_lower(std::int64_t m, std::int64_t n, const T* l, std::int64_t ldl, T* b,
                     std::int64_t ldb) {
    if (m == 0 || n == 0) {
        return;
    }
    if (m * m * n < 4096) {
        for (std::int64_t j = 0; j < n; ++j) {
            T* x = b + j * ldb;
            for (std::int64_t p = 0; p < m; ++p) {
                T v = x[p];
                if (v == T{}) {
                    continue;
                }
                for (std::int64_t i = p + 1; i < m; ++i) {
                    x[i] -= l[i + p * ldl] * v;
                }
            }
        }
        return;
    }
    auto M = static_cast<int>(m), N = static_cast<int>(n);
    auto LL = static_cast<int>(ldl), LB = static_cast<int>(ldb);
    if constexpr (std::is_same_v<T, double>) {
        cblas_dtrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit, M, N, 1.0, l, LL,
                    b, LB);
    } else if constexpr (std::is_same_v<T, float>) {
        cblas_strsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit, M, N, 1.0f, l,
                    LL, b, LB);
    } else if constexpr (std::is_same_v<T, std::complex<double>>) {
        T one(1);
        cblas_ztrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit, M, N, &one, l,
                    LL, b, LB);
    } else {
        T one(1);
        cblas_ctrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit, M, N, &one, l,
                    LL, b, LB);
    }
}

template <class T>
NDArray to_ndarray(const std::vector<T>& v, DType d) {
    NDArray a = NDArray::allocate(d, {static_cast<std::int64_t>(v.size())});
    if (!v.empty()) {
        std::memcpy(a.data(), v.data(), v.size() * sizeof(T));
    }
    return a;
}

template <class T>
bool factor_fronts(const Symbolic& s, const SparseMatrix& a, const T* av, Factor& out) {
    using R = lp::Real<T>;
    std::int64_t n = s.n;
    std::int64_t ns = s.supernodes();
    const std::vector<std::int32_t>& perm = s.perm;
    std::vector<std::int32_t> inv(u(n));
    for (std::int64_t k = 0; k < n; ++k) {
        inv[u(perm[u(k)])] = static_cast<std::int32_t>(k);
    }
    // The entries of a by the supernode that assembles them: the one holding the smaller of
    // their two new indices.
    std::vector<std::int64_t> entry_ptr(u(ns + 1), 0);
    std::vector<std::int64_t> entry_src(u(a.nnz()));
    const std::int64_t* ap = a.ptr();
    const std::int32_t* ai = a.idx();
    auto owner = [&](std::int64_t line, std::int64_t t) {
        std::int64_t i = inv[u(a.csr ? line : ai[t])];
        std::int64_t j = inv[u(a.csr ? ai[t] : line)];
        return s.col_super[u(std::min(i, j))];
    };
    for (std::int64_t line = 0; line < a.major(); ++line) {
        for (std::int64_t t = ap[line]; t < ap[line + 1]; ++t) {
            ++entry_ptr[u(owner(line, t) + 1)];
        }
    }
    std::partial_sum(entry_ptr.begin(), entry_ptr.end(), entry_ptr.begin());
    std::vector<std::int32_t> entry_row(u(a.nnz())), entry_col(u(a.nnz()));
    {
        std::vector<std::int64_t> next(entry_ptr.begin(), entry_ptr.end() - 1);
        for (std::int64_t line = 0; line < a.major(); ++line) {
            for (std::int64_t t = ap[line]; t < ap[line + 1]; ++t) {
                std::int64_t q = next[u(owner(line, t))]++;
                entry_row[u(q)] = inv[u(a.csr ? line : ai[t])];
                entry_col[u(q)] = inv[u(a.csr ? ai[t] : line)];
                entry_src[u(q)] = t;
            }
        }
    }
    std::vector<std::vector<std::int64_t>> kids(u(ns));
    for (std::int64_t k = 0; k < ns; ++k) {
        if (s.sparent[u(k)] >= 0) {
            kids[u(s.sparent[u(k)])].push_back(k);
        }
    }
    // The contribution block of a front: its unpivoted fully summed rows and columns (delayed
    // to the parent) followed by the rest of its rows, the Schur complement on them.
    struct Block {
        std::vector<T> values; // rows.size() x cols.size(), column-major
        std::vector<std::int32_t> rows, cols;
        std::int64_t delayed = 0;
    };
    std::vector<Block> cb(u(ns));
    std::vector<std::int32_t> row_pos(u(n), -1), col_pos(u(n), -1);
    std::vector<T> front;
    std::vector<std::int32_t> row_id, col_id, local_row, local_col;
    // L by columns with original rows (mapped to pivot positions at the end), U by rows with the
    // columns in the analysis numbering (mapped to positions at the end).
    std::vector<std::int64_t> Lp{0};
    std::vector<std::int32_t> Li;
    std::vector<T> Lx;
    std::vector<std::int64_t> Urow_ptr{0};
    std::vector<std::int32_t> Ucol;
    std::vector<T> Uval;
    std::vector<std::int32_t> pinv(u(n), -1);
    std::vector<std::int32_t> step_of_col(u(n), -1);
    std::vector<std::int32_t> q(u(n), -1);
    std::int64_t step = 0;
    for (std::int64_t sn = 0; sn < ns; ++sn) {
        std::int64_t f = s.super[u(sn)];
        std::int64_t own = s.super[u(sn + 1)] - f;
        const std::int32_t* rows = s.rows.data() + s.rows_ptr[u(sn)];
        std::int64_t m0 = s.rows_ptr[u(sn + 1)] - s.rows_ptr[u(sn)];
        // Rows and columns of the front: its own (fully summed) ones, those delayed by its
        // children (fully summed here too), then the rest of the analysis rows.
        row_id.assign(rows, rows + own);
        col_id.assign(rows, rows + own);
        for (std::int64_t c : kids[u(sn)]) {
            const Block& b = cb[u(c)];
            row_id.insert(row_id.end(), b.rows.begin(), b.rows.begin() + b.delayed);
            col_id.insert(col_id.end(), b.cols.begin(), b.cols.begin() + b.delayed);
        }
        auto nfs = static_cast<std::int64_t>(row_id.size());
        row_id.insert(row_id.end(), rows + own, rows + m0);
        col_id.insert(col_id.end(), rows + own, rows + m0);
        auto m = static_cast<std::int64_t>(row_id.size());
        for (std::int64_t r = 0; r < m; ++r) {
            row_pos[u(row_id[u(r)])] = static_cast<std::int32_t>(r);
            col_pos[u(col_id[u(r)])] = static_cast<std::int32_t>(r);
        }
        front.assign(u(m * m), T{});
        T* F = front.data();
        for (std::int64_t e = entry_ptr[u(sn)]; e < entry_ptr[u(sn + 1)]; ++e) {
            F[row_pos[u(entry_row[u(e)])] + col_pos[u(entry_col[u(e)])] * m] += av[entry_src[u(e)]];
        }
        for (std::int64_t c : kids[u(sn)]) {
            Block& b = cb[u(c)];
            auto mr = static_cast<std::int64_t>(b.rows.size());
            auto mc = static_cast<std::int64_t>(b.cols.size());
            local_row.resize(u(mr));
            for (std::int64_t r = 0; r < mr; ++r) {
                local_row[u(r)] = row_pos[u(b.rows[u(r)])];
            }
            for (std::int64_t j = 0; j < mc; ++j) {
                T* col = F + static_cast<std::int64_t>(col_pos[u(b.cols[u(j)])]) * m;
                const T* src = b.values.data() + j * mr;
                for (std::int64_t r = 0; r < mr; ++r) {
                    col[local_row[u(r)]] += src[r];
                }
            }
            std::vector<T>().swap(b.values);
            std::vector<std::int32_t>().swap(b.rows);
            std::vector<std::int32_t>().swap(b.cols);
        }
        // The fully summed panel: each column in turn takes the best fully summed row as its
        // pivot when that passes the threshold against the whole column, and is moved to the
        // next pivot place; a column that fails stays behind and is delayed to the parent.
        // In blocks of kPanel columns: inside a block the updates go to the block and to the
        // delayed columns (which always lie between the pivots and the current column); at the
        // end of a block the later fully summed columns get its pivots at once (BLAS-3).
        std::int64_t npiv = 0;
        for (std::int64_t jb = 0; jb < nfs; jb += kPanel) {
            std::int64_t je = std::min(nfs, jb + kPanel);
            std::int64_t first = npiv;
            for (std::int64_t j = jb; j < je; ++j) {
                T* col = F + j * m;
                R top = 0;
                for (std::int64_t r = npiv; r < m; ++r) {
                    top = std::max<R>(top, std::abs(col[r]));
                }
                std::int64_t p = npiv;
                R best = std::abs(col[npiv]);
                for (std::int64_t r = npiv + 1; r < nfs; ++r) {
                    R v = std::abs(col[r]);
                    if (v > best) {
                        best = v;
                        p = r;
                    }
                }
                if (!(best > 0) || !(best >= static_cast<R>(kThreshold) * top)) {
                    continue;
                }
                if (j != npiv) {
                    std::swap_ranges(F + j * m, F + (j + 1) * m, F + npiv * m);
                    std::swap(col_id[u(j)], col_id[u(npiv)]);
                }
                if (p != npiv) {
                    for (std::int64_t c = 0; c < m; ++c) {
                        std::swap(F[npiv + c * m], F[p + c * m]);
                    }
                    std::swap(row_id[u(npiv)], row_id[u(p)]);
                }
                T* pc = F + npiv * m;
                T pivot = pc[npiv];
                for (std::int64_t r = npiv + 1; r < m; ++r) {
                    pc[r] /= pivot;
                }
                for (std::int64_t c = npiv + 1; c < je; ++c) {
                    T v = F[npiv + c * m];
                    if (v == T{}) {
                        continue;
                    }
                    T* dst = F + c * m;
                    for (std::int64_t r = npiv + 1; r < m; ++r) {
                        dst[r] -= pc[r] * v;
                    }
                }
                ++npiv;
            }
            std::int64_t later = nfs - je;
            std::int64_t done = npiv - first;
            if (later > 0 && done > 0) {
                trsm_unit_lower(done, later, F + first + first * m, m, F + first + je * m, m);
                gemm_minus(m - npiv, later, done, F + npiv + first * m, m, F + first + je * m, m,
                           F + npiv + je * m, m);
            }
        }
        if (s.sparent[u(sn)] < 0 && npiv < nfs) {
            // A root cannot delay: the matrix is singular or too ill-conditioned for pivots
            // inside the fronts.
            return false;
        }
        std::int64_t mb = m - npiv;
        if (mb > 0) {
            // The fully summed columns were updated by every pivot in the panel, the delayed
            // ones too; the other columns get U12 = L11^-1 F12 and the Schur complement
            // F22 - L21 U12 on all unpivoted rows.
            std::int64_t rest = m - nfs;
            trsm_unit_lower(npiv, rest, F, m, F + nfs * m, m);
            gemm_minus(mb, rest, npiv, F + npiv, m, F + nfs * m, m, F + npiv + nfs * m, m);
            Block& b = cb[u(sn)];
            b.values.resize(u(mb * mb));
            for (std::int64_t j = 0; j < mb; ++j) {
                std::copy_n(F + npiv + (npiv + j) * m, mb, b.values.data() + j * mb);
            }
            b.rows.assign(row_id.begin() + npiv, row_id.end());
            b.cols.assign(col_id.begin() + npiv, col_id.end());
            b.delayed = nfs - npiv;
        }
        for (std::int64_t k = 0; k < npiv; ++k) {
            auto at = static_cast<std::int32_t>(step + k);
            pinv[u(perm[u(row_id[u(k)])])] = at;
            step_of_col[u(col_id[u(k)])] = at;
            q[u(at)] = perm[u(col_id[u(k)])];
            const T* col = F + k * m;
            for (std::int64_t r = k + 1; r < m; ++r) {
                if (col[r] != T{}) {
                    Li.push_back(perm[u(row_id[u(r)])]);
                    Lx.push_back(col[r]);
                }
            }
            Lp.push_back(static_cast<std::int64_t>(Li.size()));
            for (std::int64_t c = k; c < m; ++c) {
                T v = F[k + c * m];
                if (c == k || v != T{}) {
                    Ucol.push_back(col_id[u(c)]);
                    Uval.push_back(v);
                }
            }
            Urow_ptr.push_back(static_cast<std::int64_t>(Ucol.size()));
        }
        step += npiv;
    }
    if (step != n) {
        return false;
    }
    for (std::int32_t& i : Li) {
        i = pinv[u(i)];
    }
    for (std::int32_t& c : Ucol) {
        c = step_of_col[u(c)];
    }
    // U by columns: rows come in increasing order, so each column's diagonal is its last entry.
    std::vector<std::int64_t> Up(u(n + 1), 0);
    for (std::int32_t c : Ucol) {
        ++Up[u(c + 1)];
    }
    std::partial_sum(Up.begin(), Up.end(), Up.begin());
    std::vector<std::int32_t> Ui(Ucol.size());
    std::vector<T> Ux(Ucol.size());
    {
        std::vector<std::int64_t> next(Up.begin(), Up.end() - 1);
        for (std::int64_t r = 0; r < n; ++r) {
            for (std::int64_t t = Urow_ptr[u(r)]; t < Urow_ptr[u(r + 1)]; ++t) {
                std::int64_t at = next[u(Ucol[u(t)])]++;
                Ui[u(at)] = static_cast<std::int32_t>(r);
                Ux[u(at)] = Uval[u(t)];
            }
        }
    }
    out.values = NDArray::allocate(out.dtype, {0});
    out.parts = LuParts{.Lp = to_ndarray(Lp, DType::Int64),
                        .Li = to_ndarray(Li, DType::Int32),
                        .Lx = to_ndarray(Lx, out.dtype),
                        .Up = to_ndarray(Up, DType::Int64),
                        .Ui = to_ndarray(Ui, DType::Int32),
                        .Ux = to_ndarray(Ux, out.dtype),
                        .pinv = to_ndarray(pinv, DType::Int32),
                        .q = to_ndarray(q, DType::Int32)};
    return true;
}

} // namespace

bool lu_multifrontal(Factor& out, const SparseMatrix& a) {
    const Symbolic& s = *out.symbolic;
    if (s.n == 0 || s.super.size() < 2) {
        return false;
    }
    WarningFlags ignored;
    NDArray vals = a.data.dtype() == out.dtype ? a.data : cast(a.data, out.dtype, ignored);
    return visit_float(out.dtype, [&]<class T>() {
        return factor_fronts<T>(s, a, reinterpret_cast<const T*>(vals.data()), out);
    });
}

double pattern_symmetry(const SparseMatrix& a) {
    std::int64_t n = a.rows;
    const std::int64_t* p = a.ptr();
    const std::int32_t* ix = a.idx();
    std::int64_t off = 0, matched = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        for (std::int64_t t = p[i]; t < p[i + 1]; ++t) {
            std::int64_t j = ix[t];
            if (j == i) {
                continue;
            }
            ++off;
            const std::int32_t* first = ix + p[j];
            const std::int32_t* last = ix + p[j + 1];
            matched += std::binary_search(first, last, static_cast<std::int32_t>(i)) ? 1 : 0;
        }
    }
    return off == 0 ? 1.0 : static_cast<double>(matched) / static_cast<double>(off);
}

} // namespace pyst::sparse::detail
