// SPDX-License-Identifier: MIT
/**
 * @file
 * Multifrontal LDL^H factorization of sparse Hermitian (real symmetric) indefinite matrices with
 * delayed pivoting (docs/design/sparse.md section 7).
 *
 * The supernodes of the symbolic analysis are the fronts. A front holds its own columns, the
 * columns its children could not eliminate, and the rows below; its fully summed columns are
 * eliminated with 1 x 1 or 2 x 2 pivots that pass the threshold test of Duff and Reid (u =
 * 0.01); a column that fails is delayed to the parent front. The root fronts eliminate all
 * remaining columns with Bunch-Kaufman pivoting. Fronts are processed serially in postorder, so
 * the result does not depend on the thread count.
 *
 * LdltParts, in the order of the saved state: front_ptr (int64, fronts + 1), idx (int32, the
 * variables of each front in pivot order), npiv (int64, pivots per front), lptr (int64,
 * fronts + 1, offsets of the nf x npiv column-major L blocks in Factor::values), psize (uint8 per
 * pivot: 1 for a 1 x 1 pivot, 2 and 0 for the two columns of a 2 x 2 pivot), d (the diagonal of D
 * per pivot), e (the subdiagonal of a 2 x 2 block, on its first column; 0 elsewhere), a_values
 * (a's values in the factor's dtype, pattern in the symbolic analysis, for iterative refinement).
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <vector>

#include <Accelerate/Accelerate.h>

#include "array/cast.hpp"
#include "array/elementwise.hpp"
#include "base/error.hpp"
#include "base/thread_pool.hpp"
#include "sparse/factor.hpp"
#include "sparse/factor_detail.hpp"
#include "sparse/solve_panel.hpp"

namespace pyst::sparse::detail {

namespace {

constexpr double kThreshold = 0.01;

/** Where a contribution block lies on the stacks: its m variables (the first `delayed` of them
 * delayed columns) from `idx`, its m x m column-major values (full Hermitian) from `values`. */
struct Contribution {
    std::int64_t idx = 0, values = 0, m = 0, delayed = 0;
};

template <class T>
struct Output {
    std::vector<std::int64_t> front_ptr{0}, npiv, lptr{0};
    std::vector<std::int32_t> idx;
    std::vector<std::uint8_t> psize;
    std::vector<T> d, e, L;
};

template <class T>
using R = lp::Real<T>;

template <class T>
R<T> mag(T v) {
    return std::abs(v);
}

template <class T>
T real_part(T v) {
    if constexpr (is_complex_v<T>) {
        return T(v.real(), 0);
    } else {
        return v;
    }
}

/** One front: assemble, eliminate what may be eliminated, leave the rest to the parent. */
template <class T>
class FrontWork {
public:
    FrontWork(std::int64_t nf, std::int64_t npc, std::vector<std::int32_t>& idx, std::vector<T>& F,
              std::vector<T>& w, std::vector<T>& l1, std::vector<T>& l2)
        : w_(w), nf_(nf), npc_(npc), idx_(idx), F_(F), l1_(l1), l2_(l2) {}

    T& at(std::int64_t i, std::int64_t j) { return F_[u(i + j * nf_)]; }

    void swap(std::int64_t a, std::int64_t b) {
        if (a == b) {
            return;
        }
        for (std::int64_t j = 0; j < nf_; ++j) {
            std::swap(at(a, j), at(b, j));
        }
        for (std::int64_t i = 0; i < nf_; ++i) {
            std::swap(at(i, a), at(i, b));
        }
        std::swap(idx_[u(a)], idx_[u(b)]);
    }

    /** max |F(i, k)| over rows i >= from, i not in {k, skip} (skip may be -1): the ranges
     * between the excluded rows, each without a branch per row. */
    R<T> column_max(std::int64_t k, std::int64_t from, std::int64_t skip) {
        R<T> m = 0;
        const T* col = &at(0, k);
        auto range = [&](std::int64_t lo, std::int64_t hi) {
            for (std::int64_t i = std::max(lo, from); i < hi; ++i) {
                m = std::max(m, mag(col[i]));
            }
        };
        std::int64_t e1 = std::min(k, skip), e2 = std::max(k, skip);
        if (e1 < 0) {
            range(0, e2);
            range(e2 + 1, nf_);
        } else {
            range(0, e1);
            range(e1 + 1, e2);
            range(e2 + 1, nf_);
        }
        return m;
    }

    // Pivots update the fully summed columns only; the block of the rows and columns below
    // them is updated once at the end by finish().
    void pivot1(std::int64_t k) {
        T d = real_part(at(k, k));
        for (std::int64_t j = k + 1; j < npc_; ++j) {
            T cj = conj_of(at(j, k)) / d;
            if (cj == T{}) {
                continue;
            }
            for (std::int64_t i = k + 1; i < nf_; ++i) {
                at(i, j) -= at(i, k) * cj;
            }
        }
        for (std::int64_t i = k + 1; i < nf_; ++i) {
            at(i, k) /= d;
        }
    }

    void pivot2(std::int64_t k) {
        T a = real_part(at(k, k)), b = at(k + 1, k), c = real_part(at(k + 1, k + 1));
        T det = a * c - b * conj_of(b);
        std::int64_t m = nf_ - (k + 2);
        l1_.resize(u(m));
        l2_.resize(u(m));
        for (std::int64_t t = 0; t < m; ++t) {
            T x = at(k + 2 + t, k), y = at(k + 2 + t, k + 1);
            l1_[u(t)] = (x * c - y * b) / det;
            l2_[u(t)] = (y * a - x * conj_of(b)) / det;
        }
        for (std::int64_t s = 0; s < std::max<std::int64_t>(0, npc_ - (k + 2)); ++s) {
            T xj = conj_of(at(k + 2 + s, k)), yj = conj_of(at(k + 2 + s, k + 1));
            for (std::int64_t t = 0; t < m; ++t) {
                at(k + 2 + t, k + 2 + s) -= l1_[u(t)] * xj + l2_[u(t)] * yj;
            }
        }
        for (std::int64_t t = 0; t < m; ++t) {
            at(k + 2 + t, k) = l1_[u(t)];
            at(k + 2 + t, k + 1) = l2_[u(t)];
        }
    }

    /** Eliminate the fully summed columns that pass the tests; returns the number of pivots.
     * Pivot sizes go to psize (1, or 2 and 0). */
    std::int64_t eliminate(bool root, std::vector<std::uint8_t>& psize, const char* function) {
        std::int64_t k = 0, end = npc_;
        const R<T> alpha = static_cast<R<T>>((1.0 + std::sqrt(17.0)) / 8.0);
        const auto u_t = static_cast<R<T>>(kThreshold);
        while (k < end) {
            R<T> akk = mag(at(k, k));
            if (root) {
                // Bunch-Kaufman over the remaining columns, which are all fully summed.
                std::int64_t r = -1;
                R<T> gk = 0;
                for (std::int64_t i = k + 1; i < nf_; ++i) {
                    if (mag(at(i, k)) > gk) {
                        gk = mag(at(i, k));
                        r = i;
                    }
                }
                if (gk == 0 && akk == 0) {
                    throw SingularError(std::string(function) +
                                        ": the matrix is singular (a zero pivot remains after "
                                        "pivoting)" +
                                        "; it has no unique solution, so for a least-squares "
                                        "solution use iterative_least_squares");
                }
                if (akk >= alpha * gk) {
                    pivot1(k);
                    psize.push_back(1);
                    ++k;
                    continue;
                }
                R<T> gr = column_max(r, k, r);
                if (akk * gr >= alpha * gk * gk) {
                    pivot1(k);
                    psize.push_back(1);
                    ++k;
                } else if (mag(at(r, r)) >= alpha * gr) {
                    swap(k, r);
                    pivot1(k);
                    psize.push_back(1);
                    ++k;
                } else {
                    swap(r, k + 1);
                    pivot2(k);
                    psize.push_back(2);
                    psize.push_back(0);
                    k += 2;
                }
                continue;
            }
            R<T> gk = column_max(k, k, -1);
            if (akk > 0 && akk >= u_t * gk) {
                pivot1(k);
                psize.push_back(1);
                ++k;
                continue;
            }
            // The largest entry among the other fully summed rows, for a 2 x 2 pivot.
            std::int64_t r = -1;
            R<T> br = 0;
            for (std::int64_t i = k + 1; i < end; ++i) {
                if (mag(at(i, k)) > br) {
                    br = mag(at(i, k));
                    r = i;
                }
            }
            if (r >= 0) {
                T a = real_part(at(k, k)), b = at(r, k), c = real_part(at(r, r));
                R<T> det = mag(a * c - b * conj_of(b));
                R<T> gk2 = column_max(k, k, r);
                R<T> gr2 = column_max(r, k, k);
                if (det > 0 && mag(c) * gk2 + mag(b) * gr2 <= det / u_t &&
                    mag(b) * gk2 + mag(a) * gr2 <= det / u_t) {
                    swap(r, k + 1);
                    pivot2(k);
                    psize.push_back(2);
                    psize.push_back(0);
                    k += 2;
                    continue;
                }
            }
            // Delay column k: move it behind the remaining candidates.
            swap(k, end - 1);
            --end;
        }
        return k;
    }

    /**
     * After p pivots: the rows and columns below the fully summed ones get the update
     * F22 -= L21 D L21^H in one matrix product, and the upper part of the block between the
     * delayed columns and those rows is mirrored from the lower part.
     */
    void finish(std::int64_t p, const std::uint8_t* psize) {
        std::int64_t n2 = nf_ - npc_;
        if (n2 > 0 && p > 0) {
            // W = L21 D (n2 x p), then F22 -= W L21^H.
            w_.assign(u(n2 * p), T{});
            for (std::int64_t c = 0; c < p; ++c) {
                if (psize[c] == 0) {
                    continue;
                }
                if (psize[c] == 1) {
                    T d = real_part(at(c, c));
                    for (std::int64_t i = 0; i < n2; ++i) {
                        w_[u(i + c * n2)] = at(npc_ + i, c) * d;
                    }
                } else {
                    T a = real_part(at(c, c)), b = at(c + 1, c), cc = real_part(at(c + 1, c + 1));
                    for (std::int64_t i = 0; i < n2; ++i) {
                        T x = at(npc_ + i, c), y = at(npc_ + i, c + 1);
                        w_[u(i + c * n2)] = x * a + y * b;
                        w_[u(i + (c + 1) * n2)] = x * conj_of(b) + y * cc;
                    }
                }
            }
            minus_product(n2, p, w_.data(), &at(npc_, 0), nf_, &at(npc_, npc_), nf_);
        }
        for (std::int64_t i = p; i < npc_; ++i) {
            for (std::int64_t j = npc_; j < nf_; ++j) {
                at(i, j) = conj_of(at(j, i));
            }
        }
    }

private:
    /** c (m x m) -= w (m x k) * l^H with l (m x k, leading dimension ldl). */
    static void minus_product(std::int64_t m, std::int64_t k, const T* w, const T* l,
                              std::int64_t ldl, T* c, std::int64_t ldc) {
        blas::gemm(CblasColMajor, CblasNoTrans, blas::adjoint_if<T>(true), m, m, k, T(-1), w, m, l,
                   ldl, T(1), c, ldc);
    }

    std::vector<T>& w_;
    std::int64_t nf_, npc_;
    std::vector<std::int32_t>& idx_;
    std::vector<T>& F_;
    std::vector<T>&l1_, &l2_;
};

template <class T>
void factor_fronts(const Symbolic& s, const T* avals, Output<T>& out, const char* function) {
    std::int64_t ns = s.supernodes();
    // The children of each supernode, in increasing order (CSR-like).
    std::vector<std::int64_t> kid_ptr(u(ns + 1), 0);
    for (std::int64_t k = 0; k < ns; ++k) {
        if (s.sparent[u(k)] >= 0) {
            ++kid_ptr[u(s.sparent[u(k)] + 1)];
        }
    }
    for (std::int64_t k = 0; k < ns; ++k) {
        kid_ptr[u(k + 1)] += kid_ptr[u(k)];
    }
    std::vector<std::int64_t> kids(u(kid_ptr[u(ns)]));
    {
        std::vector<std::int64_t> next(kid_ptr.begin(), kid_ptr.end() - 1);
        for (std::int64_t k = 0; k < ns; ++k) {
            if (s.sparent[u(k)] >= 0) {
                kids[u(next[u(s.sparent[u(k)])]++)] = k;
            }
        }
    }
    // The supernodes come in postorder, so the contribution blocks of a supernode's children
    // are the last ones on the stacks when it is assembled; they are popped afterwards.
    std::vector<Contribution> cb(u(ns));
    std::vector<std::int32_t> cb_idx;
    std::vector<T> cb_values;
    std::vector<std::int64_t> where(u(s.n), -1);
    std::vector<std::int32_t> idx;
    std::vector<std::int64_t> rel;
    std::vector<T> F, w, l1, l2;
    out.L.reserve(u(s.value_ptr[u(ns)]));
    out.idx.reserve(u(s.rows_ptr[u(ns)]));
    out.d.reserve(u(s.n));
    out.e.reserve(u(s.n));
    out.psize.reserve(u(s.n));
    for (std::int64_t k = 0; k < ns; ++k) {
        std::int64_t f = s.super[u(k)], l = s.super[u(k + 1)];
        const std::int64_t* kid = kids.data() + kid_ptr[u(k)];
        std::int64_t nkids = kid_ptr[u(k + 1)] - kid_ptr[u(k)];
        idx.clear();
        for (std::int64_t j = f; j < l; ++j) {
            idx.push_back(static_cast<std::int32_t>(j));
        }
        for (std::int64_t c = 0; c < nkids; ++c) {
            const Contribution& ch = cb[u(kid[c])];
            idx.insert(idx.end(), cb_idx.begin() + ch.idx, cb_idx.begin() + ch.idx + ch.delayed);
        }
        auto npc = static_cast<std::int64_t>(idx.size());
        // The rows below: the symbolic rows of the supernode below its columns, which hold the
        // lower pattern of its columns and the rows of its children's contributions (sorted).
        idx.insert(idx.end(), s.rows.begin() + s.rows_ptr[u(k)] + (l - f),
                   s.rows.begin() + s.rows_ptr[u(k + 1)]);
        auto nf = static_cast<std::int64_t>(idx.size());
        for (std::int64_t t = 0; t < nf; ++t) {
            where[u(idx[u(t)])] = t;
        }
        F.assign(u(nf * nf), T{});
        for (std::int64_t j = f; j < l; ++j) {
            std::int64_t pj = where[u(j)];
            for (std::int64_t q = s.lptr[u(j)]; q < s.lptr[u(j + 1)]; ++q) {
                std::int64_t pi = where[u(s.lrow[u(q)])];
                T v = avals[s.lsrc[u(q)]];
                if (s.lconj[u(q)]) {
                    v = conj_of(v);
                }
                F[u(pi + pj * nf)] += v;
                if (pi != pj) {
                    F[u(pj + pi * nf)] += conj_of(v);
                }
            }
        }
        for (std::int64_t c = 0; c < nkids; ++c) {
            const Contribution& ch = cb[u(kid[c])];
            const std::int32_t* ci = cb_idx.data() + ch.idx;
            const T* cv = cb_values.data() + ch.values;
            std::int64_t m = ch.m;
            // The front positions of the child's variables, looked up once.
            rel.resize(u(m));
            for (std::int64_t a = 0; a < m; ++a) {
                rel[u(a)] = where[u(ci[a])];
            }
            for (std::int64_t b = 0; b < m; ++b) {
                T* column = F.data() + rel[u(b)] * nf;
                const T* src = cv + b * m;
                for (std::int64_t a = 0; a < m; ++a) {
                    column[rel[u(a)]] += src[a];
                }
            }
        }
        if (nkids > 0) {
            const Contribution& first = cb[u(kid[0])];
            cb_idx.resize(u(first.idx));
            cb_values.resize(u(first.values));
        }
        FrontWork<T> work(nf, npc, idx, F, w, l1, l2);
        std::size_t first_pivot = out.psize.size();
        std::int64_t p = work.eliminate(s.sparent[u(k)] < 0, out.psize, function);
        work.finish(p, out.psize.data() + first_pivot);
        // The front's results: variables, the L block, D.
        out.idx.insert(out.idx.end(), idx.begin(), idx.end());
        out.front_ptr.push_back(static_cast<std::int64_t>(out.idx.size()));
        out.npiv.push_back(p);
        for (std::int64_t c = 0; c < p; ++c) {
            std::uint8_t size = out.psize[first_pivot + u(c)];
            out.d.push_back(real_part(F[u(c + c * nf)]));
            out.e.push_back(size == 2 ? F[u(c + 1 + c * nf)] : T{});
            // Column c of L: zeros down to the pivot block, then the entries below it.
            std::int64_t from = size == 2 ? c + 2 : c + 1;
            std::size_t at = out.L.size();
            out.L.insert(out.L.end(), F.begin() + c * nf, F.begin() + (c + 1) * nf);
            std::fill(out.L.begin() + static_cast<std::ptrdiff_t>(at),
                      out.L.begin() + static_cast<std::ptrdiff_t>(at) + from, T{});
        }
        out.lptr.push_back(static_cast<std::int64_t>(out.L.size()));
        for (std::int64_t t = 0; t < nf; ++t) {
            where[u(idx[u(t)])] = -1;
        }
        // The contribution block for the parent: delayed columns first, then the rows below.
        if (s.sparent[u(k)] >= 0) {
            Contribution& mine = cb[u(k)];
            std::int64_t m = nf - p;
            mine = {.idx = static_cast<std::int64_t>(cb_idx.size()),
                    .values = static_cast<std::int64_t>(cb_values.size()),
                    .m = m,
                    .delayed = npc - p};
            cb_idx.insert(cb_idx.end(), idx.begin() + p, idx.end());
            for (std::int64_t b = 0; b < m; ++b) {
                auto col = F.begin() + p + (p + b) * nf;
                cb_values.insert(cb_values.end(), col, col + m);
            }
        }
    }
}

template <class T>
const T* data_of(const NDArray& a) {
    return reinterpret_cast<const T*>(a.data());
}

} // namespace

void ldlt_numeric(Factor& out, const SparseMatrix& a, const char* function) {
    WarningFlags ignored;
    NDArray vals = a.data.dtype() == out.dtype ? a.data : cast(a.data, out.dtype, ignored);
    visit_float(out.dtype, [&]<class T>() {
        Output<T> o;
        factor_fronts<T>(*out.symbolic, data_of<T>(vals), o, function);
        out.values = to_array(o.L, out.dtype);
        out.parts = LdltParts{.front_ptr = to_array(o.front_ptr, DType::Int64),
                              .idx = to_array(o.idx, DType::Int32),
                              .npiv = to_array(o.npiv, DType::Int64),
                              .lptr = to_array(o.lptr, DType::Int64),
                              .psize = to_array(o.psize, DType::UInt8),
                              .d = to_array(o.d, out.dtype),
                              .e = to_array(o.e, out.dtype),
                              .a_values = vals.copy()};
    });
    ldlt_derive(out);
}

void ldlt_derive(Factor& f) {
    const Symbolic& s = *f.symbolic;
    LdltParts& parts = std::get<LdltParts>(f.parts);
    std::int64_t n = s.n;
    // Row i holds the lower entries (i, j) and, for j != i, row j their conjugates (j, i).
    std::vector<std::int64_t> ptr(u(n + 1), 0);
    for (std::int64_t j = 0; j < n; ++j) {
        for (std::int64_t t = s.lptr[u(j)]; t < s.lptr[u(j + 1)]; ++t) {
            std::int64_t i = s.lrow[u(t)];
            ++ptr[u(i + 1)];
            if (i != j) {
                ++ptr[u(j + 1)];
            }
        }
    }
    for (std::int64_t i = 0; i < n; ++i) {
        ptr[u(i + 1)] += ptr[u(i)];
    }
    std::vector<std::int32_t> col(u(ptr[u(n)]));
    std::vector<std::int64_t> next(ptr.begin(), ptr.end() - 1);
    visit_float(f.dtype, [&]<class T>() {
        const T* av = data_of<T>(parts.a_values);
        std::vector<T> val(u(ptr[u(n)]));
        for (std::int64_t j = 0; j < n; ++j) {
            for (std::int64_t t = s.lptr[u(j)]; t < s.lptr[u(j + 1)]; ++t) {
                std::int64_t i = s.lrow[u(t)];
                T v = av[s.lsrc[u(t)]];
                v = s.lconj[u(t)] != 0 ? conj_of(v) : v;
                std::int64_t q = next[u(i)]++;
                col[u(q)] = static_cast<std::int32_t>(j);
                val[u(q)] = v;
                if (i != j) {
                    q = next[u(j)]++;
                    col[u(q)] = static_cast<std::int32_t>(i);
                    val[u(q)] = conj_of(v);
                }
            }
        }
        double norm = 0;
        for (std::int64_t i = 0; i < n; ++i) {
            double row = 0;
            for (std::int64_t t = ptr[u(i)]; t < ptr[u(i + 1)]; ++t) {
                row += static_cast<double>(std::abs(val[u(t)]));
            }
            norm = std::max(norm, row);
        }
        parts.a_row_values = to_array(val, f.dtype);
        parts.a_norm = norm;
    });
    parts.a_ptr = to_array(ptr, DType::Int64);
    parts.a_col = to_array(col, DType::Int32);
}

double ldlt_residual(const Factor& f, const NDArray& b, const NDArray& x, NDArray& r) {
    const LdltParts& parts = std::get<LdltParts>(f.parts);
    std::int64_t n = f.rows;
    std::int64_t k = b.ndim() == 2 ? b.shape()[1] : 1;
    const std::int64_t* ptr = data_of<std::int64_t>(parts.a_ptr);
    const std::int32_t* col = data_of<std::int32_t>(parts.a_col);
    std::int64_t nnz = ptr[n];
    double worst = 0;
    visit_float(f.dtype, [&]<class T>() {
        visit_float(b.dtype(), [&]<class B>() {
            if constexpr ((is_complex_v<B> || !is_complex_v<T>) &&
                          sizeof(lp::Real<B>) >= sizeof(lp::Real<T>)) {
                using Re = lp::Real<B>;
                const T* val = data_of<T>(parts.a_row_values);
                const B* bv = data_of<B>(b);
                const B* xv = data_of<B>(x);
                B* rv = reinterpret_cast<B*>(r.data());
                // Rows in blocks of about kBlockElements entries (the split depends on the data
                // only, and every row is computed alike), each with its own column maxima of |r|,
                // combined afterwards; a maximum does not depend on the order.
                std::int64_t per = std::max<std::int64_t>(1, kBlockElements * n / (nnz + n + 1));
                std::int64_t blocks = n == 0 ? 0 : (n + per - 1) / per;
                std::vector<Re> maxima(u(blocks * k), Re{});
                std::int64_t serial = kSerialElements * n / (nnz + n + 1);
                parallel_blocks(
                    n, per,
                    [&](std::int64_t blk, std::int64_t begin, std::int64_t end) {
                        Re* m = maxima.data() + blk * k;
                        if (k == 1) {
                            Re rn = 0;
                            for (std::int64_t i = begin; i < end; ++i) {
                                B acc{};
                                for (std::int64_t t = ptr[i]; t < ptr[i + 1]; ++t) {
                                    acc += widen<B>(val[t]) * xv[col[t]];
                                }
                                B ri = bv[i] - acc;
                                rv[i] = ri;
                                rn = std::max(rn, static_cast<Re>(std::abs(ri)));
                            }
                            m[0] = rn;
                            return;
                        }
                        for (std::int64_t i = begin; i < end; ++i) {
                            for (std::int64_t c = 0; c < k; ++c) {
                                B acc{};
                                for (std::int64_t t = ptr[i]; t < ptr[i + 1]; ++t) {
                                    acc += widen<B>(val[t]) * xv[col[t] * k + c];
                                }
                                B ri = bv[i * k + c] - acc;
                                rv[i * k + c] = ri;
                                m[c] = std::max(m[c], static_cast<Re>(std::abs(ri)));
                            }
                        }
                    },
                    serial);
                // The maxima of |x| and |b| by column, in one pass over the rows.
                std::vector<Re> xmax(u(k), Re{}), bmax(u(k), Re{});
                if (k == 1) {
                    Re xm = 0, bm = 0;
                    for (std::int64_t i = 0; i < n; ++i) {
                        xm = std::max(xm, static_cast<Re>(std::abs(xv[i])));
                        bm = std::max(bm, static_cast<Re>(std::abs(bv[i])));
                    }
                    xmax[0] = xm;
                    bmax[0] = bm;
                } else {
                    for (std::int64_t i = 0; i < n; ++i) {
                        for (std::int64_t c = 0; c < k; ++c) {
                            xmax[u(c)] =
                                std::max(xmax[u(c)], static_cast<Re>(std::abs(xv[i * k + c])));
                            bmax[u(c)] =
                                std::max(bmax[u(c)], static_cast<Re>(std::abs(bv[i * k + c])));
                        }
                    }
                }
                Re anorm = static_cast<Re>(parts.a_norm);
                for (std::int64_t c = 0; c < k; ++c) {
                    Re rn = 0;
                    for (std::int64_t blk = 0; blk < blocks; ++blk) {
                        rn = std::max(rn, maxima[u(blk * k + c)]);
                    }
                    Re denom = anorm * xmax[u(c)] + bmax[u(c)];
                    worst = std::max(worst, denom > 0 ? static_cast<double>(rn / denom) : 0.0);
                }
            }
        });
    });
    return worst;
}

namespace {

/** The pointers of an LDL^H factor's parts. */
template <class T>
struct LdltView {
    const std::int64_t* front_ptr;
    const std::int32_t* idx;
    const std::int64_t* npiv;
    const std::int64_t* lptr;
    const std::uint8_t* psize;
    const T* d;
    const T* e;
    const T* L;
    std::int64_t fronts;

    explicit LdltView(const Factor& f) {
        const LdltParts& parts = std::get<LdltParts>(f.parts);
        front_ptr = data_of<std::int64_t>(parts.front_ptr);
        idx = data_of<std::int32_t>(parts.idx);
        npiv = data_of<std::int64_t>(parts.npiv);
        lptr = data_of<std::int64_t>(parts.lptr);
        psize = data_of<std::uint8_t>(parts.psize);
        d = data_of<T>(parts.d);
        e = data_of<T>(parts.e);
        L = data_of<T>(f.values);
        fronts = parts.npiv.size();
    }
};

/** The first row of the pivot block below the diagonal entries of column c's pivot: a 2 x 2
 * pivot's two columns both start below its second row. */
inline std::int64_t below_pivot(const std::uint8_t* psize, std::int64_t c) {
    return c + (psize[c] == 2 ? 2 : 1);
}

/** y = D^-1 y on the pivots of one front (y[c] for its c-th pivot, given by `at`). */
template <class T, class B, class At>
void apply_d(const T* d, const T* e, const std::uint8_t* psize, std::int64_t p, At at) {
    for (std::int64_t c = 0; c < p; ++c) {
        if (psize[c] == 1) {
            at(c) /= widen<B>(d[c]);
        } else if (psize[c] == 2) {
            B a = widen<B>(d[c]), b = widen<B>(e[c]);
            B cc = widen<B>(d[c + 1]);
            B det = a * cc - b * conj_of(b);
            B v1 = at(c), v2 = at(c + 1);
            at(c) = (cc * v1 - conj_of(b) * v2) / det;
            at(c + 1) = (a * v2 - b * v1) / det;
        }
    }
}

/**
 * L D L^H y = b for one right-hand side, in place on y (the factor's numbering). Per front, the
 * pivot rows are gathered into v. Forward, the triangle runs on v by columns, the rows below are
 * updated by panel_forward and D is applied before v goes back. Backward, the front's rows are
 * gathered and panel_backward runs on them. A front of one pivot, the most common kind, works
 * on y in place.
 */
template <class T, class B>
void solve_one(const LdltView<T>& f, B* y) {
    std::int64_t widest = 0;
    for (std::int64_t q = 0; q < f.fronts; ++q) {
        widest = std::max(widest, f.front_ptr[q + 1] - f.front_ptr[q]);
    }
    std::vector<B> v(u(widest));
    B s[5];
    std::vector<std::int64_t> first(u(f.fronts));
    std::int64_t pivot = 0;
    for (std::int64_t q = 0; q < f.fronts; ++q) {
        first[u(q)] = pivot;
        const std::int32_t* fi = f.idx + f.front_ptr[q];
        std::int64_t nf = f.front_ptr[q + 1] - f.front_ptr[q], p = f.npiv[q];
        const T* Lq = f.L + f.lptr[q];
        const std::uint8_t* ps = f.psize + pivot;
        if (p == 1 && ps[0] == 1) {
            B v0 = y[fi[0]];
            panel_forward<true>(nf - 1, 1, Lq + 1, nf, &v0, fi + 1, y);
            y[fi[0]] = v0 / widen<B>(f.d[pivot]);
            pivot += 1;
            continue;
        }
        for (std::int64_t c = 0; c < p; ++c) {
            v[u(c)] = y[fi[c]];
        }
        for (std::int64_t c = 0; c < p; ++c) {
            const T* lc = Lq + c * nf;
            B vc = v[u(c)];
            for (std::int64_t i = below_pivot(ps, c); i < p; ++i) {
                v[u(i)] -= widen<B>(lc[i]) * vc;
            }
        }
        panel_forward<true>(nf - p, p, Lq + p, nf, v.data(), fi + p, y);
        apply_d<T, B>(f.d + pivot, f.e + pivot, ps, p,
                      [&](std::int64_t c) -> B& { return v[u(c)]; });
        for (std::int64_t c = 0; c < p; ++c) {
            y[fi[c]] = v[u(c)];
        }
        pivot += p;
    }
    for (std::int64_t q = f.fronts - 1; q >= 0; --q) {
        const std::int32_t* fi = f.idx + f.front_ptr[q];
        std::int64_t nf = f.front_ptr[q + 1] - f.front_ptr[q], p = f.npiv[q];
        const T* Lq = f.L + f.lptr[q];
        const std::uint8_t* ps = f.psize + first[u(q)];
        const std::int32_t* below = fi + p;
        auto load = [&](std::int64_t r) {
            return y[below[r]];
        };
        if (p == 1) {
            B s0;
            panel_dots(nf - 1, 1, Lq + 1, nf, load, &s0);
            y[fi[0]] -= s0;
            continue;
        }
        for (std::int64_t i = 0; i < nf; ++i) {
            v[u(i)] = y[fi[i]];
        }
        panel_backward(nf, p, Lq, nf, v.data(), ps, s,
                       [](std::int64_t, B xc, B a) { return xc - a; });
        for (std::int64_t c = 0; c < p; ++c) {
            y[fi[c]] = v[u(c)];
        }
    }
}

/** L D L^H y = b for k > 1 right-hand sides, in place on y (n x k, row-major). */
template <class T, class B>
void solve_many(const LdltView<T>& f, B* y, std::int64_t k) {
    // Each front gathers its rows of y into a dense block x (nf x k, row-major), works on it
    // with contiguous columns of L, and scatters it back.
    std::int64_t widest = 0;
    for (std::int64_t q = 0; q < f.fronts; ++q) {
        widest = std::max(widest, f.front_ptr[q + 1] - f.front_ptr[q]);
    }
    std::vector<B> x(u(widest * k));
    std::vector<B> acc(u(2 * k));
    auto gather = [&](const std::int32_t* fi, std::int64_t nf) {
        for (std::int64_t i = 0; i < nf; ++i) {
            std::copy(y + fi[i] * k, y + (fi[i] + 1) * k, x.data() + i * k);
        }
    };
    auto scatter = [&](const std::int32_t* fi, std::int64_t nf) {
        for (std::int64_t i = 0; i < nf; ++i) {
            std::copy(x.data() + i * k, x.data() + (i + 1) * k, y + fi[i] * k);
        }
    };
    // Forward: L z = b, front by front, column by column; then D.
    std::int64_t pivot = 0;
    std::vector<std::int64_t> first(u(f.fronts));
    for (std::int64_t q = 0; q < f.fronts; ++q) {
        first[u(q)] = pivot;
        const std::int32_t* fi = f.idx + f.front_ptr[q];
        std::int64_t nf = f.front_ptr[q + 1] - f.front_ptr[q], p = f.npiv[q];
        const T* Lq = f.L + f.lptr[q];
        const std::uint8_t* ps = f.psize + pivot;
        gather(fi, nf);
        for (std::int64_t c = 0; c < p; ++c) {
            const T* lc = Lq + c * nf;
            const B* xc = x.data() + c * k;
            for (std::int64_t i = below_pivot(ps, c); i < nf; ++i) {
                B lv = widen<B>(lc[i]);
                B* xi = x.data() + i * k;
                for (std::int64_t t = 0; t < k; ++t) {
                    xi[t] -= lv * xc[t];
                }
            }
        }
        for (std::int64_t t = 0; t < k; ++t) {
            apply_d<T, B>(f.d + pivot, f.e + pivot, ps, p,
                          [&](std::int64_t c) -> B& { return x[u(c * k + t)]; });
        }
        scatter(fi, nf);
        pivot += p;
    }
    // Backward: L^H x = z, fronts and columns in reverse.
    for (std::int64_t q = f.fronts - 1; q >= 0; --q) {
        const std::int32_t* fi = f.idx + f.front_ptr[q];
        std::int64_t nf = f.front_ptr[q + 1] - f.front_ptr[q], p = f.npiv[q];
        const T* Lq = f.L + f.lptr[q];
        const std::uint8_t* ps = f.psize + first[u(q)];
        gather(fi, nf);
        for (std::int64_t c = p - 1; c >= 0; --c) {
            const T* lc = Lq + c * nf;
            B* a = acc.data();
            std::fill(a, a + k, B{});
            for (std::int64_t i = below_pivot(ps, c); i < nf; ++i) {
                B lv = widen<B>(conj_of(lc[i]));
                const B* xi = x.data() + i * k;
                for (std::int64_t t = 0; t < k; ++t) {
                    a[t] += lv * xi[t];
                }
            }
            B* xc = x.data() + c * k;
            for (std::int64_t t = 0; t < k; ++t) {
                xc[t] -= a[t];
            }
        }
        scatter(fi, p);
    }
}

} // namespace

void ldlt_solve(const Factor& f, NDArray& work, std::int64_t k) {
    visit_float(f.dtype, [&]<class T>() {
        visit_float(work.dtype(), [&]<class B>() {
            if constexpr ((is_complex_v<B> || !is_complex_v<T>) &&
                          sizeof(lp::Real<B>) >= sizeof(lp::Real<T>)) {
                LdltView<T> view(f);
                B* y = reinterpret_cast<B*>(work.data());
                if (k == 1) {
                    solve_one(view, y);
                } else {
                    solve_many(view, y, k);
                }
            }
        });
    });
}

void ldlt_logdet(const Factor& f, double& logabs, double& sign) {
    logabs = 0;
    sign = 1;
    const LdltParts& parts = std::get<LdltParts>(f.parts);
    visit_float(f.dtype, [&]<class T>() {
        const std::uint8_t* psize = data_of<std::uint8_t>(parts.psize);
        const T* d = data_of<T>(parts.d);
        const T* e = data_of<T>(parts.e);
        std::int64_t pivots = parts.psize.size();
        for (std::int64_t c = 0; c < pivots; ++c) {
            double det;
            if (psize[c] == 1) {
                det = static_cast<double>(std::real(d[c]));
            } else if (psize[c] == 2) {
                det = static_cast<double>(std::real(d[c])) *
                          static_cast<double>(std::real(d[c + 1])) -
                      static_cast<double>(std::norm(e[c]));
            } else {
                continue;
            }
            logabs += std::log(std::fabs(det));
            sign = det < 0 ? -sign : sign;
        }
    });
}

std::int64_t ldlt_nnz(const Factor& f) {
    const LdltParts& parts = std::get<LdltParts>(f.parts);
    const std::int64_t* front_ptr = data_of<std::int64_t>(parts.front_ptr);
    const std::int64_t* npiv = data_of<std::int64_t>(parts.npiv);
    const std::uint8_t* psize = data_of<std::uint8_t>(parts.psize);
    std::int64_t total = parts.psize.size(); // the diagonal of D
    for (std::int64_t c = 0; c < parts.psize.size(); ++c) {
        total += psize[c] == 2 ? 1 : 0;
    }
    for (std::int64_t q = 0; q < parts.npiv.size(); ++q) {
        std::int64_t nf = front_ptr[q + 1] - front_ptr[q], p = npiv[q];
        total += p * nf - p * (p + 1) / 2;
    }
    return total;
}

} // namespace pyst::sparse::detail
