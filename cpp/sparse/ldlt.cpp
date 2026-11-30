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
#include "sparse/factor.hpp"
#include "sparse/factor_detail.hpp"

namespace pyst::sparse::detail {

namespace {

constexpr double kThreshold = 0.01;

/** Fronts with at most this many pivots are solved on the rows of y in place; larger ones on a
 * gathered dense block. */
constexpr std::int64_t kInPlace = 4;

template <class T>
struct Contribution {
    std::vector<std::int32_t> idx; // the first `delayed` entries are delayed columns
    std::int64_t delayed = 0;
    std::vector<T> values; // m x m column-major, full Hermitian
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
    FrontWork(std::int64_t nf, std::int64_t npc, std::vector<std::int32_t>& idx, std::vector<T>& F)
        : nf_(nf), npc_(npc), idx_(idx), F_(F) {}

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

    /** max |F(i, k)| over rows i >= from, i not in {k, skip}, and the row of the largest one
     * among rows < limit. */
    R<T> column_max(std::int64_t k, std::int64_t from, std::int64_t skip) {
        R<T> m = 0;
        for (std::int64_t i = from; i < nf_; ++i) {
            if (i != k && i != skip) {
                m = std::max(m, mag(at(i, k)));
            }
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

    std::vector<T> w_;
    std::int64_t nf_, npc_;
    std::vector<std::int32_t>& idx_;
    std::vector<T>& F_;
    std::vector<T> l1_, l2_;
};

template <class T>
void factor_fronts(const Symbolic& s, const T* avals, Output<T>& out, const char* function) {
    std::int64_t ns = s.supernodes();
    std::vector<std::vector<std::int64_t>> kids(u(ns));
    for (std::int64_t k = 0; k < ns; ++k) {
        if (s.sparent[u(k)] >= 0) {
            kids[u(s.sparent[u(k)])].push_back(k);
        }
    }
    std::vector<Contribution<T>> cb(u(ns));
    std::vector<std::int64_t> where(u(s.n), -1);
    std::vector<std::int32_t> idx, rest;
    std::vector<T> F;
    for (std::int64_t k = 0; k < ns; ++k) {
        std::int64_t f = s.super[u(k)], l = s.super[u(k + 1)];
        idx.clear();
        for (std::int64_t j = f; j < l; ++j) {
            idx.push_back(static_cast<std::int32_t>(j));
        }
        for (std::int64_t c : kids[u(k)]) {
            const Contribution<T>& ch = cb[u(c)];
            idx.insert(idx.end(), ch.idx.begin(), ch.idx.begin() + ch.delayed);
        }
        auto npc = static_cast<std::int64_t>(idx.size());
        for (std::int64_t t = 0; t < npc; ++t) {
            where[u(idx[u(t)])] = t;
        }
        rest.clear();
        auto add_rest = [&](std::int32_t i) {
            if (where[u(i)] == -1) {
                where[u(i)] = -2;
                rest.push_back(i);
            }
        };
        for (std::int64_t j = f; j < l; ++j) {
            for (std::int64_t q = s.lptr[u(j)]; q < s.lptr[u(j + 1)]; ++q) {
                add_rest(s.lrow[u(q)]);
            }
        }
        for (std::int64_t c : kids[u(k)]) {
            for (std::int32_t i : cb[u(c)].idx) {
                add_rest(i);
            }
        }
        std::sort(rest.begin(), rest.end());
        idx.insert(idx.end(), rest.begin(), rest.end());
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
        for (std::int64_t c : kids[u(k)]) {
            Contribution<T>& ch = cb[u(c)];
            auto m = static_cast<std::int64_t>(ch.idx.size());
            for (std::int64_t b = 0; b < m; ++b) {
                std::int64_t pb = where[u(ch.idx[u(b)])];
                for (std::int64_t a = 0; a < m; ++a) {
                    F[u(where[u(ch.idx[u(a)])] + pb * nf)] += ch.values[u(a + b * m)];
                }
            }
            ch = Contribution<T>{};
        }
        FrontWork<T> w(nf, npc, idx, F);
        std::size_t first_pivot = out.psize.size();
        std::int64_t p = w.eliminate(s.sparent[u(k)] < 0, out.psize, function);
        w.finish(p, out.psize.data() + first_pivot);
        // The front's results: variables, the L block, D.
        out.idx.insert(out.idx.end(), idx.begin(), idx.end());
        out.front_ptr.push_back(static_cast<std::int64_t>(out.idx.size()));
        out.npiv.push_back(p);
        std::size_t base = out.L.size();
        out.L.resize(base + u(nf * p), T{});
        for (std::int64_t c = 0; c < p; ++c) {
            std::uint8_t size = out.psize[first_pivot + u(c)];
            out.d.push_back(real_part(F[u(c + c * nf)]));
            out.e.push_back(size == 2 ? F[u(c + 1 + c * nf)] : T{});
            std::int64_t from = size == 2 ? c + 2 : c + 1;
            for (std::int64_t i = from; i < nf; ++i) {
                out.L[base + u(i + c * nf)] = F[u(i + c * nf)];
            }
        }
        out.lptr.push_back(static_cast<std::int64_t>(out.L.size()));
        for (std::int64_t t = 0; t < nf; ++t) {
            where[u(idx[u(t)])] = -1;
        }
        // The contribution block for the parent: delayed columns first, then the rows below.
        if (s.sparent[u(k)] >= 0) {
            Contribution<T>& mine = cb[u(k)];
            mine.idx.assign(idx.begin() + p, idx.end());
            mine.delayed = npc - p;
            std::int64_t m = nf - p;
            mine.values.resize(u(m * m));
            for (std::int64_t b = 0; b < m; ++b) {
                std::memcpy(mine.values.data() + b * m, F.data() + (p + (p + b) * nf),
                            static_cast<std::size_t>(m) * sizeof(T));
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
}

namespace {

template <class T, class B>
void solve_typed(const Factor& f, B* y, std::int64_t k) {
    const LdltParts& parts = std::get<LdltParts>(f.parts);
    const std::int64_t* front_ptr = data_of<std::int64_t>(parts.front_ptr);
    const std::int32_t* idx = data_of<std::int32_t>(parts.idx);
    const std::int64_t* npiv = data_of<std::int64_t>(parts.npiv);
    const std::int64_t* lptr = data_of<std::int64_t>(parts.lptr);
    const std::uint8_t* psize = data_of<std::uint8_t>(parts.psize);
    const T* d = data_of<T>(parts.d);
    const T* e = data_of<T>(parts.e);
    const T* L = data_of<T>(f.values);
    std::int64_t fronts = parts.npiv.size();
    // Each front gathers its rows of y into a dense block x (nf x k, row-major), works on it
    // with contiguous columns of L, and scatters it back. Every entry of y receives the same
    // operations in the same order as a column-by-column sweep over the sparse rows.
    std::int64_t widest = 0;
    for (std::int64_t q = 0; q < fronts; ++q) {
        widest = std::max(widest, front_ptr[q + 1] - front_ptr[q]);
    }
    std::vector<B> x(u(widest * k));
    std::vector<B> acc(u(2 * k));
    auto gather = [&](const std::int32_t* fi, std::int64_t nf) {
        if (k == 1) {
            for (std::int64_t i = 0; i < nf; ++i) {
                x[u(i)] = y[fi[i]];
            }
            return;
        }
        for (std::int64_t i = 0; i < nf; ++i) {
            std::copy(y + fi[i] * k, y + (fi[i] + 1) * k, x.data() + i * k);
        }
    };
    auto scatter = [&](const std::int32_t* fi, std::int64_t nf) {
        if (k == 1) {
            for (std::int64_t i = 0; i < nf; ++i) {
                y[fi[i]] = x[u(i)];
            }
            return;
        }
        for (std::int64_t i = 0; i < nf; ++i) {
            std::copy(x.data() + i * k, x.data() + (i + 1) * k, y + fi[i] * k);
        }
    };
    // Forward: L z = b, front by front, column by column.
    std::int64_t pivot = 0;
    std::vector<std::int64_t> first(u(fronts));
    for (std::int64_t q = 0; q < fronts; ++q) {
        first[u(q)] = pivot;
        const std::int32_t* fi = idx + front_ptr[q];
        std::int64_t nf = front_ptr[q + 1] - front_ptr[q], p = npiv[q];
        const T* Lq = L + lptr[q];
        if (k == 1 && p <= kInPlace) {
            // A few pivots update the rows in place, without the gathered block.
            for (std::int64_t c = 0; c < p; ++c) {
                std::uint8_t size = psize[pivot + c];
                if (size == 0) {
                    continue;
                }
                std::int64_t cols = size == 2 ? 2 : 1;
                for (std::int64_t t = 0; t < cols; ++t) {
                    const T* lc = Lq + (c + t) * nf;
                    B v0 = y[fi[c + t]];
                    for (std::int64_t i = c + cols; i < nf; ++i) {
                        y[fi[i]] -= widen<B>(lc[i]) * v0;
                    }
                }
            }
            pivot += p;
            continue;
        }
        gather(fi, nf);
        for (std::int64_t c = 0; c < p; ++c) {
            std::uint8_t size = psize[pivot + c];
            if (size == 0) {
                continue;
            }
            std::int64_t cols = size == 2 ? 2 : 1;
            for (std::int64_t t = 0; t < cols; ++t) {
                const T* lc = Lq + (c + t) * nf;
                const B* xc = x.data() + (c + t) * k;
                if (k == 1) {
                    B v0 = xc[0];
                    for (std::int64_t i = c + cols; i < nf; ++i) {
                        x[u(i)] -= widen<B>(lc[i]) * v0;
                    }
                } else {
                    for (std::int64_t i = c + cols; i < nf; ++i) {
                        B v = widen<B>(lc[i]);
                        B* xi = x.data() + i * k;
                        for (std::int64_t s = 0; s < k; ++s) {
                            xi[s] -= v * xc[s];
                        }
                    }
                }
            }
        }
        scatter(fi, nf);
        pivot += p;
    }
    // D.
    pivot = 0;
    for (std::int64_t q = 0; q < fronts; ++q) {
        const std::int32_t* fi = idx + front_ptr[q];
        for (std::int64_t c = 0; c < npiv[q]; ++c) {
            std::uint8_t size = psize[pivot + c];
            if (size == 1) {
                B dv = widen<B>(d[pivot + c]);
                B* yc = y + fi[c] * k;
                for (std::int64_t s = 0; s < k; ++s) {
                    yc[s] /= dv;
                }
            } else if (size == 2) {
                B a = widen<B>(d[pivot + c]), b = widen<B>(e[pivot + c]);
                B cc = widen<B>(d[pivot + c + 1]);
                B det = a * cc - b * conj_of(b);
                B* y1 = y + fi[c] * k;
                B* y2 = y + fi[c + 1] * k;
                for (std::int64_t s = 0; s < k; ++s) {
                    B v1 = y1[s], v2 = y2[s];
                    y1[s] = (cc * v1 - conj_of(b) * v2) / det;
                    y2[s] = (a * v2 - b * v1) / det;
                }
            }
        }
        pivot += npiv[q];
    }
    // Backward: L^H x = z, fronts and columns in reverse.
    for (std::int64_t q = fronts - 1; q >= 0; --q) {
        const std::int32_t* fi = idx + front_ptr[q];
        std::int64_t nf = front_ptr[q + 1] - front_ptr[q], p = npiv[q];
        const T* Lq = L + lptr[q];
        if (k == 1 && p <= kInPlace) {
            // A few pivots read and write the rows in place.
            for (std::int64_t c = p - 1; c >= 0; --c) {
                std::uint8_t size = psize[first[u(q)] + c];
                if (size == 0) {
                    continue;
                }
                std::int64_t cols = size == 2 ? 2 : 1;
                B sums[2];
                for (std::int64_t t = 0; t < cols; ++t) {
                    const T* lc = Lq + (c + t) * nf;
                    B a0{}, a1{}, a2{}, a3{};
                    std::int64_t i = c + cols;
                    for (; i + 4 <= nf; i += 4) {
                        a0 += widen<B>(conj_of(lc[i])) * y[fi[i]];
                        a1 += widen<B>(conj_of(lc[i + 1])) * y[fi[i + 1]];
                        a2 += widen<B>(conj_of(lc[i + 2])) * y[fi[i + 2]];
                        a3 += widen<B>(conj_of(lc[i + 3])) * y[fi[i + 3]];
                    }
                    for (; i < nf; ++i) {
                        a0 += widen<B>(conj_of(lc[i])) * y[fi[i]];
                    }
                    sums[t] = (a0 + a1) + (a2 + a3);
                }
                for (std::int64_t t = 0; t < cols; ++t) {
                    y[fi[c + t]] -= sums[t];
                }
            }
            continue;
        }
        gather(fi, nf);
        for (std::int64_t c = p - 1; c >= 0; --c) {
            std::uint8_t size = psize[first[u(q)] + c];
            if (size == 0) {
                continue; // handled with its first column
            }
            std::int64_t cols = size == 2 ? 2 : 1;
            for (std::int64_t t = 0; t < cols; ++t) {
                const T* lc = Lq + (c + t) * nf;
                B* a = acc.data() + t * k;
                if (k == 1) {
                    // A dot product with four partial sums, as the Cholesky solve.
                    B a0{}, a1{}, a2{}, a3{};
                    std::int64_t i = c + cols;
                    for (; i + 4 <= nf; i += 4) {
                        a0 += widen<B>(conj_of(lc[i])) * x[u(i)];
                        a1 += widen<B>(conj_of(lc[i + 1])) * x[u(i + 1)];
                        a2 += widen<B>(conj_of(lc[i + 2])) * x[u(i + 2)];
                        a3 += widen<B>(conj_of(lc[i + 3])) * x[u(i + 3)];
                    }
                    for (; i < nf; ++i) {
                        a0 += widen<B>(conj_of(lc[i])) * x[u(i)];
                    }
                    a[0] = (a0 + a1) + (a2 + a3);
                    continue;
                }
                std::fill(a, a + k, B{});
                for (std::int64_t i = c + cols; i < nf; ++i) {
                    B v = widen<B>(conj_of(lc[i]));
                    const B* xi = x.data() + i * k;
                    for (std::int64_t s = 0; s < k; ++s) {
                        a[s] += v * xi[s];
                    }
                }
            }
            for (std::int64_t t = 0; t < cols; ++t) {
                B* xc = x.data() + (c + t) * k;
                for (std::int64_t s = 0; s < k; ++s) {
                    xc[s] -= acc[u(t * k + s)];
                }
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
                solve_typed<T, B>(f, reinterpret_cast<B*>(work.data()), k);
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
