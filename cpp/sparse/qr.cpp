// SPDX-License-Identifier: MIT
/**
 * @file
 * Sparse Householder QR (Davis, "Direct Methods for Sparse Linear Systems", SIAM 2006, chapter
 * 5): column k of R is the reach of column q[k] in the elimination tree of c^H c, the Householder
 * vectors V are built from the rows passed up that tree, and rows are ordered by their leftmost
 * column (with empty rows added when the structure is rank deficient). A tall or square matrix
 * is factored as it is; a wide one through its conjugate transpose. Serial, so the result does
 * not depend on the thread count.
 *
 * QrParts, in the order of the saved state: Vp, Vi (rows in the permuted numbering), Vx, beta,
 * Rp, Ri, Rx (the diagonal last in each column), pinv (int32, row i of the factored matrix is
 * permuted row pinv[i]), m2 (the number of permuted rows; saved as a one-element int64 array),
 * transposed (whether the conjugate transpose was factored; saved as a one-element uint8 array,
 * 1 for true). The factor's values are empty.
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <numeric>
#include <vector>

#include "array/cast.hpp"
#include "array/elementwise.hpp"
#include "base/error.hpp"
#include "sparse/arith.hpp"
#include "sparse/factor.hpp"
#include "sparse/factor_detail.hpp"
#include "sparse/ordering.hpp"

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

/** The factored matrix: a as CSC when it is tall or square, otherwise its conjugate
 * transpose as CSC. */
SparseMatrix factored(const SparseMatrix& a, bool& transposed) {
    transposed = a.rows < a.cols;
    if (!transposed) {
        return a.csr ? asformat(a, false) : a;
    }
    SparseMatrix r = a.csr ? a : asformat(a, true);
    SparseMatrix c = r.transposed(); // CSC of a^T
    c = copy(c);
    if (c.dtype() == DType::Complex64 || c.dtype() == DType::Complex128) {
        c.data = unary(Unary::Conj, c.data, nullptr, "factorize");
    }
    return c;
}

/** Elimination tree of c^H c from the columns of c (in the order q). */
std::vector<std::int64_t> ata_etree(const SparseMatrix& c, const std::vector<std::int32_t>& q) {
    std::int64_t m = c.rows, n = c.cols;
    std::vector<std::int64_t> parent(u(n), -1), ancestor(u(n), -1), prev(u(m), -1);
    const std::int64_t* cp = c.ptr();
    const std::int32_t* ci = c.idx();
    for (std::int64_t k = 0; k < n; ++k) {
        std::int64_t col = q[u(k)];
        for (std::int64_t t = cp[col]; t < cp[col + 1]; ++t) {
            std::int64_t row = ci[t];
            for (std::int64_t i = prev[u(row)]; i != -1 && i < k;) {
                std::int64_t next = ancestor[u(i)];
                ancestor[u(i)] = k;
                if (next == -1) {
                    parent[u(i)] = k;
                }
                i = next;
            }
            prev[u(row)] = k;
        }
    }
    return parent;
}

/** A Householder reflection H = I - beta v v^H with H x = s e_1, v written over x. */
template <class T>
T house(T* x, std::int64_t n, lp::Real<T>& beta) {
    using Rl = lp::Real<T>;
    Rl sigma = 0;
    for (std::int64_t i = 1; i < n; ++i) {
        sigma += std::norm(x[i]);
    }
    Rl a0 = std::abs(x[0]);
    if (sigma == 0 && (!kIsComplex<T> || std::imag(x[0]) == 0)) {
        beta = 0;
        return x[0];
    }
    Rl norm = std::sqrt(a0 * a0 + sigma);
    T phase = a0 > 0 ? x[0] / a0 : T(1);
    T alpha = -phase * norm;
    x[0] -= alpha;
    beta = Rl(1) / (norm * (norm + a0));
    return alpha;
}

template <class T>
void apply_house(const std::int32_t* vi, const T* vx, std::int64_t len, lp::Real<T> beta, T* x) {
    if (beta == 0) {
        return;
    }
    T tau{};
    for (std::int64_t t = 0; t < len; ++t) {
        tau += conj_of(vx[t]) * x[vi[t]];
    }
    tau *= beta;
    for (std::int64_t t = 0; t < len; ++t) {
        x[vi[t]] -= vx[t] * tau;
    }
}

template <class T>
void factor_qr(const SparseMatrix& c, const T* cv, const std::vector<std::int32_t>& q,
               bool transposed, Factor& out, const char* function) {
    std::int64_t m = c.rows, n = c.cols;
    const std::int64_t* cp = c.ptr();
    const std::int32_t* ci = c.idx();
    std::vector<std::int64_t> parent = ata_etree(c, q);
    // Leftmost column of each row (in the order q), and the row permutation.
    std::vector<std::int64_t> leftmost(u(m), -1);
    for (std::int64_t k = n - 1; k >= 0; --k) {
        std::int64_t col = q[u(k)];
        for (std::int64_t t = cp[col]; t < cp[col + 1]; ++t) {
            leftmost[u(ci[t])] = k;
        }
    }
    std::vector<std::int64_t> head(u(n), -1), tail(u(n), -1), nque(u(n), 0), next(u(m), -1);
    for (std::int64_t i = m - 1; i >= 0; --i) {
        std::int64_t k = leftmost[u(i)];
        if (k == -1) {
            continue;
        }
        if (nque[u(k)]++ == 0) {
            tail[u(k)] = i;
        }
        next[u(i)] = head[u(k)];
        head[u(k)] = i;
    }
    std::vector<std::int32_t> pinv(u(m), -1);
    std::int64_t m2 = m;
    for (std::int64_t k = 0; k < n; ++k) {
        std::int64_t i = head[u(k)];
        if (i < 0) {
            ++m2; // an empty row stands in for the missing pivot row
            continue;
        }
        pinv[u(i)] = static_cast<std::int32_t>(k);
        if (--nque[u(k)] <= 0) {
            continue;
        }
        std::int64_t pa = parent[u(k)];
        if (pa != -1) {
            if (nque[u(pa)] == 0) {
                tail[u(pa)] = tail[u(k)];
            }
            next[u(tail[u(k)])] = head[u(pa)];
            head[u(pa)] = next[u(i)];
            nque[u(pa)] += nque[u(k)];
        }
    }
    // Pivot rows took positions 0 .. n - 1 (empty rows included); the others follow.
    {
        std::int64_t k = n;
        for (std::int64_t i = 0; i < m; ++i) {
            if (pinv[u(i)] < 0) {
                pinv[u(i)] = static_cast<std::int32_t>(k++);
            }
        }
    }
    std::vector<std::int64_t> Vp{0}, Rp{0};
    std::vector<std::int32_t> Vi, Ri;
    std::vector<T> Vx, Rx;
    std::vector<lp::Real<T>> beta(u(n), 0);
    std::vector<T> x(u(m2), T{});
    std::vector<std::int64_t> w(u(std::max(m2, n)), -1);
    std::vector<std::int64_t> stack(u(n)), path(u(n));
    for (std::int64_t k = 0; k < n; ++k) {
        std::int64_t vstart = static_cast<std::int64_t>(Vi.size());
        Vi.push_back(static_cast<std::int32_t>(k));
        w[u(k)] = k;
        std::int64_t top = n;
        std::int64_t col = q[u(k)];
        for (std::int64_t t = cp[col]; t < cp[col + 1]; ++t) {
            std::int64_t row = ci[t];
            std::int64_t len = 0;
            for (std::int64_t i = leftmost[u(row)]; i != -1 && w[u(i)] != k; i = parent[u(i)]) {
                path[u(len++)] = i;
                w[u(i)] = k;
            }
            while (len > 0) {
                stack[u(--top)] = path[u(--len)];
            }
            std::int64_t i = pinv[u(row)];
            x[u(i)] = cv[t];
            if (i > k && w[u(i)] < k) {
                Vi.push_back(static_cast<std::int32_t>(i));
                w[u(i)] = k;
            }
        }
        for (std::int64_t s = top; s < n; ++s) {
            std::int64_t i = stack[u(s)];
            apply_house(Vi.data() + Vp[u(i)], Vx.data() + Vp[u(i)], Vp[u(i + 1)] - Vp[u(i)],
                        beta[u(i)], x.data());
            Ri.push_back(static_cast<std::int32_t>(i));
            Rx.push_back(x[u(i)]);
            x[u(i)] = T{};
            if (parent[u(i)] == k) {
                for (std::int64_t t = Vp[u(i)]; t < Vp[u(i + 1)]; ++t) {
                    std::int64_t r = Vi[u(t)];
                    if (w[u(r)] < k) {
                        Vi.push_back(static_cast<std::int32_t>(r));
                        w[u(r)] = k;
                    }
                }
            }
        }
        Vx.resize(Vi.size());
        for (std::size_t t = u(vstart); t < Vi.size(); ++t) {
            Vx[t] = x[u(Vi[t])];
            x[u(Vi[t])] = T{};
        }
        T diag =
            house(Vx.data() + vstart, static_cast<std::int64_t>(Vi.size()) - vstart, beta[u(k)]);
        if (diag == T{}) {
            throw LinAlgError(std::string(function) + ": the matrix is rank deficient (" +
                              (transposed ? "row " : "column ") + std::to_string(col) +
                              " depends on the ones before it in the column ordering); use "
                              "iterative_least_squares with damp > 0");
        }
        Ri.push_back(static_cast<std::int32_t>(k));
        Rx.push_back(diag);
        Vp.push_back(static_cast<std::int64_t>(Vi.size()));
        Rp.push_back(static_cast<std::int64_t>(Ri.size()));
    }
    std::vector<T> beta_t(beta.begin(), beta.end());
    out.values = NDArray::allocate(out.dtype, {0});
    out.parts = QrParts{.Vp = to_ndarray(Vp, DType::Int64),
                        .Vi = to_ndarray(Vi, DType::Int32),
                        .Vx = to_ndarray(Vx, out.dtype),
                        .beta = to_ndarray(beta_t, out.dtype),
                        .Rp = to_ndarray(Rp, DType::Int64),
                        .Ri = to_ndarray(Ri, DType::Int32),
                        .Rx = to_ndarray(Rx, out.dtype),
                        .pinv = to_ndarray(pinv, DType::Int32),
                        .m2 = m2,
                        .transposed = transposed};
}

/** The least-squares solution of the factored c (tall): x = R^{-1} (Q^H P b), b of c.rows rows,
 * x of c.cols rows (the factor's column order applied by the caller). */
template <class T, class B>
void ls_typed(const Factor& f, const B* b, B* x, std::int64_t k) {
    std::int64_t n = f.symbolic->n;
    const QrParts& parts = std::get<QrParts>(f.parts);
    const std::int64_t* Vp = data_of<std::int64_t>(parts.Vp);
    const std::int32_t* Vi = data_of<std::int32_t>(parts.Vi);
    const T* Vx = data_of<T>(parts.Vx);
    const T* beta = data_of<T>(parts.beta);
    const std::int64_t* Rp = data_of<std::int64_t>(parts.Rp);
    const std::int32_t* Ri = data_of<std::int32_t>(parts.Ri);
    const T* Rx = data_of<T>(parts.Rx);
    const std::int32_t* pinv = data_of<std::int32_t>(parts.pinv);
    std::int64_t m2 = parts.m2;
    std::int64_t mrows = parts.pinv.size();
    const std::int32_t* q = f.symbolic->perm.data();
    std::vector<B> y(u(m2));
    for (std::int64_t c = 0; c < k; ++c) {
        std::fill(y.begin(), y.end(), B{});
        for (std::int64_t i = 0; i < mrows; ++i) {
            y[u(pinv[i])] = b[i * k + c];
        }
        for (std::int64_t j = 0; j < n; ++j) {
            B be = widen<B>(beta[j]);
            if (be == B{}) {
                continue;
            }
            B tau{};
            for (std::int64_t t = Vp[j]; t < Vp[j + 1]; ++t) {
                tau += widen<B>(conj_of(Vx[t])) * y[u(Vi[t])];
            }
            tau *= be;
            for (std::int64_t t = Vp[j]; t < Vp[j + 1]; ++t) {
                y[u(Vi[t])] -= widen<B>(Vx[t]) * tau;
            }
        }
        for (std::int64_t j = n - 1; j >= 0; --j) {
            y[u(j)] /= widen<B>(Rx[Rp[j + 1] - 1]);
            B v = y[u(j)];
            for (std::int64_t t = Rp[j]; t < Rp[j + 1] - 1; ++t) {
                y[u(Ri[t])] -= widen<B>(Rx[t]) * v;
            }
        }
        for (std::int64_t j = 0; j < n; ++j) {
            x[q[j] * k + c] = y[u(j)];
        }
    }
}

/** The minimum-norm solution of c^H x = b (c tall): x = P^T Q [R^{-H} b_q; 0], b of c.cols
 * rows, x of c.rows rows. */
template <class T, class B>
void mn_typed(const Factor& f, const B* b, B* x, std::int64_t k) {
    std::int64_t n = f.symbolic->n;
    const QrParts& parts = std::get<QrParts>(f.parts);
    const std::int64_t* Vp = data_of<std::int64_t>(parts.Vp);
    const std::int32_t* Vi = data_of<std::int32_t>(parts.Vi);
    const T* Vx = data_of<T>(parts.Vx);
    const T* beta = data_of<T>(parts.beta);
    const std::int64_t* Rp = data_of<std::int64_t>(parts.Rp);
    const std::int32_t* Ri = data_of<std::int32_t>(parts.Ri);
    const T* Rx = data_of<T>(parts.Rx);
    const std::int32_t* pinv = data_of<std::int32_t>(parts.pinv);
    std::int64_t m2 = parts.m2;
    std::int64_t mrows = parts.pinv.size();
    const std::int32_t* q = f.symbolic->perm.data();
    std::vector<B> y(u(m2));
    for (std::int64_t c = 0; c < k; ++c) {
        std::fill(y.begin(), y.end(), B{});
        for (std::int64_t j = 0; j < n; ++j) {
            y[u(j)] = b[q[j] * k + c];
        }
        // R^H u = w, forward by columns of R.
        for (std::int64_t j = 0; j < n; ++j) {
            B s = y[u(j)];
            for (std::int64_t t = Rp[j]; t < Rp[j + 1] - 1; ++t) {
                s -= widen<B>(conj_of(Rx[t])) * y[u(Ri[t])];
            }
            y[u(j)] = s / widen<B>(conj_of(Rx[Rp[j + 1] - 1]));
        }
        // Q = H_0 H_1 ... H_(n-1): apply in reverse order.
        for (std::int64_t j = n - 1; j >= 0; --j) {
            B be = widen<B>(beta[j]);
            if (be == B{}) {
                continue;
            }
            B tau{};
            for (std::int64_t t = Vp[j]; t < Vp[j + 1]; ++t) {
                tau += widen<B>(conj_of(Vx[t])) * y[u(Vi[t])];
            }
            tau *= be;
            for (std::int64_t t = Vp[j]; t < Vp[j + 1]; ++t) {
                y[u(Vi[t])] -= widen<B>(Vx[t]) * tau;
            }
        }
        for (std::int64_t i = 0; i < mrows; ++i) {
            x[i * k + c] = y[u(pinv[i])];
        }
    }
}

double parity_of(const std::int32_t* p, std::int64_t n) {
    std::vector<char> seen(u(n), 0);
    double sign = 1;
    for (std::int64_t i = 0; i < n; ++i) {
        if (seen[u(i)]) {
            continue;
        }
        std::int64_t len = 0;
        for (std::int64_t j = i; !seen[u(j)]; j = p[j]) {
            seen[u(j)] = 1;
            ++len;
        }
        if (len % 2 == 0) {
            sign = -sign;
        }
    }
    return sign;
}

} // namespace

std::vector<std::int32_t> qr_ordering(const SparseMatrix& a, const std::string& ordering) {
    bool transposed = false;
    SparseMatrix c = factored(a, transposed);
    std::int64_t n = c.cols;
    if (ordering == "natural") {
        std::vector<std::int32_t> q(u(n));
        std::iota(q.begin(), q.end(), 0);
        return q;
    }
    std::vector<std::int64_t> colptr(c.ptr(), c.ptr() + n + 1);
    std::vector<std::int32_t> rowind(c.idx(), c.idx() + c.nnz());
    if (ordering == "amd") {
        // AMD on the pattern of c^H c.
        SparseMatrix pattern = with_values(c, NDArray::allocate(DType::Bool, {c.nnz()}, true));
        SparseMatrix rows = asformat(pattern, true);
        Graph g;
        g.n = n;
        std::vector<std::vector<std::int32_t>> adj(u(n));
        for (std::int64_t i = 0; i < c.rows; ++i) {
            for (std::int64_t s = rows.ptr()[i]; s < rows.ptr()[i + 1]; ++s) {
                for (std::int64_t t = rows.ptr()[i]; t < rows.ptr()[i + 1]; ++t) {
                    if (s != t) {
                        adj[u(rows.idx()[s])].push_back(rows.idx()[t]);
                    }
                }
            }
        }
        g.ptr.push_back(0);
        for (auto& v : adj) {
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());
            g.adj.insert(g.adj.end(), v.begin(), v.end());
            g.ptr.push_back(static_cast<std::int64_t>(g.adj.size()));
        }
        return amd(g);
    }
    return colamd(c.rows, n, colptr, rowind);
}

void qr_numeric(Factor& out, const SparseMatrix& a, const char* function) {
    bool transposed = false;
    SparseMatrix c = factored(a, transposed);
    WarningFlags ignored;
    NDArray vals = c.data.dtype() == out.dtype ? c.data : cast(c.data, out.dtype, ignored);
    visit_float(out.dtype, [&]<class T>() {
        factor_qr<T>(c, data_of<T>(vals), out.symbolic->perm, transposed, out, function);
    });
}

NDArray qr_solve(const Factor& f, const NDArray& b, DType d, bool transpose) {
    const QrParts& parts = std::get<QrParts>(f.parts);
    bool factored_t = parts.transposed;
    // The factored c is a (tall) or a^H (wide). Solving a x = b is least squares on c, or the
    // minimum-norm solution of c^H x = b; a^T x = b is conj of the other one on conj(b).
    bool least_squares = factored_t == transpose;
    bool conj_io = transpose && (d == DType::Complex64 || d == DType::Complex128);
    std::int64_t k = b.ndim() == 2 ? b.shape()[1] : 1;
    std::int64_t crow = parts.pinv.size(), ccol = f.symbolic->n;
    std::int64_t out_rows = least_squares ? ccol : crow;
    WarningFlags ignored;
    NDArray bc = cast(b.c_contiguous() ? b : b.copy(), d, ignored);
    if (conj_io) {
        bc = unary(Unary::Conj, bc, nullptr, "factor_solve");
    }
    NDArray x = NDArray::allocate(d, b.ndim() == 2 ? Shape{out_rows, k} : Shape{out_rows});
    visit_float(f.dtype, [&]<class T>() {
        visit_float(d, [&]<class B>() {
            if constexpr ((kIsComplex<B> || !kIsComplex<T>) &&
                          sizeof(lp::Real<B>) >= sizeof(lp::Real<T>)) {
                const B* bv = reinterpret_cast<const B*>(bc.data());
                B* xv = reinterpret_cast<B*>(x.data());
                if (least_squares) {
                    ls_typed<T, B>(f, bv, xv, k);
                } else {
                    mn_typed<T, B>(f, bv, xv, k);
                }
            }
        });
    });
    if (conj_io) {
        x = unary(Unary::Conj, x, nullptr, "factor_solve");
    }
    return x;
}

void qr_logdet(const Factor& f, double& logabs, std::complex<double>& phase) {
    std::int64_t n = f.symbolic->n;
    logabs = 0;
    const QrParts& parts = std::get<QrParts>(f.parts);
    phase = parity_of(data_of<std::int32_t>(parts.pinv), parts.pinv.size()) *
            parity_of(f.symbolic->perm.data(), n);
    visit_float(f.dtype, [&]<class T>() {
        const std::int64_t* Rp = data_of<std::int64_t>(parts.Rp);
        const T* Rx = data_of<T>(parts.Rx);
        const T* beta = data_of<T>(parts.beta);
        for (std::int64_t j = 0; j < n; ++j) {
            T dgl = Rx[Rp[j + 1] - 1];
            double mag = static_cast<double>(std::abs(dgl));
            logabs += std::log(mag);
            if constexpr (kIsComplex<T>) {
                phase *= std::complex<double>(static_cast<double>(dgl.real()) / mag,
                                              static_cast<double>(dgl.imag()) / mag);
            } else {
                phase *= dgl < T(0) ? -1.0 : 1.0;
            }
            if (beta[j] != T{}) {
                phase = -phase; // each reflection has determinant -1
            }
        }
    });
}

std::int64_t qr_nnz(const Factor& f) {
    const QrParts& parts = std::get<QrParts>(f.parts);
    return parts.Vi.size() + parts.Ri.size();
}

} // namespace pyst::sparse::detail
