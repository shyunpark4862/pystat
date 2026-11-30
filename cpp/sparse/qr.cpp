// SPDX-License-Identifier: MIT
/**
 * @file
 * Multifrontal sparse Householder QR (docs/design/sparse.md section 7). A tall or square matrix
 * c is factored as it is, a wide one through its conjugate transpose.
 *
 * Analysis: the columns are in the order of the analysis (a fill-reducing ordering postordered
 * along the column elimination tree, the elimination tree of c^H c), and each row of c belongs
 * to the column of its leftmost entry. The column counts of R (Gilbert, Ng and Peyton 1994, in
 * the form for c^H c) give the fundamental supernodes, which merge into their parents while the
 * explicit zeros of R stay a small share (CHOLMOD's relaxed amalgamation); each merged
 * supernode is a front.
 *
 * Numeric phase, front by front in postorder: a front is a dense column-major matrix over its
 * pivot columns and the columns its rows reach. It holds the rows of c that belong to its pivot
 * columns and the contribution blocks of its children, sorted by their leftmost column (a
 * staircase), so that the reflection of column j touches only the rows up to the staircase. The
 * front is reduced to upper trapezoidal form by Householder reflections I - tau v v^H with
 * v[0] = 1 and tau real, in panels of kTileRows columns, each followed by its block reflector
 * on the rest of the front (pystat's own tiled kernels; the reflections one at a time when that
 * update is tiny). Fronts of kAccelerate entries or more go in panels of kPanel columns whose
 * block reflectors run by Accelerate. The pivot rows are rows of R; the rows below them, up to
 * min(rows, columns), are the contribution block passed to the parent; the rows below those are
 * zero.
 *
 * Threads: subtrees of fronts below kAccelerate are tasks of parallel_for, each front computed
 * by the same code on any thread into its own place in the factor; the fronts above them follow
 * in postorder on the calling thread (where Accelerate may run). Every choice of kernel depends
 * on the structure only, so the bits do not depend on the thread count.
 *
 * Every row of a front is a row of c (its slot) carried up the tree, so Q^H b is applied front by
 * front to the entries of b at the front's slots.
 *
 * QrParts, in the order of the saved state: front (int64: the first column of each front, and
 * n), cols_ptr and cols (int32: each front's columns in the analysis's numbering, its pivots
 * first), rows_ptr and rows (int32: the slot of each row of each front, in the front's order),
 * h_ptr (int64: the first reflection of each front), vlen (int32: the rows each reflection spans,
 * its unit entry included), tau, v_ptr and v (the entries of each front's reflections below their
 * unit entries, packed in order), r_ptr and r (each front's rows of R, pivots x columns,
 * column-major, zero below the diagonal), m (the rows of the factored matrix; a one-element int64
 * array) and transposed (whether the conjugate transpose was factored; a one-element uint8 array,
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
#include "base/thread_pool.hpp"
#include "sparse/arith.hpp"
#include "sparse/factor.hpp"
#include "sparse/factor_detail.hpp"
#include "sparse/ordering.hpp"

namespace pyst::sparse::detail {

namespace {

/** Columns reduced together before Accelerate updates the rest of a front of at least
 * kAccelerate entries. */
constexpr std::int64_t kPanel = 32;
constexpr std::int64_t kAccelerate = 256 * 256;

/** Below this size (rows x columns x reflections) a panel of pystat's own kernels updates the
 * rest of its front by its reflections one at a time. */
constexpr std::int64_t kBlocked = 4096;

/** The largest work (entries of the fronts, and rows times columns of the reflections) of a
 * subtree that one thread factors as a task. */
constexpr std::int64_t kTaskWork = std::int64_t{1} << 22;

/** Relaxed amalgamation (CHOLMOD's defaults): a supernode merges into its parent when the merged
 * one has at most kRelaxCols[i] columns and explicit zeros below the share kRelaxZeros[i] of its
 * rows of R, for some i, or zeros below the last share at any width. */
constexpr std::int64_t kRelaxCols[3] = {4, 16, 48};
constexpr double kRelaxZeros[3] = {0.8, 0.1, 0.05};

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
    if (is_complex(c.dtype())) {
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

/** The structure of the factorization of c with its columns in the order q (postordered). */
struct Analysis {
    // c[:, q] by rows: the column (new numbering) and the source entry of c of each entry, in
    // increasing column order.
    std::vector<std::int64_t> row_ptr;
    std::vector<std::int32_t> row_col;
    std::vector<std::int64_t> row_src;
    // The rows of each column's leftmost entries: left_rows[left_ptr[k] .. left_ptr[k + 1]).
    std::vector<std::int64_t> left_ptr;
    std::vector<std::int32_t> left_rows;
    // The first column of each front, and n; the parent front of each front (or -1).
    std::vector<std::int64_t> front;
    std::vector<std::int64_t> front_parent;
};

/** Column counts of R, the rows of the Cholesky factor of c^H c (Gilbert, Ng and Peyton 1994):
 * each row of c takes part at its leftmost column, where its entries are the row subtrees. */
std::vector<std::int64_t> r_counts(const Analysis& an, const std::vector<std::int64_t>& parent,
                                   std::vector<std::int64_t>& children) {
    auto n = static_cast<std::int64_t>(parent.size());
    std::vector<std::int64_t> count(u(n), 0), first(u(n), -1), maxfirst(u(n), -1),
        prevleaf(u(n), -1), anc(u(n));
    children.assign(u(n), 0);
    for (std::int64_t k = 0; k < n; ++k) {
        count[u(k)] = first[u(k)] == -1 ? 1 : 0;
        for (std::int64_t j = k; j != -1 && first[u(j)] == -1; j = parent[u(j)]) {
            first[u(j)] = k;
        }
        anc[u(k)] = k;
    }
    for (std::int64_t j = 0; j < n; ++j) {
        if (parent[u(j)] != -1) {
            --count[u(parent[u(j)])];
            ++children[u(parent[u(j)])];
        }
        for (std::int64_t s = an.left_ptr[u(j)]; s < an.left_ptr[u(j + 1)]; ++s) {
            std::int64_t row = an.left_rows[u(s)];
            for (std::int64_t t = an.row_ptr[u(row)]; t < an.row_ptr[u(row + 1)]; ++t) {
                std::int64_t i = an.row_col[u(t)];
                if (i <= j || first[u(j)] <= maxfirst[u(i)]) {
                    continue; // j is not a leaf of the subtree of i
                }
                maxfirst[u(i)] = first[u(j)];
                std::int64_t jprev = prevleaf[u(i)];
                prevleaf[u(i)] = j;
                ++count[u(j)];
                if (jprev != -1) {
                    std::int64_t root = jprev;
                    while (root != anc[u(root)]) {
                        root = anc[u(root)];
                    }
                    for (std::int64_t x = jprev; x != root;) {
                        std::int64_t next = anc[u(x)];
                        anc[u(x)] = root;
                        x = next;
                    }
                    --count[u(root)];
                }
            }
        }
        if (parent[u(j)] != -1) {
            anc[u(j)] = parent[u(j)];
        }
    }
    for (std::int64_t j = 0; j < n; ++j) {
        if (parent[u(j)] != -1) {
            count[u(parent[u(j)])] += count[u(j)];
        }
    }
    return count;
}

/** The fronts: fundamental supernodes, each merged into its parent when it is the parent's last
 * child and the merged rows of R keep few explicit zeros. */
void find_fronts(Analysis& an, const std::vector<std::int64_t>& parent) {
    auto n = static_cast<std::int64_t>(parent.size());
    std::vector<std::int64_t> children;
    std::vector<std::int64_t> count = r_counts(an, parent, children);
    std::vector<std::int64_t> super{0};
    for (std::int64_t j = 1; j < n; ++j) {
        bool chain =
            parent[u(j - 1)] == j && count[u(j - 1)] == count[u(j)] + 1 && children[u(j)] == 1;
        if (!chain) {
            super.push_back(j);
        }
    }
    if (n > 0) {
        super.push_back(n);
    }
    auto ns = static_cast<std::int64_t>(super.size()) - 1;
    std::vector<std::int64_t> of_col(u(n));
    for (std::int64_t s = 0; s < ns; ++s) {
        for (std::int64_t j = super[u(s)]; j < super[u(s + 1)]; ++j) {
            of_col[u(j)] = s;
        }
    }
    // Groups of merged supernodes are ranges that grow downwards from their top, which holds
    // their columns, the width of their first row of R and their explicit zeros.
    std::vector<std::int64_t> group(u(ns)), cols(u(ns)), width(u(ns));
    std::vector<double> zeros(u(ns), 0.0);
    for (std::int64_t s = 0; s < ns; ++s) {
        group[u(s)] = s;
        cols[u(s)] = super[u(s + 1)] - super[u(s)];
        width[u(s)] = count[u(super[u(s)])];
    }
    for (std::int64_t s = ns - 2; s >= 0; --s) {
        std::int64_t pc = parent[u(super[u(s + 1)] - 1)];
        if (pc == -1 || of_col[u(pc)] != s + 1) {
            continue; // not the last child of its parent
        }
        std::int64_t g = group[u(s + 1)];
        auto nc = static_cast<double>(cols[u(s)] + cols[u(g)]);
        std::int64_t w = cols[u(s)] + width[u(g)];
        double z =
            zeros[u(g)] + static_cast<double>(cols[u(s)]) * static_cast<double>(w - width[u(s)]);
        double total = nc * static_cast<double>(w) - nc * (nc - 1) / 2;
        double share = z / total;
        bool merge = nc <= static_cast<double>(kRelaxCols[0]) || share < kRelaxZeros[2];
        for (int i = 1; i < 3; ++i) {
            merge =
                merge || (nc <= static_cast<double>(kRelaxCols[i]) && share < kRelaxZeros[i - 1]);
        }
        if (merge) {
            group[u(s)] = g;
            cols[u(g)] += cols[u(s)];
            width[u(g)] = w;
            zeros[u(g)] = z;
        }
    }
    an.front.clear();
    for (std::int64_t s = 0; s < ns; ++s) {
        if (s == 0 || group[u(s)] != group[u(s - 1)]) {
            an.front.push_back(super[u(s)]);
        }
    }
    an.front.push_back(n);
    auto nf = static_cast<std::int64_t>(an.front.size()) - 1;
    for (std::int64_t f = 0; f < nf; ++f) {
        for (std::int64_t j = an.front[u(f)]; j < an.front[u(f + 1)]; ++j) {
            of_col[u(j)] = f;
        }
    }
    an.front_parent.assign(u(nf), -1);
    for (std::int64_t f = 0; f < nf; ++f) {
        std::int64_t pc = parent[u(an.front[u(f + 1)] - 1)];
        an.front_parent[u(f)] = pc == -1 ? -1 : of_col[u(pc)];
    }
}

Analysis analyse(const SparseMatrix& c, const std::vector<std::int32_t>& q) {
    std::int64_t m = c.rows, n = c.cols;
    const std::int64_t* cp = c.ptr();
    const std::int32_t* ci = c.idx();
    Analysis an;
    an.row_ptr.assign(u(m + 1), 0);
    for (std::int64_t t = 0; t < c.nnz(); ++t) {
        ++an.row_ptr[u(ci[t]) + 1];
    }
    std::partial_sum(an.row_ptr.begin(), an.row_ptr.end(), an.row_ptr.begin());
    an.row_col.resize(u(c.nnz()));
    an.row_src.resize(u(c.nnz()));
    {
        std::vector<std::int64_t> next(an.row_ptr.begin(), an.row_ptr.end() - 1);
        for (std::int64_t k = 0; k < n; ++k) {
            std::int64_t col = q[u(k)];
            for (std::int64_t t = cp[col]; t < cp[col + 1]; ++t) {
                std::int64_t at = next[u(ci[t])]++;
                an.row_col[u(at)] = static_cast<std::int32_t>(k);
                an.row_src[u(at)] = t;
            }
        }
    }
    an.left_ptr.assign(u(n + 1), 0);
    for (std::int64_t i = 0; i < m; ++i) {
        if (an.row_ptr[u(i)] < an.row_ptr[u(i + 1)]) {
            ++an.left_ptr[u(an.row_col[u(an.row_ptr[u(i)])]) + 1];
        }
    }
    std::partial_sum(an.left_ptr.begin(), an.left_ptr.end(), an.left_ptr.begin());
    an.left_rows.resize(u(an.left_ptr[u(n)]));
    {
        std::vector<std::int64_t> next(an.left_ptr.begin(), an.left_ptr.end() - 1);
        for (std::int64_t i = 0; i < m; ++i) {
            if (an.row_ptr[u(i)] < an.row_ptr[u(i + 1)]) {
                an.left_rows[u(next[u(an.row_col[u(an.row_ptr[u(i)])])]++)] =
                    static_cast<std::int32_t>(i);
            }
        }
    }
    find_fronts(an, ata_etree(c, q));
    return an;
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
    if (sigma == 0 && (!is_complex_v<T> || std::imag(x[0]) == 0)) {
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

/** x^H y over len entries: eight interleaved partial sums (four for complex), added in pairs.
 */
template <class T>
T dot_conj(const T* x, const T* y, std::int64_t len) {
    if constexpr (is_complex_v<T>) {
        using Rl = lp::Real<T>;
        const auto* xs = reinterpret_cast<const Rl*>(x);
        const auto* ys = reinterpret_cast<const Rl*>(y);
        Rl re[4] = {}, im[4] = {};
        std::int64_t t = 0;
        for (; t + 4 <= len; t += 4) {
            for (int l = 0; l < 4; ++l) {
                Rl xr = xs[2 * (t + l)], xi = xs[2 * (t + l) + 1];
                Rl yr = ys[2 * (t + l)], yi = ys[2 * (t + l) + 1];
                re[l] += xr * yr + xi * yi;
                im[l] += xr * yi - xi * yr;
            }
        }
        for (int l = 0; t < len; ++t, ++l) {
            Rl xr = xs[2 * t], xi = xs[2 * t + 1], yr = ys[2 * t], yi = ys[2 * t + 1];
            re[l] += xr * yr + xi * yi;
            im[l] += xr * yi - xi * yr;
        }
        return T((re[0] + re[1]) + (re[2] + re[3]), (im[0] + im[1]) + (im[2] + im[3]));
    } else {
        T acc[8] = {};
        std::int64_t t = 0;
        for (; t + 8 <= len; t += 8) {
            for (int l = 0; l < 8; ++l) {
                acc[l] += x[t + l] * y[t + l];
            }
        }
        for (int l = 0; t < len; ++t, ++l) {
            acc[l] += x[t] * y[t];
        }
        return ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    }
}

/** y -= x s over len entries. */
template <class T>
void axpy_minus(const T* x, T s, T* y, std::int64_t len) {
    if constexpr (is_complex_v<T>) {
        using Rl = lp::Real<T>;
        const auto* xs = reinterpret_cast<const Rl*>(x);
        auto* ys = reinterpret_cast<Rl*>(y);
        Rl sr = s.real(), si = s.imag();
        for (std::int64_t t = 0; t < len; ++t) {
            Rl xr = xs[2 * t], xi = xs[2 * t + 1];
            ys[2 * t] -= xr * sr - xi * si;
            ys[2 * t + 1] -= xr * si + xi * sr;
        }
    } else {
        for (std::int64_t t = 0; t < len; ++t) {
            y[t] -= x[t] * s;
        }
    }
}

/** y_c -= beta (x^H y_c) x for the columns y_c = a + col * m, col in [c0, c1), over len rows.
 */
template <class T>
void apply_unscaled(const T* x, std::int64_t len, lp::Real<T> beta, T* a, std::int64_t m,
                    std::int64_t c0, std::int64_t c1) {
    for (std::int64_t col = c0; col < c1; ++col) {
        T* y = a + col * m;
        axpy_minus(x, T(dot_conj(x, y, len) * beta), y, len);
    }
}

/**
 * Reflect columns j0 .. j1 - 1 of the front a (column-major, leading dimension m), each applied
 * to the columns after it up to jend. A reflection is applied with the vector as house leaves
 * it, then stored with a unit first entry (below the diagonal, R's entry on it) and tau.
 */
template <class T>
void reflect(T* a, std::int64_t m, std::int64_t j0, std::int64_t j1, std::int64_t jend,
             const std::int32_t* vlen, T* tau) {
    using Rl = lp::Real<T>;
    for (std::int64_t j = j0; j < j1; ++j) {
        T* x = a + j + j * m;
        std::int64_t len = vlen[j];
        Rl beta = 0;
        T alpha = house(x, len, beta);
        tau[j] = T{};
        if (beta != 0) {
            apply_unscaled(x, len, beta, a + j, m, j + 1, jend);
            T v0 = x[0];
            for (std::int64_t t = 1; t < len; ++t) {
                x[t] /= v0;
            }
            tau[j] = T(beta * std::norm(v0));
        }
        x[0] = alpha;
    }
}

/** Rows and columns of the tiles of the matrix products of tile_update; its panels have at most
 * kTileRows reflections. */
constexpr std::int64_t kTileRows = 8;
constexpr std::int64_t kTileCols = 4;

/**
 * out[jj * kTileRows + r] = sum over p < np, in order, of a[p * lda + r] * b[jj * ldb + p] for
 * r < mr <= kTileRows and jj < nr <= kTileCols: one tile of a matrix product whose left factor
 * is read by rows of kTileRows entries.
 */
template <class T>
void tile_product(const T* a, std::int64_t lda, const T* b, std::int64_t ldb, std::int64_t np,
                  std::int64_t mr, std::int64_t nr, T* out) {
    T s[kTileCols][kTileRows] = {};
    if (mr == kTileRows && nr == kTileCols) {
        for (std::int64_t p = 0; p < np; ++p) {
            const T* ap = a + p * lda;
            T b0 = b[p], b1 = b[ldb + p], b2 = b[2 * ldb + p], b3 = b[3 * ldb + p];
            for (std::int64_t r = 0; r < kTileRows; ++r) {
                s[0][r] += ap[r] * b0;
                s[1][r] += ap[r] * b1;
                s[2][r] += ap[r] * b2;
                s[3][r] += ap[r] * b3;
            }
        }
    } else {
        for (std::int64_t p = 0; p < np; ++p) {
            const T* ap = a + p * lda;
            for (std::int64_t jj = 0; jj < nr; ++jj) {
                T bv = b[jj * ldb + p];
                for (std::int64_t r = 0; r < mr; ++r) {
                    s[jj][r] += ap[r] * bv;
                }
            }
        }
    }
    for (std::int64_t jj = 0; jj < kTileCols; ++jj) {
        for (std::int64_t r = 0; r < kTileRows; ++r) {
            out[jj * kTileRows + r] = s[jj][r];
        }
    }
}

/** c (mr x nr, leading dimension ldc) -= the tile product of a and b as in tile_product, each
 * entry's sum in order starting from c. */
template <class T>
void tile_subtract(const T* a, std::int64_t lda, const T* b, std::int64_t ldb, std::int64_t np,
                   std::int64_t mr, std::int64_t nr, T* c, std::int64_t ldc) {
    if (mr == kTileRows && nr == kTileCols) {
        T s[kTileCols][kTileRows];
        for (std::int64_t jj = 0; jj < kTileCols; ++jj) {
            for (std::int64_t r = 0; r < kTileRows; ++r) {
                s[jj][r] = c[jj * ldc + r];
            }
        }
        for (std::int64_t p = 0; p < np; ++p) {
            const T* ap = a + p * lda;
            T b0 = b[p], b1 = b[ldb + p], b2 = b[2 * ldb + p], b3 = b[3 * ldb + p];
            for (std::int64_t r = 0; r < kTileRows; ++r) {
                s[0][r] -= ap[r] * b0;
                s[1][r] -= ap[r] * b1;
                s[2][r] -= ap[r] * b2;
                s[3][r] -= ap[r] * b3;
            }
        }
        for (std::int64_t jj = 0; jj < kTileCols; ++jj) {
            for (std::int64_t r = 0; r < kTileRows; ++r) {
                c[jj * ldc + r] = s[jj][r];
            }
        }
        return;
    }
    for (std::int64_t jj = 0; jj < nr; ++jj) {
        for (std::int64_t r = 0; r < mr; ++r) {
            T sum = c[jj * ldc + r];
            for (std::int64_t p = 0; p < np; ++p) {
                sum -= a[p * lda + r] * b[jj * ldb + p];
            }
            c[jj * ldc + r] = sum;
        }
    }
}

/** V of a panel of kb reflections stored below the diagonal of v (leading dimension ldv),
 * written out as rows x kb, column-major, with its unit diagonal and zeros above it (and zero
 * columns for reflections with tau = 0). */
template <class T>
void explicit_v(const T* v, std::int64_t ldv, const T* tau, std::int64_t rows, std::int64_t kb,
                T* vb) {
    for (std::int64_t j = 0; j < kb; ++j) {
        T* dst = vb + j * rows;
        bool zero = tau[j] == T{};
        for (std::int64_t i = 0; i < rows; ++i) {
            dst[i] = zero || i < j ? T{} : i == j ? T(1) : v[i + j * ldv];
        }
    }
}

/**
 * c (rows x n, leading dimension ldc) = H^H c for the block reflector H = H_0 ... H_(kb-1) =
 * I - V T V^H of kb <= kTileRows reflections stored below the diagonal of v (leading dimension
 * ldv) with their tau: Y = V T^H once, then for each tile of columns W = V^H c and c -= Y W,
 * by tile_product and tile_subtract. T comes from larft's recurrence T[:i, i] = -tau_i T[:i, :i]
 * (V^H V)[:i, i], T[i, i] = tau_i.
 */
template <class T>
void tile_update(const T* v, std::int64_t ldv, const T* tau, std::int64_t rows, std::int64_t kb,
                 T* c, std::int64_t n, std::int64_t ldc, std::vector<T>& work) {
    constexpr std::int64_t kr = kTileRows;
    work.resize(u(3 * rows * kr + 2 * kr * kr));
    T* vb = work.data();    // V, rows x kr (zero beyond kb)
    T* vh = vb + rows * kr; // V^H, kr x rows
    T* y = vh + rows * kr;  // V T^H, rows x kr
    T* sm = y + rows * kr;  // V^H V, kr x kr
    T* tm = sm + kr * kr;   // T, kr x kr
    explicit_v(v, ldv, tau, rows, kb, vb);
    std::fill(vb + rows * kb, vb + rows * kr, T{});
    for (std::int64_t i = 0; i < rows; ++i) {
        for (std::int64_t j = 0; j < kr; ++j) {
            vh[j + i * kr] = conj_of(vb[i + j * rows]);
        }
    }
    T out[kTileRows * kTileCols];
    for (std::int64_t j0 = 0; j0 < kr; j0 += kTileCols) {
        tile_product(vh, kr, vb + j0 * rows, rows, rows, kr, kTileCols, out);
        std::copy(out, out + kTileCols * kr, sm + j0 * kr);
    }
    std::fill(tm, tm + kr * kr, T{});
    for (std::int64_t i = 0; i < kb; ++i) {
        if (tau[i] == T{}) {
            continue;
        }
        T* ti = tm + i * kr;
        for (std::int64_t q = 0; q < i; ++q) {
            T x = sm[q + i * kr];
            const T* tq = tm + q * kr;
            for (std::int64_t l = 0; l <= q; ++l) {
                ti[l] += tq[l] * x;
            }
        }
        for (std::int64_t l = 0; l < i; ++l) {
            ti[l] *= -tau[i];
        }
        ti[i] = tau[i];
    }
    for (std::int64_t i = 0; i < kr; ++i) {
        T* yi = y + i * rows;
        std::fill(yi, yi + rows, T{});
        for (std::int64_t l = i; l < kb; ++l) {
            T x = conj_of(tm[i + l * kr]);
            const T* vl = vb + l * rows;
            for (std::int64_t t = 0; t < rows; ++t) {
                yi[t] += vl[t] * x;
            }
        }
    }
    for (std::int64_t j0 = 0; j0 < n; j0 += kTileCols) {
        std::int64_t nr = std::min(kTileCols, n - j0);
        tile_product(vh, kr, c + j0 * ldc, ldc, rows, kr, nr, out);
        for (std::int64_t t0 = 0; t0 < rows; t0 += kTileRows) {
            tile_subtract(y + t0, rows, out, kr, kb, std::min(kTileRows, rows - t0), nr,
                          c + t0 + j0 * ldc, ldc);
        }
    }
}

/**
 * c (rows x n, leading dimension ldc) = H^H c for the block reflector H of kb reflections stored
 * below the diagonal of v with their tau, by Accelerate, in the UT form H = I - V S^-1 V^H with
 * S = strictly upper(V^H V) + diag(1 / tau) (Joffrain, Low, Quintana-Orti and van de Geijn 2006).
 */
template <class T>
void accelerate_update(const T* v, std::int64_t ldv, const T* tau, std::int64_t rows,
                       std::int64_t kb, T* c, std::int64_t n, std::int64_t ldc,
                       std::vector<T>& work) {
    work.resize(u(rows * kb + kb * kb + kb * n));
    T* vb = work.data();
    T* sm = vb + rows * kb;
    T* w = sm + kb * kb;
    explicit_v(v, ldv, tau, rows, kb, vb);
    auto adj = blas::adjoint_if<T>(true);
    blas::gemm(CblasColMajor, adj, CblasNoTrans, kb, kb, rows, T(1), vb, rows, vb, rows, T(0), sm,
               kb);
    for (std::int64_t j = 0; j < kb; ++j) {
        sm[j + j * kb] = tau[j] == T{} ? T(1) : T(1) / tau[j];
    }
    blas::gemm(CblasColMajor, adj, CblasNoTrans, kb, n, rows, T(1), vb, rows, c, ldc, T(0), w, kb);
    blas::trsm(CblasColMajor, CblasLeft, CblasUpper, adj, CblasNonUnit, kb, n, T(1), sm, kb, w, kb);
    blas::gemm(CblasColMajor, CblasNoTrans, CblasNoTrans, rows, n, kb, T(-1), vb, rows, w, kb, T(1),
               c, ldc);
}

/** The rows a panel's reflections span, from p0 to the staircase of its last column p1 - 1. */
inline std::int64_t panel_rows(const std::int32_t* vlen, std::int64_t p0, std::int64_t p1) {
    return p1 - 1 + vlen[p1 - 1] - p0;
}

/**
 * Reflections j0 .. j1 - 1 of the front a (column-major, leading dimension m), each applied to
 * the columns up to jend, in panels of kTileRows: a panel's update of the columns after it is by
 * its reflections one at a time below kBlocked (rows x columns x reflections), by tile_update
 * from there on.
 */
template <class T>
void reduce_columns(T* a, std::int64_t m, std::int64_t j0, std::int64_t j1, std::int64_t jend,
                    const std::int32_t* vlen, T* tau, std::vector<T>& work) {
    for (std::int64_t p0 = j0; p0 < j1; p0 += kTileRows) {
        std::int64_t p1 = std::min(p0 + kTileRows, j1);
        std::int64_t rows = panel_rows(vlen, p0, p1);
        if (rows * (jend - p1) * (p1 - p0) < kBlocked) {
            reflect(a, m, p0, p1, jend, vlen, tau);
            continue;
        }
        reflect(a, m, p0, p1, p1, vlen, tau);
        tile_update(a + p0 + p0 * m, m, tau + p0, rows, p1 - p0, a + p0 + p1 * m, jend - p1, m,
                    work);
    }
}

/** Whether a front of m x n entries is reduced with Accelerate: in panels of kPanel columns,
 * each updating the rest of the front by Accelerate. Other fronts use pystat's own kernels
 * only, which may run inside parallel regions. */
inline bool accelerate_front(std::int64_t m, std::int64_t n) {
    return m * n >= kAccelerate;
}

/** Reduce the front a (m x n, column-major) to upper trapezoidal form by its k = min(m, n)
 * reflections, reflection j spanning vlen[j] rows from row j. */
template <class T>
void reduce(T* a, std::int64_t m, std::int64_t n, std::int64_t k, const std::int32_t* vlen, T* tau,
            std::vector<T>& work) {
    if (!accelerate_front(m, n)) {
        reduce_columns(a, m, 0, k, n, vlen, tau, work);
        return;
    }
    for (std::int64_t p0 = 0; p0 < k; p0 += kPanel) {
        std::int64_t p1 = std::min(p0 + kPanel, k);
        reduce_columns(a, m, p0, p1, p1, vlen, tau, work);
        if (p1 < n) {
            accelerate_update(a + p0 + p0 * m, m, tau + p0, panel_rows(vlen, p0, p1), p1 - p0,
                              a + p0 + p1 * m, n - p1, m, work);
        }
    }
}

/** The structure of every front, from the analysis alone. */
struct Plan {
    std::vector<std::int64_t> cols_ptr, rows_ptr, h_ptr, v_ptr, r_ptr;
    std::vector<std::int32_t> cols, rows, vlen;
    // The front's row of each of its sources (its rows of c, then its children's contribution
    // rows in child order), at rows_ptr; the front's column of each entry of c (by the entries
    // of Analysis::row_col); the parent's front column of each contribution column of a front's
    // children, in child order (at pmap_ptr).
    std::vector<std::int32_t> place, amap, pmap;
    std::vector<std::int64_t> pmap_ptr;
    std::vector<std::int64_t> child_ptr, child;
    // The parallel tasks, subtrees of fronts that reduce without Accelerate given by their first
    // front and their root, and the other fronts in order.
    std::vector<std::int64_t> task_first, task_root, serial;
};

Plan plan_fronts(const Analysis& an, std::int64_t n) {
    Plan pl;
    auto nf = static_cast<std::int64_t>(an.front.size()) - 1;
    pl.child_ptr.assign(u(nf + 1), 0);
    for (std::int64_t f = 0; f < nf; ++f) {
        if (an.front_parent[u(f)] != -1) {
            ++pl.child_ptr[u(an.front_parent[u(f)]) + 1];
        }
    }
    std::partial_sum(pl.child_ptr.begin(), pl.child_ptr.end(), pl.child_ptr.begin());
    pl.child.resize(u(pl.child_ptr[u(nf)]));
    {
        std::vector<std::int64_t> next(pl.child_ptr.begin(), pl.child_ptr.end() - 1);
        for (std::int64_t f = 0; f < nf; ++f) {
            if (an.front_parent[u(f)] != -1) {
                pl.child[u(next[u(an.front_parent[u(f)])]++)] = f;
            }
        }
    }
    pl.cols_ptr = {0};
    pl.rows_ptr = {0};
    pl.h_ptr = {0};
    pl.v_ptr = {0};
    pl.r_ptr = {0};
    pl.pmap_ptr.assign(u(nf + 1), 0);
    pl.amap.resize(an.row_col.size());
    std::vector<char> small(u(nf));
    std::vector<std::int64_t> mark(u(n), -1), colmap(u(n), 0), work(u(nf), 0);
    std::vector<std::int64_t> extra, left, stair, next;
    for (std::int64_t f = 0; f < nf; ++f) {
        std::int64_t first = an.front[u(f)], last = an.front[u(f + 1)];
        std::int64_t npiv = last - first;
        // Columns: the pivots, then the others the rows reach, in increasing order.
        extra.clear();
        for (std::int64_t k = first; k < last; ++k) {
            mark[u(k)] = f;
        }
        for (std::int64_t s = an.left_ptr[u(first)]; s < an.left_ptr[u(last)]; ++s) {
            std::int64_t row = an.left_rows[u(s)];
            for (std::int64_t t = an.row_ptr[u(row)]; t < an.row_ptr[u(row + 1)]; ++t) {
                std::int64_t k = an.row_col[u(t)];
                if (mark[u(k)] != f) {
                    mark[u(k)] = f;
                    extra.push_back(k);
                }
            }
        }
        for (std::int64_t ci = pl.child_ptr[u(f)]; ci < pl.child_ptr[u(f + 1)]; ++ci) {
            std::int64_t ch = pl.child[u(ci)];
            std::int64_t cpiv = an.front[u(ch + 1)] - an.front[u(ch)];
            for (std::int64_t t = pl.cols_ptr[u(ch)] + cpiv; t < pl.cols_ptr[u(ch + 1)]; ++t) {
                std::int64_t k = pl.cols[u(t)];
                if (mark[u(k)] != f) {
                    mark[u(k)] = f;
                    extra.push_back(k);
                }
            }
        }
        std::sort(extra.begin(), extra.end());
        std::int64_t nc = npiv + static_cast<std::int64_t>(extra.size());
        for (std::int64_t k = first; k < last; ++k) {
            pl.cols.push_back(static_cast<std::int32_t>(k));
            colmap[u(k)] = k - first;
        }
        for (std::size_t t = 0; t < extra.size(); ++t) {
            pl.cols.push_back(static_cast<std::int32_t>(extra[t]));
            colmap[u(extra[t])] = npiv + static_cast<std::int64_t>(t);
        }
        pl.cols_ptr.push_back(static_cast<std::int64_t>(pl.cols.size()));
        // Rows: those of c belonging to the pivots, then the children's contribution rows, each
        // with its leftmost column in the front; sorted by that column (stable).
        left.clear();
        for (std::int64_t s = an.left_ptr[u(first)]; s < an.left_ptr[u(last)]; ++s) {
            std::int64_t row = an.left_rows[u(s)];
            left.push_back(an.row_col[u(an.row_ptr[u(row)])] - first);
            for (std::int64_t t = an.row_ptr[u(row)]; t < an.row_ptr[u(row + 1)]; ++t) {
                pl.amap[u(t)] = static_cast<std::int32_t>(colmap[u(an.row_col[u(t)])]);
            }
        }
        for (std::int64_t ci = pl.child_ptr[u(f)]; ci < pl.child_ptr[u(f + 1)]; ++ci) {
            std::int64_t ch = pl.child[u(ci)];
            std::int64_t cpiv = an.front[u(ch + 1)] - an.front[u(ch)];
            std::int64_t cr = pl.h_ptr[u(ch + 1)] - pl.h_ptr[u(ch)] - cpiv;
            for (std::int64_t t = pl.cols_ptr[u(ch)] + cpiv; t < pl.cols_ptr[u(ch + 1)]; ++t) {
                pl.pmap.push_back(static_cast<std::int32_t>(colmap[u(pl.cols[u(t)])]));
            }
            for (std::int64_t t = 0; t < cr; ++t) {
                left.push_back(colmap[u(pl.cols[u(pl.cols_ptr[u(ch)] + cpiv + t)])]);
            }
        }
        pl.pmap_ptr[u(f + 1)] = static_cast<std::int64_t>(pl.pmap.size());
        auto mf = static_cast<std::int64_t>(left.size());
        stair.assign(u(nc + 1), 0);
        for (std::int64_t i = 0; i < mf; ++i) {
            ++stair[u(left[u(i)]) + 1];
        }
        std::partial_sum(stair.begin(), stair.end(), stair.begin());
        std::size_t row_base = pl.rows.size();
        pl.place.resize(row_base + u(mf));
        pl.rows.resize(row_base + u(mf));
        next.assign(stair.begin(), stair.end() - 1);
        std::int64_t i = 0;
        auto put = [&](std::int32_t slot) {
            std::int64_t at = next[u(left[u(i)])]++;
            pl.place[row_base + u(i)] = static_cast<std::int32_t>(at);
            pl.rows[row_base + u(at)] = slot;
            ++i;
        };
        for (std::int64_t s = an.left_ptr[u(first)]; s < an.left_ptr[u(last)]; ++s) {
            put(an.left_rows[u(s)]);
        }
        for (std::int64_t ci = pl.child_ptr[u(f)]; ci < pl.child_ptr[u(f + 1)]; ++ci) {
            std::int64_t ch = pl.child[u(ci)];
            std::int64_t cpiv = an.front[u(ch + 1)] - an.front[u(ch)];
            std::int64_t cr = pl.h_ptr[u(ch + 1)] - pl.h_ptr[u(ch)] - cpiv;
            for (std::int64_t t = 0; t < cr; ++t) {
                put(pl.rows[u(pl.rows_ptr[u(ch)] + cpiv + t)]);
            }
        }
        pl.rows_ptr.push_back(static_cast<std::int64_t>(pl.rows.size()));
        // Reflection j spans the rows from j to its staircase stair[j + 1] (the rows whose
        // leftmost column is at most j).
        std::int64_t k = std::min(mf, nc);
        std::int64_t vsize = 0, flops = 0;
        for (std::int64_t j = 0; j < k; ++j) {
            std::int64_t len = std::max(stair[u(j + 1)], j + 1) - j;
            pl.vlen.push_back(static_cast<std::int32_t>(len));
            vsize += len - 1;
            flops += len * (nc - j);
        }
        pl.h_ptr.push_back(static_cast<std::int64_t>(pl.vlen.size()));
        pl.v_ptr.push_back(pl.v_ptr.back() + vsize);
        pl.r_ptr.push_back(pl.r_ptr.back() + npiv * nc);
        small[u(f)] = static_cast<char>(!accelerate_front(mf, nc));
        work[u(f)] = flops + mf * nc;
    }
    // Tasks: the largest subtrees of fronts that reduce without Accelerate and whose work stays
    // within kTaskWork. Fronts are in postorder, so a subtree is a range ending at its root.
    std::vector<std::int64_t> sub_first(u(nf));
    std::vector<char> ok(small);
    for (std::int64_t f = 0; f < nf; ++f) {
        sub_first[u(f)] = f;
        for (std::int64_t ci = pl.child_ptr[u(f)]; ci < pl.child_ptr[u(f + 1)]; ++ci) {
            std::int64_t ch = pl.child[u(ci)];
            sub_first[u(f)] = std::min(sub_first[u(f)], sub_first[u(ch)]);
            work[u(f)] += work[u(ch)];
            ok[u(f)] = static_cast<char>(ok[u(f)] && ok[u(ch)]);
        }
        ok[u(f)] = static_cast<char>(ok[u(f)] && work[u(f)] <= kTaskWork);
    }
    std::vector<char> in_task(u(nf), 0);
    for (std::int64_t f = 0; f < nf; ++f) {
        std::int64_t p = an.front_parent[u(f)];
        if (ok[u(f)] && (p == -1 || !ok[u(p)])) {
            pl.task_first.push_back(sub_first[u(f)]);
            pl.task_root.push_back(f);
            std::fill(in_task.begin() + sub_first[u(f)], in_task.begin() + f + 1, 1);
        }
    }
    for (std::int64_t f = 0; f < nf; ++f) {
        if (!in_task[u(f)]) {
            pl.serial.push_back(f);
        }
    }
    return pl;
}

/** The numeric work of one front, into the factor's arrays. */
template <class T>
struct FrontNumeric {
    const Analysis& an;
    const Plan& pl;
    const T* cv;
    T* tau;
    T* v;
    T* r;
    // The contribution block of each front until its parent assembles it.
    std::vector<std::vector<T>>& cb;

    /** Factor front f in the workspace a and work; the first column (new numbering) whose
     * diagonal entry of R is zero, or -1. */
    std::int64_t operator()(std::int64_t f, std::vector<T>& a, std::vector<T>& work) const {
        std::int64_t first = an.front[u(f)], npiv = an.front[u(f + 1)] - first;
        std::int64_t nc = pl.cols_ptr[u(f + 1)] - pl.cols_ptr[u(f)];
        std::int64_t mf = pl.rows_ptr[u(f + 1)] - pl.rows_ptr[u(f)];
        std::int64_t h0 = pl.h_ptr[u(f)], k = pl.h_ptr[u(f + 1)] - h0;
        const std::int32_t* place = pl.place.data() + pl.rows_ptr[u(f)];
        a.assign(u(mf * nc), T{});
        std::int64_t i = 0;
        for (std::int64_t s = an.left_ptr[u(first)]; s < an.left_ptr[u(first + npiv)]; ++s, ++i) {
            std::int64_t row = an.left_rows[u(s)];
            T* dst = a.data() + place[i];
            for (std::int64_t t = an.row_ptr[u(row)]; t < an.row_ptr[u(row + 1)]; ++t) {
                dst[pl.amap[u(t)] * mf] += cv[an.row_src[u(t)]];
            }
        }
        const std::int32_t* pmap = pl.pmap.data() + pl.pmap_ptr[u(f)];
        for (std::int64_t ci = pl.child_ptr[u(f)]; ci < pl.child_ptr[u(f + 1)]; ++ci) {
            std::int64_t ch = pl.child[u(ci)];
            std::int64_t cpiv = an.front[u(ch + 1)] - an.front[u(ch)];
            std::int64_t cr = pl.h_ptr[u(ch + 1)] - pl.h_ptr[u(ch)] - cpiv;
            std::int64_t cnc = pl.cols_ptr[u(ch + 1)] - pl.cols_ptr[u(ch)] - cpiv;
            const T* block = cb[u(ch)].data();
            for (std::int64_t jj = 0; jj < cnc; ++jj) {
                T* dst = a.data() + pmap[jj] * mf;
                for (std::int64_t t = 0; t < std::min(jj + 1, cr); ++t) {
                    dst[place[i + t]] += block[t + jj * cr];
                }
            }
            pmap += cnc;
            i += cr;
            std::vector<T>().swap(cb[u(ch)]);
        }
        const std::int32_t* vlen = pl.vlen.data() + h0;
        reduce(a.data(), mf, nc, k, vlen, tau + h0, work);
        for (std::int64_t j = 0; j <= std::min(npiv - 1, k); ++j) {
            if (j == k || a[u(j + j * mf)] == T{}) {
                return first + j;
            }
        }
        T* rf = r + pl.r_ptr[u(f)];
        for (std::int64_t jj = 0; jj < nc; ++jj) {
            const T* src = a.data() + jj * mf;
            std::int64_t top = std::min(jj + 1, npiv);
            std::copy(src, src + top, rf + jj * npiv);
            std::fill(rf + jj * npiv + top, rf + (jj + 1) * npiv, T{});
        }
        T* vf = v + pl.v_ptr[u(f)];
        for (std::int64_t j = 0; j < k; ++j) {
            const T* src = a.data() + j + j * mf;
            vf = std::copy(src + 1, src + vlen[j], vf);
        }
        std::int64_t cr = k - npiv, cnc = nc - npiv;
        cb[u(f)].assign(u(cr * cnc), T{});
        T* block = cb[u(f)].data();
        for (std::int64_t jj = 0; jj < cnc; ++jj) {
            const T* src = a.data() + npiv + (npiv + jj) * mf;
            std::copy(src, src + std::min(jj + 1, cr), block + jj * cr);
        }
        return -1;
    }
};

template <class T>
void factor_qr(const SparseMatrix& c, const T* cv, const std::vector<std::int32_t>& q,
               bool transposed, Factor& out, const char* function) {
    std::int64_t m = c.rows, n = c.cols;
    Analysis an = analyse(c, q);
    Plan pl = plan_fronts(an, n);
    auto nf = static_cast<std::int64_t>(an.front.size()) - 1;
    NDArray tau = NDArray::allocate(out.dtype, {pl.h_ptr.back()});
    NDArray v = NDArray::allocate(out.dtype, {pl.v_ptr.back()});
    NDArray r = NDArray::allocate(out.dtype, {pl.r_ptr.back()});
    std::vector<std::vector<T>> cb(u(nf));
    FrontNumeric<T> numeric{an,
                            pl,
                            cv,
                            reinterpret_cast<T*>(tau.data()),
                            reinterpret_cast<T*>(v.data()),
                            reinterpret_cast<T*>(r.data()),
                            cb};
    // Independent subtrees in parallel, each front computed by the same code on any thread;
    // then the fronts above them in order. The zero pivot reported is the first in column order
    // among the subtrees, else the first of the fronts above.
    auto ntask = static_cast<std::int64_t>(pl.task_root.size());
    std::vector<std::int64_t> failed(u(ntask), -1);
    parallel_for(ntask, [&](std::int64_t t) {
        std::vector<T> a, work;
        for (std::int64_t f = pl.task_first[u(t)]; f <= pl.task_root[u(t)]; ++f) {
            failed[u(t)] = numeric(f, a, work);
            if (failed[u(t)] != -1) {
                return;
            }
        }
    });
    std::int64_t zero = -1;
    for (std::int64_t col : failed) {
        if (col != -1 && (zero == -1 || col < zero)) {
            zero = col;
        }
    }
    if (zero == -1) {
        std::vector<T> a, work;
        for (std::int64_t f : pl.serial) {
            zero = numeric(f, a, work);
            if (zero != -1) {
                break;
            }
        }
    }
    if (zero != -1) {
        throw LinAlgError(std::string(function) + ": the matrix is rank deficient (" +
                          (transposed ? "row " : "column ") + std::to_string(q[u(zero)]) +
                          " depends on the ones before it in the column ordering); use "
                          "iterative_least_squares with damp > 0");
    }
    out.values = NDArray::allocate(out.dtype, {0});
    out.parts = QrParts{.front = to_array(an.front, DType::Int64),
                        .cols_ptr = to_array(pl.cols_ptr, DType::Int64),
                        .cols = to_array(pl.cols, DType::Int32),
                        .rows_ptr = to_array(pl.rows_ptr, DType::Int64),
                        .rows = to_array(pl.rows, DType::Int32),
                        .h_ptr = to_array(pl.h_ptr, DType::Int64),
                        .vlen = to_array(pl.vlen, DType::Int32),
                        .tau = tau,
                        .v_ptr = to_array(pl.v_ptr, DType::Int64),
                        .v = v,
                        .r_ptr = to_array(pl.r_ptr, DType::Int64),
                        .r = r,
                        .m = m,
                        .transposed = transposed};
}

/** The arrays of a QR factor. */
template <class T>
struct Fronts {
    std::int64_t count;
    const std::int64_t* front;
    const std::int64_t* cols_ptr;
    const std::int32_t* cols;
    const std::int64_t* rows_ptr;
    const std::int32_t* rows;
    const std::int64_t* h_ptr;
    const std::int32_t* vlen;
    const T* tau;
    const std::int64_t* v_ptr;
    const T* v;
    const std::int64_t* r_ptr;
    const T* r;

    explicit Fronts(const QrParts& p)
        : count(p.front.size() - 1), front(data_of<std::int64_t>(p.front)),
          cols_ptr(data_of<std::int64_t>(p.cols_ptr)), cols(data_of<std::int32_t>(p.cols)),
          rows_ptr(data_of<std::int64_t>(p.rows_ptr)), rows(data_of<std::int32_t>(p.rows)),
          h_ptr(data_of<std::int64_t>(p.h_ptr)), vlen(data_of<std::int32_t>(p.vlen)),
          tau(data_of<T>(p.tau)), v_ptr(data_of<std::int64_t>(p.v_ptr)), v(data_of<T>(p.v)),
          r_ptr(data_of<std::int64_t>(p.r_ptr)), r(data_of<T>(p.r)) {}
};

/** Apply reflection h of front f, with its vector at v, to w (rows x k, row-major) from its row
 * j. */
template <class T, class B>
void apply_one(const Fronts<T>& fr, std::int64_t h, const T* v, std::int64_t j, B* w,
               std::int64_t k) {
    B tau = widen<B>(fr.tau[h]);
    if (tau == B{}) {
        return;
    }
    std::int64_t len = fr.vlen[h];
    B* x = w + j * k;
    for (std::int64_t c = 0; c < k; ++c) {
        B s = x[c];
        for (std::int64_t t = 1; t < len; ++t) {
            s += widen<B>(conj_of(v[t - 1])) * x[t * k + c];
        }
        s *= tau;
        x[c] -= s;
        for (std::int64_t t = 1; t < len; ++t) {
            x[t * k + c] -= widen<B>(v[t - 1]) * s;
        }
    }
}

/** y (m x k, row-major, by slot) = Q_f^H y (`adjoint`) or Q_f y for the reflections of front f.
 */
template <class T, class B>
void apply_front(const Fronts<T>& fr, std::int64_t f, B* y, std::int64_t k, bool adjoint,
                 std::vector<B>& w) {
    std::int64_t mf = fr.rows_ptr[f + 1] - fr.rows_ptr[f];
    const std::int32_t* rows = fr.rows + fr.rows_ptr[f];
    w.resize(u(mf * k));
    for (std::int64_t i = 0; i < mf; ++i) {
        std::copy(y + rows[i] * k, y + rows[i] * k + k, w.data() + i * k);
    }
    std::int64_t h0 = fr.h_ptr[f], h1 = fr.h_ptr[f + 1];
    if (adjoint) {
        const T* v = fr.v + fr.v_ptr[f];
        for (std::int64_t h = h0; h < h1; ++h) {
            apply_one(fr, h, v, h - h0, w.data(), k);
            v += fr.vlen[h] - 1;
        }
    } else {
        const T* v = fr.v + fr.v_ptr[f + 1];
        for (std::int64_t h = h1 - 1; h >= h0; --h) {
            v -= fr.vlen[h] - 1;
            apply_one(fr, h, v, h - h0, w.data(), k);
        }
    }
    for (std::int64_t i = 0; i < mf; ++i) {
        std::copy(w.data() + i * k, w.data() + i * k + k, y + rows[i] * k);
    }
}

/** The least-squares solution of the factored c (tall): x = R^{-1} (Q^H b), b of c.rows rows,
 * x of c.cols rows (the factor's column order undone). */
template <class T, class B>
void ls_typed(const Factor& f, const B* b, B* x, std::int64_t k) {
    const QrParts& parts = std::get<QrParts>(f.parts);
    Fronts<T> fr(parts);
    std::int64_t n = f.symbolic->n;
    const std::int32_t* q = f.symbolic->perm.data();
    std::vector<B> y(b, b + parts.m * k), w, rhs;
    for (std::int64_t g = 0; g < fr.count; ++g) {
        apply_front(fr, g, y.data(), k, true, w);
    }
    std::vector<B> z(u(n * k));
    for (std::int64_t g = fr.count - 1; g >= 0; --g) {
        std::int64_t first = fr.front[g], npiv = fr.front[g + 1] - first;
        std::int64_t nc = fr.cols_ptr[g + 1] - fr.cols_ptr[g];
        const std::int32_t* cols = fr.cols + fr.cols_ptr[g];
        const std::int32_t* rows = fr.rows + fr.rows_ptr[g];
        const T* rg = fr.r + fr.r_ptr[g];
        rhs.resize(u(npiv));
        for (std::int64_t c = 0; c < k; ++c) {
            for (std::int64_t t = 0; t < npiv; ++t) {
                rhs[u(t)] = y[u(rows[t] * k + c)];
            }
            for (std::int64_t jj = npiv; jj < nc; ++jj) {
                B xv = z[u(cols[jj] * k + c)];
                const T* col = rg + jj * npiv;
                for (std::int64_t t = 0; t < npiv; ++t) {
                    rhs[u(t)] -= widen<B>(col[t]) * xv;
                }
            }
            for (std::int64_t jj = npiv - 1; jj >= 0; --jj) {
                const T* col = rg + jj * npiv;
                B xv = rhs[u(jj)] / widen<B>(col[jj]);
                rhs[u(jj)] = xv;
                for (std::int64_t t = 0; t < jj; ++t) {
                    rhs[u(t)] -= widen<B>(col[t]) * xv;
                }
            }
            for (std::int64_t t = 0; t < npiv; ++t) {
                z[u((first + t) * k + c)] = rhs[u(t)];
            }
        }
    }
    for (std::int64_t j = 0; j < n; ++j) {
        std::copy(z.data() + j * k, z.data() + j * k + k, x + q[j] * k);
    }
}

/** The minimum-norm solution of c^H x = b (c tall): x = Q [R^{-H} b_q; 0], b of c.cols rows, x
 * of c.rows rows. */
template <class T, class B>
void mn_typed(const Factor& f, const B* b, B* x, std::int64_t k) {
    const QrParts& parts = std::get<QrParts>(f.parts);
    Fronts<T> fr(parts);
    std::int64_t n = f.symbolic->n;
    const std::int32_t* q = f.symbolic->perm.data();
    std::vector<B> z(u(n * k)), w, sol;
    for (std::int64_t j = 0; j < n; ++j) {
        std::copy(b + q[j] * k, b + q[j] * k + k, z.data() + j * k);
    }
    std::fill(x, x + parts.m * k, B{});
    // R^H u = z, front by front: each front's pivots, then its other columns updated.
    for (std::int64_t g = 0; g < fr.count; ++g) {
        std::int64_t first = fr.front[g], npiv = fr.front[g + 1] - first;
        std::int64_t nc = fr.cols_ptr[g + 1] - fr.cols_ptr[g];
        const std::int32_t* cols = fr.cols + fr.cols_ptr[g];
        const std::int32_t* rows = fr.rows + fr.rows_ptr[g];
        const T* rg = fr.r + fr.r_ptr[g];
        sol.resize(u(npiv));
        for (std::int64_t c = 0; c < k; ++c) {
            for (std::int64_t jj = 0; jj < npiv; ++jj) {
                const T* col = rg + jj * npiv;
                B s = z[u((first + jj) * k + c)];
                for (std::int64_t t = 0; t < jj; ++t) {
                    s -= widen<B>(conj_of(col[t])) * sol[u(t)];
                }
                sol[u(jj)] = s / widen<B>(conj_of(col[jj]));
            }
            for (std::int64_t jj = npiv; jj < nc; ++jj) {
                const T* col = rg + jj * npiv;
                B s{};
                for (std::int64_t t = 0; t < npiv; ++t) {
                    s += widen<B>(conj_of(col[t])) * sol[u(t)];
                }
                z[u(cols[jj] * k + c)] -= s;
            }
            for (std::int64_t t = 0; t < npiv; ++t) {
                x[rows[t] * k + c] = sol[u(t)];
            }
        }
    }
    std::vector<B> w2;
    for (std::int64_t g = fr.count - 1; g >= 0; --g) {
        apply_front(fr, g, x, k, false, w2);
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
    std::vector<std::int32_t> q;
    if (ordering == "natural") {
        q.resize(u(n));
        std::iota(q.begin(), q.end(), 0);
    } else if (ordering == "amd") {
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
        q = amd(g);
    } else {
        std::vector<std::int64_t> colptr(c.ptr(), c.ptr() + n + 1);
        std::vector<std::int32_t> rowind(c.idx(), c.idx() + c.nnz());
        q = colamd(c.rows, n, colptr, rowind);
    }
    // Postorder the column elimination tree, so that fronts are ranges of columns.
    std::vector<std::int32_t> post = postorder(ata_etree(c, q));
    std::vector<std::int32_t> ordered(u(n));
    for (std::int64_t k = 0; k < n; ++k) {
        ordered[u(k)] = q[u(post[u(k)])];
    }
    return ordered;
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
    // The factored c is a (tall) or a^H (wide). Solving a x = b is least squares on c, or the
    // minimum-norm solution of c^H x = b; a^H x = b is the other one.
    bool least_squares = parts.transposed == transpose;
    std::int64_t k = b.ndim() == 2 ? b.shape()[1] : 1;
    std::int64_t out_rows = least_squares ? f.symbolic->n : parts.m;
    WarningFlags ignored;
    NDArray bc = cast(b.c_contiguous() ? b : b.copy(), d, ignored);
    NDArray x = NDArray::allocate(d, b.ndim() == 2 ? Shape{out_rows, k} : Shape{out_rows});
    visit_float(f.dtype, [&]<class T>() {
        visit_float(d, [&]<class B>() {
            if constexpr ((is_complex_v<B> || !is_complex_v<T>) &&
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
    return x;
}

void qr_logdet(const Factor& f, double& logabs, std::complex<double>& phase) {
    std::int64_t n = f.symbolic->n;
    logabs = 0;
    const QrParts& parts = std::get<QrParts>(f.parts);
    // c[:, q] = Q P R with P taking R's row k to the slot of its front's pivot row.
    std::vector<std::int32_t> pivot_slot(u(n));
    visit_float(f.dtype, [&]<class T>() {
        Fronts<T> fr(parts);
        for (std::int64_t g = 0; g < fr.count; ++g) {
            std::int64_t first = fr.front[g], npiv = fr.front[g + 1] - first;
            const T* rg = fr.r + fr.r_ptr[g];
            for (std::int64_t t = 0; t < npiv; ++t) {
                pivot_slot[u(first + t)] = fr.rows[fr.rows_ptr[g] + t];
                T dgl = rg[t + t * npiv];
                double mag = static_cast<double>(std::abs(dgl));
                logabs += std::log(mag);
                if constexpr (is_complex_v<T>) {
                    phase *= std::complex<double>(static_cast<double>(dgl.real()) / mag,
                                                  static_cast<double>(dgl.imag()) / mag);
                } else {
                    phase *= dgl < T(0) ? -1.0 : 1.0;
                }
            }
        }
        for (std::int64_t h = 0; h < parts.tau.size(); ++h) {
            if (fr.tau[h] != T{}) {
                phase = -phase; // each reflection has determinant -1
            }
        }
    });
    phase *= parity_of(pivot_slot.data(), n) * parity_of(f.symbolic->perm.data(), n);
}

std::int64_t qr_nnz(const Factor& f) {
    const QrParts& parts = std::get<QrParts>(f.parts);
    const std::int64_t* front = data_of<std::int64_t>(parts.front);
    const std::int64_t* cols_ptr = data_of<std::int64_t>(parts.cols_ptr);
    std::int64_t total = parts.v.size() + parts.tau.size();
    for (std::int64_t g = 0; g + 1 < parts.front.size(); ++g) {
        std::int64_t npiv = front[g + 1] - front[g];
        std::int64_t nc = cols_ptr[g + 1] - cols_ptr[g];
        total += npiv * nc - npiv * (npiv - 1) / 2;
    }
    return total;
}

} // namespace pyst::sparse::detail
