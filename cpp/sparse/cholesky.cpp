// SPDX-License-Identifier: MIT
/**
 * @file
 * Symbolic analysis and supernodal left-looking Cholesky factorization of sparse Hermitian
 * positive definite matrices (docs/design/sparse.md section 7).
 *
 * The parts of a Cholesky factor are empty (CholeskyParts): the dense block of each supernode
 * lies in Factor::values at Symbolic::value_ptr, nrow x ncol column-major.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <numeric>

#include <Accelerate/Accelerate.h>

#include "array/cast.hpp"
#include "array/elementwise.hpp"
#include "base/error.hpp"
#include "sparse/factor.hpp"
#include "sparse/factor_detail.hpp"
#include "sparse/matrix.hpp"
#include "sparse/ordering.hpp"

namespace pyst::sparse {

namespace detail {

std::vector<std::int32_t> postorder(const std::vector<std::int64_t>& parent) {
    auto n = static_cast<std::int64_t>(parent.size());
    std::vector<std::int64_t> head(u(n), -1), next(u(n), -1);
    for (std::int64_t j = n - 1; j >= 0; --j) {
        if (parent[u(j)] >= 0) {
            next[u(j)] = head[u(parent[u(j)])];
            head[u(parent[u(j)])] = j;
        }
    }
    std::vector<std::int32_t> post;
    post.reserve(u(n));
    std::vector<std::int64_t> stack;
    for (std::int64_t root = 0; root < n; ++root) {
        if (parent[u(root)] != -1) {
            continue;
        }
        stack.push_back(root);
        while (!stack.empty()) {
            std::int64_t x = stack.back();
            if (head[u(x)] >= 0) {
                std::int64_t c = head[u(x)];
                head[u(x)] = next[u(c)];
                stack.push_back(c);
            } else {
                stack.pop_back();
                post.push_back(static_cast<std::int32_t>(x));
            }
        }
    }
    return post;
}

std::vector<std::int64_t> relaxed_supernodes(const std::vector<std::int64_t>& super,
                                             const std::vector<std::int64_t>& parent,
                                             const std::vector<std::int64_t>& count) {
    auto n = static_cast<std::int64_t>(parent.size());
    auto ns = static_cast<std::int64_t>(super.size()) - 1;
    if (ns < 2) {
        return super;
    }
    std::vector<std::int64_t> of_col(u(n));
    for (std::int64_t s = 0; s < ns; ++s) {
        for (std::int64_t j = super[u(s)]; j < super[u(s + 1)]; ++j) {
            of_col[u(j)] = s;
        }
    }
    // Groups of merged supernodes are ranges that grow downwards from their top, which holds
    // their columns, the width of their first column and their explicit zeros.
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
    std::vector<std::int64_t> merged;
    for (std::int64_t s = 0; s < ns; ++s) {
        if (s == 0 || group[u(s)] != group[u(s - 1)]) {
            merged.push_back(super[u(s)]);
        }
    }
    merged.push_back(n);
    return merged;
}

} // namespace detail

namespace {

using namespace detail;

/** Visit every stored entry (r, c, t) of a. */
template <class F>
void each_entry(const SparseMatrix& a, F f) {
    const std::int64_t* p = a.ptr();
    const std::int32_t* ix = a.idx();
    for (std::int64_t line = 0; line < a.major(); ++line) {
        for (std::int64_t t = p[line]; t < p[line + 1]; ++t) {
            std::int64_t r = a.csr ? line : ix[t];
            std::int64_t c = a.csr ? ix[t] : line;
            f(r, c, t);
        }
    }
}

/** The pattern of a + a^T without the diagonal. */
Graph symmetric_graph(const SparseMatrix& a) {
    Graph g;
    g.n = a.rows;
    std::vector<std::int64_t> deg(u(g.n + 1), 0);
    each_entry(a, [&](std::int64_t r, std::int64_t c, std::int64_t) {
        if (r != c) {
            ++deg[u(r + 1)];
            ++deg[u(c + 1)];
        }
    });
    std::partial_sum(deg.begin(), deg.end(), deg.begin());
    g.ptr = deg;
    g.adj.resize(u(deg.back()));
    std::vector<std::int64_t> next(deg.begin(), deg.end() - 1);
    each_entry(a, [&](std::int64_t r, std::int64_t c, std::int64_t) {
        if (r != c) {
            g.adj[u(next[u(r)]++)] = static_cast<std::int32_t>(c);
            g.adj[u(next[u(c)]++)] = static_cast<std::int32_t>(r);
        }
    });
    return g;
}

/** The graph relabelled by inv (old -> new); neighbours keep their order (unsorted). */
Graph relabel(const Graph& g, const std::vector<std::int32_t>& perm,
              const std::vector<std::int32_t>& inv) {
    Graph h;
    h.n = g.n;
    h.ptr.assign(u(g.n + 1), 0);
    for (std::int64_t k = 0; k < g.n; ++k) {
        std::int32_t v = perm[u(k)];
        h.ptr[u(k + 1)] = h.ptr[u(k)] + (g.ptr[u(v + 1)] - g.ptr[u(v)]);
    }
    h.adj.resize(g.adj.size());
    for (std::int64_t k = 0; k < g.n; ++k) {
        std::int32_t v = perm[u(k)];
        std::int64_t q = h.ptr[u(k)];
        for (std::int64_t t = g.ptr[u(v)]; t < g.ptr[u(v + 1)]; ++t) {
            h.adj[u(q++)] = inv[u(g.adj[u(t)])];
        }
    }
    return h;
}

/** Elimination tree of the symmetric pattern (Liu's algorithm with path compression). */
std::vector<std::int64_t> etree(const Graph& g) {
    std::vector<std::int64_t> parent(u(g.n), -1), ancestor(u(g.n), -1);
    for (std::int64_t j = 0; j < g.n; ++j) {
        for (std::int64_t t = g.ptr[u(j)]; t < g.ptr[u(j + 1)]; ++t) {
            std::int64_t r = g.adj[u(t)];
            if (r >= j) {
                continue;
            }
            while (ancestor[u(r)] != -1 && ancestor[u(r)] != j) {
                std::int64_t next = ancestor[u(r)];
                ancestor[u(r)] = j;
                r = next;
            }
            if (ancestor[u(r)] == -1) {
                ancestor[u(r)] = j;
                parent[u(r)] = j;
            }
        }
    }
    return parent;
}

std::vector<std::int32_t> inverse(const std::vector<std::int32_t>& perm) {
    std::vector<std::int32_t> inv(perm.size());
    for (std::size_t k = 0; k < perm.size(); ++k) {
        inv[u(perm[k])] = static_cast<std::int32_t>(k);
    }
    return inv;
}

std::shared_ptr<Symbolic> analyse(const SparseMatrix& a, const std::string& ordering) {
    auto s = std::make_shared<Symbolic>();
    std::int64_t n = a.rows;
    s->n = n;
    Graph g = symmetric_graph(a);
    std::vector<std::int32_t> perm;
    if (ordering == "natural") {
        perm.resize(u(n));
        std::iota(perm.begin(), perm.end(), 0);
    } else {
        perm = amd(g);
    }
    // Postorder the elimination tree so that supernodes are contiguous.
    std::vector<std::int32_t> inv = inverse(perm);
    Graph h = relabel(g, perm, inv);
    std::vector<std::int64_t> parent = etree(h);
    std::vector<std::int32_t> post = postorder(parent);
    std::vector<std::int32_t> final_perm(u(n));
    for (std::int64_t k = 0; k < n; ++k) {
        final_perm[u(k)] = perm[u(post[u(k)])];
    }
    std::vector<std::int32_t> postpos = inverse(post);
    std::vector<std::int64_t> par(u(n), -1);
    for (std::int64_t x = 0; x < n; ++x) {
        if (parent[u(x)] >= 0) {
            par[u(postpos[u(x)])] = postpos[u(parent[u(x)])];
        }
    }
    perm = final_perm;
    inv = inverse(perm);
    h = relabel(g, perm, inv);
    // Column counts of L in O(nnz(a)) (Gilbert, Ng and Peyton 1994): the columns are in
    // postorder; each leaf of a row subtree adds one, the least common ancestor of consecutive
    // leaves subtracts one, and the counts accumulate up the tree.
    std::vector<std::int64_t> count(u(n), 0), children(u(n), 0);
    {
        std::vector<std::int64_t> first(u(n), -1), maxfirst(u(n), -1), prevleaf(u(n), -1),
            anc(u(n));
        for (std::int64_t k = 0; k < n; ++k) {
            count[u(k)] = first[u(k)] == -1 ? 1 : 0;
            for (std::int64_t j = k; j != -1 && first[u(j)] == -1; j = par[u(j)]) {
                first[u(j)] = k;
            }
            anc[u(k)] = k;
        }
        for (std::int64_t j = 0; j < n; ++j) {
            if (par[u(j)] != -1) {
                --count[u(par[u(j)])];
                ++children[u(par[u(j)])];
            }
            for (std::int64_t t = h.ptr[u(j)]; t < h.ptr[u(j + 1)]; ++t) {
                std::int64_t i = h.adj[u(t)];
                if (i <= j || first[u(j)] <= maxfirst[u(i)]) {
                    continue; // j is not a leaf of row i's subtree
                }
                maxfirst[u(i)] = first[u(j)];
                std::int64_t jprev = prevleaf[u(i)];
                prevleaf[u(i)] = j;
                ++count[u(j)];
                if (jprev != -1) {
                    std::int64_t q = jprev;
                    while (q != anc[u(q)]) {
                        q = anc[u(q)];
                    }
                    for (std::int64_t x = jprev; x != q;) {
                        std::int64_t next = anc[u(x)];
                        anc[u(x)] = q;
                        x = next;
                    }
                    --count[u(q)];
                }
            }
            if (par[u(j)] != -1) {
                anc[u(j)] = par[u(j)];
            }
        }
        for (std::int64_t j = 0; j < n; ++j) {
            if (par[u(j)] != -1) {
                count[u(par[u(j)])] += count[u(j)];
            }
        }
    }
    // Fundamental supernodes.
    s->super.push_back(0);
    for (std::int64_t j = 1; j < n; ++j) {
        bool same = par[u(j - 1)] == j && count[u(j)] == count[u(j - 1)] - 1 && children[u(j)] == 1;
        if (!same) {
            s->super.push_back(j);
        }
    }
    if (n > 0) {
        s->super.push_back(n); // a 0 x 0 matrix has no supernode
    }
    s->super = relaxed_supernodes(s->super, par, count);
    std::int64_t ns = s->supernodes();
    s->col_super.resize(u(n));
    for (std::int64_t k = 0; k < ns; ++k) {
        for (std::int64_t j = s->super[u(k)]; j < s->super[u(k + 1)]; ++j) {
            s->col_super[u(j)] = static_cast<std::int32_t>(k);
        }
    }
    // Rows of each supernode: its columns, the lower pattern of its columns, and the rows of its
    // children below it.
    std::vector<std::vector<std::int64_t>> kids(u(ns));
    for (std::int64_t k = 0; k < ns; ++k) {
        std::int64_t last = s->super[u(k + 1)] - 1;
        if (par[u(last)] >= 0) {
            kids[u(s->col_super[u(par[u(last)])])].push_back(k);
        }
    }
    s->rows_ptr.assign(u(ns + 1), 0);
    s->value_ptr.assign(u(ns + 1), 0);
    std::vector<std::int64_t> seen(u(n), -1);
    std::vector<std::int32_t> extra;
    for (std::int64_t k = 0; k < ns; ++k) {
        std::int64_t f = s->super[u(k)], l = s->super[u(k + 1)];
        extra.clear();
        for (std::int64_t j = f; j < l; ++j) {
            for (std::int64_t t = h.ptr[u(j)]; t < h.ptr[u(j + 1)]; ++t) {
                std::int64_t i = h.adj[u(t)];
                if (i >= l && seen[u(i)] != k) {
                    seen[u(i)] = k;
                    extra.push_back(static_cast<std::int32_t>(i));
                }
            }
        }
        for (std::int64_t c : kids[u(k)]) {
            for (std::int64_t t = s->rows_ptr[u(c)]; t < s->rows_ptr[u(c + 1)]; ++t) {
                std::int64_t i = s->rows[u(t)];
                if (i >= l && seen[u(i)] != k) {
                    seen[u(i)] = k;
                    extra.push_back(static_cast<std::int32_t>(i));
                }
            }
        }
        std::sort(extra.begin(), extra.end());
        for (std::int64_t j = f; j < l; ++j) {
            s->rows.push_back(static_cast<std::int32_t>(j));
        }
        s->rows.insert(s->rows.end(), extra.begin(), extra.end());
        s->rows_ptr[u(k + 1)] = static_cast<std::int64_t>(s->rows.size());
        std::int64_t nrow = s->rows_ptr[u(k + 1)] - s->rows_ptr[u(k)];
        s->value_ptr[u(k + 1)] = s->value_ptr[u(k)] + nrow * (l - f);
    }
    s->sparent.assign(u(ns), -1);
    for (std::int64_t k = 0; k < ns; ++k) {
        for (std::int64_t c : kids[u(k)]) {
            s->sparent[u(c)] = k;
        }
    }
    // Where each stored entry of the lower triangle of a goes in the factor's blocks.
    s->perm = perm;
    s->amap.assign(u(a.nnz()), -1);
    s->aconj.assign(u(a.nnz()), 0);
    each_entry(a, [&](std::int64_t r, std::int64_t c, std::int64_t t) {
        if (r < c) {
            return;
        }
        std::int64_t i = inv[u(r)], j = inv[u(c)];
        bool flip = i < j;
        if (flip) {
            std::swap(i, j);
        }
        std::int64_t k = s->col_super[u(j)];
        const std::int32_t* first = s->rows.data() + s->rows_ptr[u(k)];
        const std::int32_t* last = s->rows.data() + s->rows_ptr[u(k + 1)];
        std::int64_t pos = std::lower_bound(first, last, static_cast<std::int32_t>(i)) - first;
        std::int64_t nrow = last - first;
        s->amap[u(t)] = s->value_ptr[u(k)] + (j - s->super[u(k)]) * nrow + pos;
        s->aconj[u(t)] = flip ? 1 : 0;
    });
    // The lower triangle of the permuted matrix by columns.
    s->lptr.assign(u(n + 1), 0);
    each_entry(a, [&](std::int64_t r, std::int64_t c, std::int64_t) {
        if (r >= c) {
            ++s->lptr[u(std::min(inv[u(r)], inv[u(c)]) + 1)];
        }
    });
    std::partial_sum(s->lptr.begin(), s->lptr.end(), s->lptr.begin());
    s->lrow.resize(u(s->lptr.back()));
    s->lsrc.resize(u(s->lptr.back()));
    s->lconj.resize(u(s->lptr.back()));
    {
        std::vector<std::int64_t> next(s->lptr.begin(), s->lptr.end() - 1);
        each_entry(a, [&](std::int64_t r, std::int64_t c, std::int64_t t) {
            if (r < c) {
                return;
            }
            std::int64_t i = inv[u(r)], j = inv[u(c)];
            bool flip = i < j;
            std::int64_t q = next[u(flip ? i : j)]++;
            s->lrow[u(q)] = static_cast<std::int32_t>(flip ? j : i);
            s->lsrc[u(q)] = t;
            s->lconj[u(q)] = flip ? 1 : 0;
        });
    }
    s->a_csr = a.csr;
    s->a_indptr = a.indptr.copy();
    s->a_indices = a.indices.copy();
    return s;
}

/** The analysis of an LU factorization: the column ordering and the input pattern. */
std::shared_ptr<Symbolic> analyse_lu(const SparseMatrix& a, const std::string& ordering) {
    auto s = std::make_shared<Symbolic>();
    std::int64_t n = a.rows;
    s->n = n;
    if (ordering == "natural") {
        s->perm.resize(u(n));
        std::iota(s->perm.begin(), s->perm.end(), 0);
    } else if (ordering == "amd") {
        s->perm = amd(symmetric_graph(a));
    } else {
        SparseMatrix c = a.csr ? asformat(a, false) : a;
        std::vector<std::int64_t> colptr(c.ptr(), c.ptr() + n + 1);
        std::vector<std::int32_t> rowind(c.idx(), c.idx() + c.nnz());
        s->perm = colamd(a.rows, a.cols, colptr, rowind);
    }
    s->a_csr = a.csr;
    s->a_indptr = a.indptr.copy();
    s->a_indices = a.indices.copy();
    return s;
}

// Dense kernels on column-major blocks.

template <class T>
void gemm_nc(std::int64_t m, std::int64_t n, std::int64_t k, const T* a, std::int64_t lda,
             const T* b, std::int64_t ldb, T* c, std::int64_t ldc) {
    // c = a * b^H, a: m x k, b: n x k.
    if (m * n * k < 4096) {
        for (std::int64_t j = 0; j < n; ++j) {
            for (std::int64_t i = 0; i < m; ++i) {
                T s{};
                for (std::int64_t p = 0; p < k; ++p) {
                    s += a[i + p * lda] * conj_of(b[j + p * ldb]);
                }
                c[i + j * ldc] = s;
            }
        }
        return;
    }
    blas::gemm(CblasColMajor, CblasNoTrans, blas::adjoint_if<T>(true), m, n, k, T(1), a, lda, b,
               ldb, T(0), c, ldc);
}

/** b (m x n) = b * l^{-H} for lower triangular l (n x n). */
template <class T>
void trsm_rlc(std::int64_t m, std::int64_t n, const T* l, std::int64_t ldl, T* b,
              std::int64_t ldb) {
    if (m * n * n < 4096) {
        for (std::int64_t j = 0; j < n; ++j) {
            for (std::int64_t p = 0; p < j; ++p) {
                T c = conj_of(l[j + p * ldl]);
                for (std::int64_t i = 0; i < m; ++i) {
                    b[i + j * ldb] -= b[i + p * ldb] * c;
                }
            }
            T d = conj_of(l[j + j * ldl]);
            for (std::int64_t i = 0; i < m; ++i) {
                b[i + j * ldb] /= d;
            }
        }
        return;
    }
    blas::trsm(CblasColMajor, CblasRight, CblasLower, blas::adjoint_if<T>(true), CblasNonUnit, m, n,
               T(1), l, ldl, b, ldb);
}

/** Lower Cholesky of the n x n block; returns 0 or the 1-based failing column. */
template <class T>
std::int64_t potrf_lower(std::int64_t n, T* a, std::int64_t lda) {
    if (n <= 16) {
        for (std::int64_t j = 0; j < n; ++j) {
            lp::Real<T> d = std::real(a[j + j * lda]);
            for (std::int64_t p = 0; p < j; ++p) {
                d -= std::norm(a[j + p * lda]);
            }
            if (!(d > 0)) {
                return j + 1;
            }
            lp::Real<T> r = std::sqrt(d);
            a[j + j * lda] = T(r);
            for (std::int64_t i = j + 1; i < n; ++i) {
                T s = a[i + j * lda];
                for (std::int64_t p = 0; p < j; ++p) {
                    s -= a[i + p * lda] * conj_of(a[j + p * lda]);
                }
                a[i + j * lda] = s / r;
            }
        }
        return 0;
    }
    return static_cast<std::int64_t>(
        lp::potrf('L', static_cast<lp::Int>(n), a, static_cast<lp::Int>(lda)));
}

/** The numeric factorization into values; returns -1 or the failing column (new numbering). */
template <class T>
std::int64_t numeric(const Symbolic& s, const T* avals, T* L) {
    std::int64_t ns = s.supernodes();
    std::fill(L, L + s.value_ptr.back(), T{});
    for (std::size_t t = 0; t < s.amap.size(); ++t) {
        if (s.amap[t] >= 0) {
            L[s.amap[t]] = s.aconj[t] ? conj_of(avals[t]) : avals[t];
        }
    }
    std::vector<std::int64_t> map(u(s.n), 0);
    std::vector<std::int64_t> head(u(ns), -1), link(u(ns), -1), pos(u(ns), 0);
    std::vector<std::int64_t> pending;
    std::vector<T> work;
    for (std::int64_t k = 0; k < ns; ++k) {
        std::int64_t f = s.super[u(k)], l = s.super[u(k + 1)], ncol = l - f;
        const std::int32_t* rk = s.rows.data() + s.rows_ptr[u(k)];
        std::int64_t nrow = s.rows_ptr[u(k + 1)] - s.rows_ptr[u(k)];
        T* Lk = L + s.value_ptr[u(k)];
        for (std::int64_t r = 0; r < nrow; ++r) {
            map[u(rk[r])] = r;
        }
        pending.clear();
        for (std::int64_t d = head[u(k)]; d >= 0; d = link[u(d)]) {
            pending.push_back(d);
        }
        head[u(k)] = -1;
        // Updates in increasing order of the descendant, not in the order the sweep linked
        // them: the order then depends only on the tree, so independent subtrees can later be
        // factored in parallel with the same bits.
        std::sort(pending.begin(), pending.end());
        for (std::int64_t d : pending) {
            const std::int32_t* rd = s.rows.data() + s.rows_ptr[u(d)];
            std::int64_t nrow_d = s.rows_ptr[u(d + 1)] - s.rows_ptr[u(d)];
            std::int64_t ncol_d = s.super[u(d + 1)] - s.super[u(d)];
            const T* Ld = L + s.value_ptr[u(d)];
            std::int64_t q1 = pos[u(d)], q2 = q1;
            while (q2 < nrow_d && rd[q2] < l) {
                ++q2;
            }
            std::int64_t m1 = q2 - q1, m2 = nrow_d - q1;
            work.resize(u(m1 * m2));
            gemm_nc(m2, m1, ncol_d, Ld + q1, nrow_d, Ld + q1, nrow_d, work.data(), m2);
            for (std::int64_t c = 0; c < m1; ++c) {
                T* col = Lk + (rd[q1 + c] - f) * nrow;
                for (std::int64_t r = c; r < m2; ++r) {
                    col[map[u(rd[q1 + r])]] -= work[u(c * m2 + r)];
                }
            }
            pos[u(d)] = q2;
            if (q2 < nrow_d) {
                std::int64_t target = s.col_super[u(rd[q2])];
                link[u(d)] = head[u(target)];
                head[u(target)] = d;
            }
        }
        std::int64_t info = potrf_lower(ncol, Lk, nrow);
        if (info > 0) {
            return f + info - 1;
        }
        if (nrow > ncol) {
            trsm_rlc(nrow - ncol, ncol, Lk, nrow, Lk + ncol, nrow);
        }
        pos[u(k)] = ncol;
        if (ncol < nrow) {
            std::int64_t target = s.col_super[u(rk[ncol])];
            link[u(k)] = head[u(target)];
            head[u(target)] = k;
        }
    }
    return -1;
}

void run_numeric(Factor& out, const SparseMatrix& a, const char* function) {
    WarningFlags ignored;
    NDArray vals = a.data.dtype() == out.dtype ? a.data : cast(a.data, out.dtype, ignored);
    out.values = NDArray::allocate(out.dtype, {out.symbolic->value_ptr.back()});
    out.parts = CholeskyParts{};
    std::int64_t failed = visit_float(out.dtype, [&]<class T>() {
        return numeric<T>(*out.symbolic, reinterpret_cast<const T*>(vals.data()),
                          reinterpret_cast<T*>(out.values.data()));
    });
    if (failed >= 0) {
        throw LinAlgError(std::string(function) +
                          ": the matrix is not positive definite (the leading minor of order " +
                          std::to_string(failed + 1) +
                          " after the fill-reducing ordering is not); use kind=\"ldlt\" for "
                          "indefinite matrices");
    }
}

/** The numeric phase of out.kind on out.symbolic, into out's values and parts. */
void numeric_of_kind(Factor& out, const SparseMatrix& a, const char* function) {
    check_finite(a.data, function);
    switch (out.kind) {
    case FactorKind::Cholesky:
        run_numeric(out, a, function);
        return;
    case FactorKind::Ldlt:
        ldlt_numeric(out, a, function);
        return;
    case FactorKind::Lu:
        lu_numeric(out, a, function);
        return;
    case FactorKind::Qr:
        qr_numeric(out, a, function);
        return;
    case FactorKind::IncompleteLu:
    case FactorKind::IncompleteCholesky:
        incomplete_numeric(out, a, function);
        return;
    }
}

/** The fraction of matched off-diagonal entries from which LU takes the symmetric analysis. */
constexpr double kSymmetricPattern = 0.5;

void check_square(const SparseMatrix& a, const char* function) {
    if (a.rows != a.cols) {
        throw ValueError(std::string(function) + ": the matrix must be square, got (" +
                         std::to_string(a.rows) + ", " + std::to_string(a.cols) + ")" +
                         (std::string(function) == "factorize"
                              ? "; factor a rectangular matrix with kind=\"qr\""
                              : "; pass a square matrix"));
    }
}

} // namespace

namespace detail {

void check_finite(const NDArray& values, const char* function) {
    bool finite = true;
    DType d = values.dtype();
    if (d == DType::Float32 || d == DType::Float64 || is_complex(d)) {
        NDArray c = values.c_contiguous() ? values : values.copy();
        visit_float(d, [&]<class T>() {
            finite = linalg::detail::all_finite(reinterpret_cast<const T*>(c.data()), c.size());
        });
    }
    if (!finite) {
        throw LinAlgError(std::string(function) +
                          ": the matrix has nan or inf entries, which this function does not "
                          "take; replace them with finite values first");
    }
}

} // namespace detail

std::int64_t Factor::nnz() const {
    switch (kind) {
    case FactorKind::Ldlt:
        return ldlt_nnz(*this);
    case FactorKind::Lu:
        return lu_nnz(*this);
    case FactorKind::Qr:
        return qr_nnz(*this);
    case FactorKind::IncompleteLu:
    case FactorKind::IncompleteCholesky:
        return incomplete_nnz(*this);
    case FactorKind::Cholesky:
        break;
    }
    const Symbolic& s = *symbolic;
    std::int64_t total = 0;
    for (std::int64_t k = 0; k < s.supernodes(); ++k) {
        std::int64_t ncol = s.super[u(k + 1)] - s.super[u(k)];
        std::int64_t nrow = s.rows_ptr[u(k + 1)] - s.rows_ptr[u(k)];
        total += ncol * (ncol + 1) / 2 + (nrow - ncol) * ncol;
    }
    return total;
}

Factor factorize(const SparseMatrix& a, const std::string& kind_name, const std::string& ordering,
                 const char* function) {
    std::optional<FactorKind> parsed = factor_kind_from_name(kind_name);
    if (!parsed || *parsed == FactorKind::IncompleteLu ||
        *parsed == FactorKind::IncompleteCholesky) {
        throw ValueError("factorize: kind must be \"cholesky\", \"ldlt\", \"lu\" or \"qr\", "
                         "got \"" +
                         kind_name + "\"; pass one of these, or use incomplete_factorize");
    }
    FactorKind kind = *parsed;
    bool lu = kind == FactorKind::Lu || kind == FactorKind::Qr;
    if (ordering != "default" && ordering != "amd" && ordering != "natural" &&
        !(lu && ordering == "colamd")) {
        throw ValueError(std::string("factorize: ordering must be \"default\", \"amd\"") +
                         (lu ? ", \"colamd\"" : "") + " or \"natural\" for kind=\"" + kind_name +
                         "\", got \"" + ordering + "\"; pass one of these");
    }
    if (kind != FactorKind::Qr) {
        check_square(a, function);
    }
    Factor out;
    out.kind = kind;
    out.ordering = ordering != "default" ? ordering : lu ? "colamd" : "amd";
    // LU of a matrix whose pattern is at least half symmetric is multifrontal on the analysis of
    // a + a^T, ordered by AMD; other patterns are ordered for the column-by-column LU.
    if (kind == FactorKind::Lu && ordering == "default" &&
        pattern_symmetry(a) >= kSymmetricPattern) {
        out.ordering = "amd";
    }
    out.rows = a.rows;
    out.cols = a.cols;
    out.dtype = linalg::detail::float_dtype(a.dtype());
    if (kind == FactorKind::Qr) {
        auto sym = std::make_shared<Symbolic>();
        sym->perm = qr_ordering(a, out.ordering);
        sym->n = static_cast<std::int64_t>(sym->perm.size());
        sym->a_csr = a.csr;
        sym->a_indptr = a.indptr.copy();
        sym->a_indices = a.indices.copy();
        out.symbolic = sym;
    } else {
        out.symbolic = kind == FactorKind::Lu && out.ordering != "amd" ? analyse_lu(a, out.ordering)
                                                                       : analyse(a, out.ordering);
    }
    numeric_of_kind(out, a, function);
    return out;
}

Factor incomplete_factorize(const SparseMatrix& a, const std::string& kind) {
    const char* function = "incomplete_factorize";
    if (kind != "lu" && kind != "cholesky") {
        throw ValueError("incomplete_factorize: kind must be \"lu\" or \"cholesky\", got \"" +
                         kind + "\"; pass one of these");
    }
    check_square(a, function);
    Factor out;
    out.kind = kind == "lu" ? FactorKind::IncompleteLu : FactorKind::IncompleteCholesky;
    out.ordering = "natural";
    out.rows = a.rows;
    out.cols = a.cols;
    out.dtype = linalg::detail::float_dtype(a.dtype());
    auto sym = std::make_shared<Symbolic>();
    sym->n = a.rows;
    sym->perm.resize(u(a.rows));
    std::iota(sym->perm.begin(), sym->perm.end(), 0);
    sym->a_csr = a.csr;
    sym->a_indptr = a.indptr.copy();
    sym->a_indices = a.indices.copy();
    out.symbolic = sym;
    check_finite(a.data, function);
    incomplete_numeric(out, a, function);
    return out;
}

Factor refactorize(const Factor& f, const SparseMatrix& a) {
    const char* function = "refactorize";
    const Symbolic& s = *f.symbolic;
    bool same =
        a.rows == f.rows && a.cols == f.cols && a.csr == s.a_csr && a.nnz() == s.a_indices.size() &&
        std::memcmp(a.indptr.data(), s.a_indptr.data(),
                    static_cast<std::size_t>(s.a_indptr.size()) * sizeof(std::int64_t)) == 0 &&
        std::memcmp(a.indices.data(), s.a_indices.data(),
                    static_cast<std::size_t>(s.a_indices.size()) * sizeof(std::int32_t)) == 0;
    if (!same) {
        throw ValueError("refactorize: the matrix must have the pattern and format of the "
                         "factored one; use factorize for a new pattern");
    }
    Factor out = f;
    out.dtype = linalg::detail::float_dtype(promote(f.dtype, a.dtype()).value_or(f.dtype));
    if (out.dtype != f.dtype) {
        throw TypeError("refactorize: the values must keep the factor's dtype " +
                        std::string(info(f.dtype).name) + ", got " +
                        std::string(info(a.dtype()).name) +
                        "; convert the values to the factor's dtype, or call factorize again");
    }
    numeric_of_kind(out, a, function);
    return out;
}

namespace {

/**
 * solve_in_place for one right-hand side: per supernode a dense triangular solve on its own
 * (contiguous) rows, and the rows below updated through a gathered vector: t = L21 x1 by columns
 * (contiguous, vectorized) scattered as x2 -= t forward, and x1 -= L21^H x2 as dot products with
 * four partial sums backward.
 */
template <class T, class B>
void solve_one(const Symbolic& s, const T* L, B* x) {
    std::int64_t ns = s.supernodes();
    std::vector<B> t;
    for (std::int64_t q = 0; q < ns; ++q) {
        std::int64_t f = s.super[u(q)], ncol = s.super[u(q + 1)] - f;
        const std::int32_t* rq = s.rows.data() + s.rows_ptr[u(q)];
        std::int64_t nrow = s.rows_ptr[u(q + 1)] - s.rows_ptr[u(q)];
        std::int64_t below = nrow - ncol;
        const T* Lq = L + s.value_ptr[u(q)];
        B* x1 = x + f;
        if (ncol == 1) {
            // A single column updates the rows below directly, without the gathered vector.
            B v = x1[0] / widen<B>(Lq[0]);
            x1[0] = v;
            for (std::int64_t r = 0; r < below; ++r) {
                x[rq[1 + r]] -= widen<B>(Lq[1 + r]) * v;
            }
            continue;
        }
        t.assign(u(below), B{});
        for (std::int64_t j = 0; j < ncol; ++j) {
            const T* lj = Lq + j * nrow;
            B v = x1[j] / widen<B>(lj[j]);
            x1[j] = v;
            for (std::int64_t r = j + 1; r < ncol; ++r) {
                x1[r] -= widen<B>(lj[r]) * v;
            }
            const T* l2 = lj + ncol;
            for (std::int64_t r = 0; r < below; ++r) {
                t[u(r)] += widen<B>(l2[r]) * v;
            }
        }
        for (std::int64_t r = 0; r < below; ++r) {
            x[rq[ncol + r]] -= t[u(r)];
        }
    }
    for (std::int64_t q = ns - 1; q >= 0; --q) {
        std::int64_t f = s.super[u(q)], ncol = s.super[u(q + 1)] - f;
        const std::int32_t* rq = s.rows.data() + s.rows_ptr[u(q)];
        std::int64_t nrow = s.rows_ptr[u(q + 1)] - s.rows_ptr[u(q)];
        std::int64_t below = nrow - ncol;
        const T* Lq = L + s.value_ptr[u(q)];
        B* x1 = x + f;
        if (ncol == 1) {
            // A single column reads the rows below in place instead of gathering them first.
            const T* l2 = Lq + 1;
            const std::int32_t* r2 = rq + 1;
            B a0{}, a1{}, a2{}, a3{};
            std::int64_t r = 0;
            for (; r + 4 <= below; r += 4) {
                a0 += widen<B>(conj_of(l2[r])) * x[r2[r]];
                a1 += widen<B>(conj_of(l2[r + 1])) * x[r2[r + 1]];
                a2 += widen<B>(conj_of(l2[r + 2])) * x[r2[r + 2]];
                a3 += widen<B>(conj_of(l2[r + 3])) * x[r2[r + 3]];
            }
            for (; r < below; ++r) {
                a0 += widen<B>(conj_of(l2[r])) * x[r2[r]];
            }
            B a = (a0 + a1) + (a2 + a3);
            x1[0] = (x1[0] - a) / widen<B>(Lq[0]);
            continue;
        }
        t.resize(u(below));
        for (std::int64_t r = 0; r < below; ++r) {
            t[u(r)] = x[rq[ncol + r]];
        }
        for (std::int64_t j = ncol - 1; j >= 0; --j) {
            const T* lj = Lq + j * nrow;
            const T* l2 = lj + ncol;
            B a0{}, a1{}, a2{}, a3{};
            std::int64_t r = 0;
            for (; r + 4 <= below; r += 4) {
                a0 += widen<B>(conj_of(l2[r])) * t[u(r)];
                a1 += widen<B>(conj_of(l2[r + 1])) * t[u(r + 1)];
                a2 += widen<B>(conj_of(l2[r + 2])) * t[u(r + 2)];
                a3 += widen<B>(conj_of(l2[r + 3])) * t[u(r + 3)];
            }
            for (; r < below; ++r) {
                a0 += widen<B>(conj_of(l2[r])) * t[u(r)];
            }
            B a = (a0 + a1) + (a2 + a3);
            for (std::int64_t i = j + 1; i < ncol; ++i) {
                a += widen<B>(conj_of(lj[i])) * x1[i];
            }
            x1[j] = (x1[j] - a) / widen<B>(lj[j]);
        }
    }
}

/** Solve L L^H x = b in place on the rows of x (n x k, row-major, new numbering). */
template <class T, class B>
void solve_in_place(const Symbolic& s, const T* L, B* x, std::int64_t k) {
    if (k == 1) {
        solve_one(s, L, x);
        return;
    }
    std::int64_t ns = s.supernodes();
    std::vector<B> acc(u(k));
    // Forward: L y = b.
    for (std::int64_t q = 0; q < ns; ++q) {
        std::int64_t f = s.super[u(q)], l = s.super[u(q + 1)], ncol = l - f;
        const std::int32_t* rq = s.rows.data() + s.rows_ptr[u(q)];
        std::int64_t nrow = s.rows_ptr[u(q + 1)] - s.rows_ptr[u(q)];
        const T* Lq = L + s.value_ptr[u(q)];
        for (std::int64_t j = 0; j < ncol; ++j) {
            B* xj = x + (f + j) * k;
            B d = widen<B>(Lq[j + j * nrow]);
            for (std::int64_t c = 0; c < k; ++c) {
                xj[c] /= d;
            }
            for (std::int64_t r = j + 1; r < nrow; ++r) {
                B v = widen<B>(Lq[r + j * nrow]);
                B* xr = x + static_cast<std::int64_t>(rq[r]) * k;
                for (std::int64_t c = 0; c < k; ++c) {
                    xr[c] -= v * xj[c];
                }
            }
        }
    }
    // Backward: L^H x = y.
    for (std::int64_t q = ns - 1; q >= 0; --q) {
        std::int64_t f = s.super[u(q)], l = s.super[u(q + 1)], ncol = l - f;
        const std::int32_t* rq = s.rows.data() + s.rows_ptr[u(q)];
        std::int64_t nrow = s.rows_ptr[u(q + 1)] - s.rows_ptr[u(q)];
        const T* Lq = L + s.value_ptr[u(q)];
        for (std::int64_t j = ncol - 1; j >= 0; --j) {
            B* xj = x + (f + j) * k;
            std::fill(acc.begin(), acc.end(), B{});
            for (std::int64_t r = j + 1; r < nrow; ++r) {
                B v = widen<B>(conj_of(Lq[r + j * nrow]));
                const B* xr = x + static_cast<std::int64_t>(rq[r]) * k;
                for (std::int64_t c = 0; c < k; ++c) {
                    acc[u(c)] += v * xr[c];
                }
            }
            B d = widen<B>(Lq[j + j * nrow]);
            for (std::int64_t c = 0; c < k; ++c) {
                xj[c] = (xj[c] - acc[u(c)]) / d;
            }
        }
    }
}

DType solve_dtype(DType factor, DType b) {
    DType d = promote(factor, b).value_or(DType::Float64);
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

} // namespace

namespace {

NDArray solve_once(const Factor& f, const NDArray& b, bool transpose);

/** Rows of `bytes` bytes: to[i] = from[perm[i]], or to[perm[i]] = from[i] when `scatter`. */
void permute_rows(char* to, const char* from, const std::int32_t* perm, std::int64_t n,
                  std::int64_t bytes, bool scatter) {
    auto rows = [&]<class W>() {
        auto* t = reinterpret_cast<W*>(to);
        const auto* f = reinterpret_cast<const W*>(from);
        for (std::int64_t i = 0; i < n; ++i) {
            if (scatter) {
                t[perm[i]] = f[i];
            } else {
                t[i] = f[perm[i]];
            }
        }
    };
    if (bytes == 8) {
        rows.template operator()<std::uint64_t>();
    } else if (bytes == 16) {
        rows.template operator()<std::array<std::uint64_t, 2>>();
    } else if (bytes == 4) {
        rows.template operator()<std::uint32_t>();
    } else {
        for (std::int64_t i = 0; i < n; ++i) {
            std::int64_t a = scatter ? perm[i] : i, b = scatter ? i : perm[i];
            std::memcpy(to + a * bytes, from + b * bytes, static_cast<std::size_t>(bytes));
        }
    }
}

/**
 * Iterative refinement of an LDL^T solution: the threshold pivoting (u = 0.01) can leave a
 * backward error well above n eps on indefinite matrices. While the normwise backward error
 * ||b - a x||_inf / (||a||_inf ||x||_inf + ||b||_inf) of some column exceeds n eps and still
 * decreases, solve for the residual and correct x, at most twice. a is Hermitian and given by
 * its lower triangle.
 */
NDArray refine_ldlt(const Factor& f, const NDArray& b, NDArray x) {
    const Symbolic& s = *f.symbolic;
    std::int64_t n = f.rows;
    std::int64_t k = b.ndim() == 2 ? b.shape()[1] : 1;
    DType d = x.dtype();
    WarningFlags ignored;
    NDArray bc = cast(b.c_contiguous() ? b : b.copy(), d, ignored);
    const auto* ptr = reinterpret_cast<const std::int64_t*>(s.a_indptr.data());
    const auto* idx = reinterpret_cast<const std::int32_t*>(s.a_indices.data());
    visit_float(f.dtype, [&]<class T>() {
        const T* av = reinterpret_cast<const T*>(std::get<LdltParts>(f.parts).a_values.data());
        visit_float(d, [&]<class B>() {
            if constexpr ((is_complex_v<B> || !is_complex_v<T>) &&
                          sizeof(lp::Real<B>) >= sizeof(lp::Real<T>)) {
                using R = lp::Real<B>;
                // y = a z from the lower triangle; with Norm, also the row sums of |a| over both
                // triangles, accumulated in the same order.
                std::vector<R> rows(u(n), R{});
                auto apply = [&]<bool Norm>(const B* z, B* y) {
                    std::fill(y, y + n * k, B{});
                    for (std::int64_t major = 0; major < n; ++major) {
                        for (std::int64_t t = ptr[major]; t < ptr[major + 1]; ++t) {
                            std::int64_t i = s.a_csr ? major : idx[t];
                            std::int64_t j = s.a_csr ? idx[t] : major;
                            if (i < j) {
                                // The rest of a sorted row is above the diagonal.
                                if (s.a_csr) {
                                    break;
                                }
                                continue;
                            }
                            B v = widen<B>(av[t]);
                            if constexpr (Norm) {
                                R m = static_cast<R>(std::abs(v));
                                rows[u(i)] += m;
                                if (i != j) {
                                    rows[u(j)] += m;
                                }
                            }
                            if (k == 1) {
                                y[i] += v * z[j];
                                if (i != j) {
                                    y[j] += conj_of(v) * z[i];
                                }
                                continue;
                            }
                            for (std::int64_t c = 0; c < k; ++c) {
                                y[i * k + c] += v * z[j * k + c];
                                if (i != j) {
                                    y[j * k + c] += conj_of(v) * z[i * k + c];
                                }
                            }
                        }
                    }
                };
                R anorm = 0;
                const B* bv = reinterpret_cast<const B*>(bc.data());
                NDArray r = NDArray::allocate(d, b.shape());
                // ||a||_inf comes from the first product.
                bool first = true;
                auto backward_error = [&](const B* xv, B* rv) {
                    if (first) {
                        apply.template operator()<true>(xv, rv);
                        for (R m : rows) {
                            anorm = std::max(anorm, m);
                        }
                        first = false;
                    } else {
                        apply.template operator()<false>(xv, rv);
                    }
                    R worst = 0;
                    for (std::int64_t c = 0; c < k; ++c) {
                        R rn = 0, xn = 0, bn = 0;
                        for (std::int64_t i = 0; i < n; ++i) {
                            rv[i * k + c] = bv[i * k + c] - rv[i * k + c];
                            rn = std::max(rn, static_cast<R>(std::abs(rv[i * k + c])));
                            xn = std::max(xn, static_cast<R>(std::abs(xv[i * k + c])));
                            bn = std::max(bn, static_cast<R>(std::abs(bv[i * k + c])));
                        }
                        R denom = anorm * xn + bn;
                        worst = std::max(worst, denom > 0 ? rn / denom : R{});
                    }
                    return worst;
                };
                R target = static_cast<R>(n) * std::numeric_limits<R>::epsilon();
                R err = backward_error(reinterpret_cast<const B*>(x.data()),
                                       reinterpret_cast<B*>(r.data()));
                for (int step = 0; step < 2 && err > target; ++step) {
                    NDArray dx = solve_once(f, r, false);
                    NDArray next = x.copy();
                    B* nv = reinterpret_cast<B*>(next.data());
                    const B* dv = reinterpret_cast<const B*>(dx.data());
                    for (std::int64_t i = 0; i < n * k; ++i) {
                        nv[i] += dv[i];
                    }
                    NDArray rn = NDArray::allocate(d, b.shape());
                    R e2 = backward_error(nv, reinterpret_cast<B*>(rn.data()));
                    if (!(e2 < err)) {
                        break;
                    }
                    x = next;
                    r = rn;
                    err = e2;
                }
            }
        });
    });
    return x;
}

} // namespace

NDArray factor_solve(const Factor& f, const NDArray& b, bool transpose) {
    if (b.ndim() != 1 && b.ndim() != 2) {
        throw ValueError("factor_solve: b must have one or two dimensions, got " +
                         std::to_string(b.ndim()) + "; pass b of shape (n,) or (n, k)");
    }
    std::int64_t want = transpose ? f.cols : f.rows;
    if (b.shape()[0] != want) {
        throw ValueError("factor_solve: b has " + std::to_string(b.shape()[0]) + " rows, " +
                         (transpose ? "the transposed matrix " : "the factored matrix ") +
                         std::to_string(want) + "; pass b with " + std::to_string(want) + " rows");
    }
    if (b.dtype() == DType::String) {
        throw TypeError("factor_solve: b must be numeric; convert numbers stored as text with "
                        "b.astype(pyst.float64)");
    }
    // The transposed solve is with a^H, which is a itself for a Hermitian factorization.
    bool hermitian = f.kind == FactorKind::Cholesky || f.kind == FactorKind::Ldlt ||
                     f.kind == FactorKind::IncompleteCholesky;
    NDArray x = solve_once(f, b, transpose && !hermitian);
    return f.kind == FactorKind::Ldlt ? refine_ldlt(f, b, x) : x;
}

namespace {

NDArray solve_once(const Factor& f, const NDArray& b, bool transpose) {
    if (f.kind == FactorKind::Qr) {
        return qr_solve(f, b, solve_dtype(f.dtype, b.dtype()), transpose);
    }
    const Symbolic& s = *f.symbolic;
    std::int64_t k = b.ndim() == 2 ? b.shape()[1] : 1;
    DType d = solve_dtype(f.dtype, b.dtype());
    WarningFlags ignored;
    NDArray bc = cast(b.c_contiguous() ? b : b.copy(), d, ignored);
    NDArray x = NDArray::allocate(d, b.shape());
    std::int64_t item = info(d).itemsize;
    // Permute into the factor's numbering, solve, permute back.
    NDArray work = NDArray::allocate(d, {f.rows, k});
    if (f.kind == FactorKind::Lu) {
        // a[:, q] = P^T L U: rows go to their pivot positions, the solution comes back through
        // the column ordering; the transposed solve runs the other way.
        const LuParts& parts = std::get<LuParts>(f.parts);
        const auto* pinv = reinterpret_cast<const std::int32_t*>(parts.pinv.data());
        const std::int32_t* q = parts.q.size() == f.rows
                                    ? reinterpret_cast<const std::int32_t*>(parts.q.data())
                                    : s.perm.data();
        for (std::int64_t i = 0; i < f.rows; ++i) {
            std::int64_t to = transpose ? i : pinv[i];
            std::int64_t from = transpose ? q[i] : i;
            std::memcpy(work.data() + to * k * item, bc.data() + from * k * item,
                        static_cast<std::size_t>(k * item));
        }
        lu_solve(f, work, k, transpose);
        for (std::int64_t i = 0; i < f.rows; ++i) {
            std::int64_t to = transpose ? i : q[i];
            std::int64_t from = transpose ? pinv[i] : i;
            std::memcpy(x.data() + to * k * item, work.data() + from * k * item,
                        static_cast<std::size_t>(k * item));
        }
        return x;
    }
    permute_rows(work.data(), bc.data(), s.perm.data(), f.rows, k * item, false);
    if (f.kind == FactorKind::IncompleteLu || f.kind == FactorKind::IncompleteCholesky) {
        incomplete_solve(f, work, k, transpose);
    } else if (f.kind == FactorKind::Ldlt) {
        ldlt_solve(f, work, k);
    } else
        visit_float(f.dtype, [&]<class T>() {
            const T* L = reinterpret_cast<const T*>(f.values.data());
            visit_float(d, [&]<class B>() {
                B* w = reinterpret_cast<B*>(work.data());
                // b's dtype is the promotion of the factor's, so B is never narrower than T.
                if constexpr ((is_complex_v<B> || !is_complex_v<T>) &&
                              sizeof(lp::Real<B>) >= sizeof(lp::Real<T>)) {
                    solve_in_place<T, B>(s, L, w, k);
                }
            });
        });
    permute_rows(x.data(), work.data(), s.perm.data(), f.rows, k * item, true);
    return x;
}

} // namespace

void factor_logdet(const Factor& f, NDArray& sign, NDArray& logabsdet) {
    if (f.kind == FactorKind::IncompleteLu || f.kind == FactorKind::IncompleteCholesky) {
        throw ValueError("factor_logdet: an incomplete factorization does not give the "
                         "determinant; use factorize");
    }
    const Symbolic& s = *f.symbolic;
    double total = 0;
    double sign_value = 1;
    std::complex<double> phase = 1.0;
    bool pivoted = f.kind == FactorKind::Lu || f.kind == FactorKind::Qr;
    if (pivoted) {
        if (f.rows != f.cols) {
            throw ValueError("factor_logdet: the determinant needs a square matrix, the factored "
                             "one is (" +
                             std::to_string(f.rows) + ", " + std::to_string(f.cols) +
                             "); factor a square matrix");
        }
        if (f.kind == FactorKind::Lu) {
            lu_logdet(f, total, phase);
        } else {
            qr_logdet(f, total, phase);
        }
        sign_value = phase.real();
    } else if (f.kind == FactorKind::Ldlt) {
        ldlt_logdet(f, total, sign_value);
    } else
        visit_float(f.dtype, [&]<class T>() {
            const T* L = reinterpret_cast<const T*>(f.values.data());
            for (std::int64_t q = 0; q < s.supernodes(); ++q) {
                std::int64_t ncol = s.super[u(q + 1)] - s.super[u(q)];
                std::int64_t nrow = s.rows_ptr[u(q + 1)] - s.rows_ptr[u(q)];
                const T* Lq = L + s.value_ptr[u(q)];
                for (std::int64_t j = 0; j < ncol; ++j) {
                    total += 2.0 * std::log(static_cast<double>(std::real(Lq[j + j * nrow])));
                }
            }
        });
    bool complex = is_complex(f.dtype);
    DType real = linalg::detail::real_dtype(f.dtype);
    WarningFlags ignored;
    NDArray one = NDArray::allocate(DType::Float64, {});
    *reinterpret_cast<double*>(one.data()) = sign_value;
    sign = cast(one, complex ? f.dtype : real, ignored);
    if (complex && pivoted) {
        NDArray z = NDArray::allocate(DType::Complex128, {});
        *reinterpret_cast<std::complex<double>*>(z.data()) = phase;
        sign = cast(z, f.dtype, ignored);
    }
    NDArray value = NDArray::allocate(DType::Float64, {});
    *reinterpret_cast<double*>(value.data()) = total;
    logabsdet = cast(value, real, ignored);
}

} // namespace pyst::sparse
