// SPDX-License-Identifier: MIT
/**
 * @file
 * Approximate minimum degree ordering on a quotient graph (Amestoy, Davis and Duff, "An
 * approximate minimum degree ordering algorithm", SIAM J. Matrix Anal. Appl. 17, 1996).
 */

#include "sparse/ordering.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>

namespace pyst::sparse {

namespace {

enum Status : char { kVariable, kElement, kAbsorbed, kMerged, kDense };

/**
 * Doubly linked lists of variables by degree, each a ring through its own sentinel node n + d,
 * so that insertion and removal take no branches. A variable is inserted at the head.
 */
struct Buckets {
    std::int64_t n;
    std::vector<std::int32_t> next, prev;
    explicit Buckets(std::int64_t n_)
        : n(n_), next(static_cast<std::size_t>(2 * n_ + 1)),
          prev(static_cast<std::size_t>(2 * n_ + 1)) {
        for (std::int64_t k = n; k <= 2 * n; ++k) {
            next[static_cast<std::size_t>(k)] = static_cast<std::int32_t>(k);
            prev[static_cast<std::size_t>(k)] = static_cast<std::int32_t>(k);
        }
    }
    /** The first variable of degree d, or -1. */
    std::int32_t head(std::int64_t d) const {
        std::int32_t h = next[static_cast<std::size_t>(n + d)];
        return h < n ? h : -1;
    }
    void insert(std::int32_t i, std::int64_t d) {
        auto s = static_cast<std::int32_t>(n + d);
        std::int32_t first = next[static_cast<std::size_t>(s)];
        next[static_cast<std::size_t>(i)] = first;
        prev[static_cast<std::size_t>(i)] = s;
        prev[static_cast<std::size_t>(first)] = i;
        next[static_cast<std::size_t>(s)] = i;
    }
    /** Remove variable i, which must be in a list. */
    void remove(std::int32_t i) {
        std::int32_t a = prev[static_cast<std::size_t>(i)];
        std::int32_t b = next[static_cast<std::size_t>(i)];
        next[static_cast<std::size_t>(a)] = b;
        prev[static_cast<std::size_t>(b)] = a;
    }
};

/**
 * Variable-length integer lists in one pool: each list has an offset, a length and a capacity;
 * a full list moves to the end of the pool with twice the room, and the pool is compacted when
 * most of it is garbage. Avoids one allocation per vertex; the pool grows without initializing
 * its room.
 */
struct Lists {
    std::unique_ptr<std::int32_t[]> pool;
    std::int64_t used = 0, room = 0;
    std::vector<std::int64_t> off, len, cap;
    std::int64_t live = 0;
    explicit Lists(std::int64_t n)
        : off(static_cast<std::size_t>(n), 0), len(static_cast<std::size_t>(n), 0),
          cap(static_cast<std::size_t>(n), 0) {}
    std::int32_t* begin(std::int64_t i) { return pool.get() + off[static_cast<std::size_t>(i)]; }
    std::int32_t* end(std::int64_t i) { return begin(i) + len[static_cast<std::size_t>(i)]; }
    std::int64_t size(std::int64_t i) const { return len[static_cast<std::size_t>(i)]; }
    void reserve(std::int64_t i, std::int64_t want) {
        auto ui = static_cast<std::size_t>(i);
        if (cap[ui] >= want) {
            return;
        }
        if (used > 4 * live + 1024) {
            compact();
        }
        std::int64_t c = std::max<std::int64_t>(want, 2 * cap[ui] + 4);
        if (used + c > room) {
            grow(std::max(2 * room, used + c));
        }
        std::int64_t start = used;
        used += c;
        std::copy(pool.get() + off[ui], pool.get() + off[ui] + len[ui], pool.get() + start);
        live += c - cap[ui];
        off[ui] = start;
        cap[ui] = c;
    }
    void push(std::int64_t i, std::int32_t v) {
        reserve(i, size(i) + 1);
        pool[static_cast<std::size_t>(off[static_cast<std::size_t>(i)] +
                                      len[static_cast<std::size_t>(i)]++)] = v;
    }
    void assign(std::int64_t i, const std::int32_t* first, const std::int32_t* last) {
        len[static_cast<std::size_t>(i)] = 0;
        reserve(i, last - first);
        std::copy(first, last, begin(i));
        len[static_cast<std::size_t>(i)] = last - first;
    }
    void truncate(std::int64_t i, std::int64_t length) {
        len[static_cast<std::size_t>(i)] = length;
    }
    void clear(std::int64_t i) {
        auto ui = static_cast<std::size_t>(i);
        live -= cap[ui];
        len[ui] = 0;
        cap[ui] = 0;
    }
    void grow(std::int64_t to) {
        std::unique_ptr<std::int32_t[]> fresh(new std::int32_t[static_cast<std::size_t>(to)]);
        std::copy(pool.get(), pool.get() + used, fresh.get());
        pool.swap(fresh);
        room = to;
    }
    void compact() {
        std::unique_ptr<std::int32_t[]> fresh(
            new std::int32_t[static_cast<std::size_t>(std::max<std::int64_t>(live, room))]);
        std::int64_t at = 0;
        for (std::size_t i = 0; i < off.size(); ++i) {
            std::copy(pool.get() + off[i], pool.get() + off[i] + len[i], fresh.get() + at);
            off[i] = at;
            at += cap[i];
        }
        pool.swap(fresh);
        used = at;
    }
};

/** A range over list i of `lists`, for range-for loops. */
struct Span {
    const std::int32_t* first;
    const std::int32_t* last;
    const std::int32_t* begin() const { return first; }
    const std::int32_t* end() const { return last; }
};

Span span(Lists& lists, std::int64_t i) {
    return {lists.begin(i), lists.end(i)};
}

} // namespace

/**
 * The minimum degree elimination on a prepared quotient graph: variables 0 .. n - 1 (status
 * kVariable, with their adjacency in `adj`: the adjacent variables first, `nvar` of them, then
 * the adjacent elements; and approximate degrees), elements with ids up to N. Appends the
 * eliminated variables to `order`.
 *
 * Each step eliminates a variable p of least approximate degree, which becomes an element whose
 * variables L_p are those adjacent to p directly or through its elements (which p absorbs). For
 * the variables of L_p, in this order: the lists drop entries that have stopped being variables or
 * elements and the variables now joined through p, and gain p in the room this frees (p itself or
 * an element of p left them); |L_e \ L_p| is counted for their other elements, and an element with
 * none left is absorbed into p (aggressive absorption); variables with equal adjacency, found
 * through a hash of their lists, merge into supervariables; and they get their approximate
 * external degrees. Variables adjacent to nothing but p are not eliminated with it (mass
 * elimination): they merge into one supervariable, and eliminating them at once gave COLAMD
 * 3% more fill on random patterns at no measurable gain in time.
 */
void eliminate(std::int64_t n, std::int64_t N, std::vector<char>& status, Lists& adj,
               std::vector<std::int32_t>& nvar, Lists& evars, std::vector<std::int64_t>& elemw,
               std::vector<std::int64_t>& degree, std::int64_t remaining,
               std::vector<std::int32_t>& order) {
    auto u = [](std::int64_t i) {
        return static_cast<std::size_t>(i);
    };
    std::vector<std::int64_t> weight(u(n), 1);
    std::vector<std::int32_t> chain_next(u(n), -1), chain_last(u(n));
    for (std::int64_t i = 0; i < n; ++i) {
        chain_last[u(i)] = static_cast<std::int32_t>(i);
    }
    Buckets buckets(n);
    for (std::int64_t i = n - 1; i >= 0; --i) {
        if (status[u(i)] == kVariable) {
            buckets.insert(static_cast<std::int32_t>(i), degree[u(i)]);
        }
    }
    std::vector<std::int64_t> mark(u(N), 0), wtag(u(N), 0), we(u(N), 0);
    std::int64_t stamp = 0;
    std::int64_t mindeg = 0;
    std::vector<std::int32_t> lp;
    // Per variable of L_p: the external degree beyond L_p, and the hash of its lists.
    std::vector<std::int64_t> external(u(n), 0), hash(u(n), 0);
    // Hash buckets: the first variable of each bucket and the next one in it; a bucket's
    // variables in increasing order.
    std::int64_t hsize = 1;
    while (hsize < n) {
        hsize *= 2;
    }
    std::vector<std::int32_t> hhead(u(hsize), -1), hnext(u(n), -1), group;
    auto append_chain = [&](std::int32_t v) {
        for (std::int32_t k = v; k >= 0; k = chain_next[u(k)]) {
            order.push_back(k);
        }
    };
    auto vars_of = [&](std::int64_t i) {
        return Span{adj.begin(i), adj.begin(i) + nvar[u(i)]};
    };
    auto elems_of = [&](std::int64_t i) {
        return Span{adj.begin(i) + nvar[u(i)], adj.end(i)};
    };
    while (remaining > 0) {
        while (buckets.head(mindeg) < 0) {
            ++mindeg;
        }
        std::int32_t p = buckets.head(mindeg);
        buckets.remove(p);
        // L_p: the variables adjacent to p, directly or through its elements.
        std::int64_t lstamp = ++stamp;
        mark[u(p)] = lstamp;
        lp.clear();
        for (std::int32_t j : vars_of(p)) {
            if (status[u(j)] == kVariable && mark[u(j)] != lstamp) {
                mark[u(j)] = lstamp;
                lp.push_back(j);
            }
        }
        for (std::int32_t e : elems_of(p)) {
            if (status[u(e)] != kElement) {
                continue;
            }
            for (std::int32_t j : span(evars, e)) {
                if (status[u(j)] == kVariable && mark[u(j)] != lstamp) {
                    mark[u(j)] = lstamp;
                    lp.push_back(j);
                }
            }
            status[u(e)] = kAbsorbed;
            evars.clear(e);
        }
        status[u(p)] = kElement;
        adj.clear(p);
        nvar[u(p)] = 0;
        append_chain(p);
        remaining -= weight[u(p)];
        std::int64_t lpw = 0;
        for (std::int32_t i : lp) {
            buckets.remove(i);
            lpw += weight[u(i)];
        }
        // The lists of L_p drop eliminated variables, the variables now joined through p and
        // absorbed elements, and end with p; |L_e \ L_p| of their other elements is counted.
        std::int64_t wstamp = ++stamp;
        for (std::int32_t i : lp) {
            std::int32_t* first = adj.begin(i);
            std::int32_t* last = adj.end(i);
            std::int32_t* mid = first + nvar[u(i)];
            std::int32_t* w = first;
            for (const std::int32_t* r = first; r < mid; ++r) {
                std::int32_t j = *r;
                if (status[u(j)] == kVariable && mark[u(j)] != lstamp) {
                    *w++ = j;
                }
            }
            nvar[u(i)] = static_cast<std::int32_t>(w - first);
            std::int64_t wi = weight[u(i)];
            for (const std::int32_t* r = mid; r < last; ++r) {
                std::int32_t e = *r;
                if (status[u(e)] != kElement) {
                    continue;
                }
                if (wtag[u(e)] != wstamp) {
                    wtag[u(e)] = wstamp;
                    we[u(e)] = elemw[u(e)];
                }
                we[u(e)] -= wi;
                *w++ = e;
            }
            auto kept = w - first;
            adj.truncate(i, kept);
            adj.push(i, p);
        }
        // Elements covered by L_p are absorbed into p; external degrees and hashes of the
        // remaining lists.
        for (std::int32_t i : lp) {
            std::int64_t ext = 0, h = p;
            for (std::int32_t j : vars_of(i)) {
                ext += weight[u(j)];
                h += j;
            }
            std::int32_t* first = adj.begin(i) + nvar[u(i)];
            std::int32_t* last = adj.end(i) - 1; // p
            std::int32_t* w = first;
            for (const std::int32_t* r = first; r < last; ++r) {
                std::int32_t e = *r;
                if (status[u(e)] != kElement) {
                    continue;
                }
                if (we[u(e)] <= 0) {
                    status[u(e)] = kAbsorbed;
                    evars.clear(e);
                    continue;
                }
                ext += we[u(e)];
                h += e;
                *w++ = e;
            }
            *w++ = p;
            adj.truncate(i, w - adj.begin(i));
            external[u(i)] = ext;
            hash[u(i)] = h & (hsize - 1);
        }
        // Supervariables: variables of L_p with the same lists, found within hash buckets. The
        // smallest index of a set stays and the others follow it in increasing order. (Keeping
        // the one met last in L_p, first in its degree list, gave 9% more fill on the 2-D grid
        // with couplings across its rows, LU's a + a^T on the convection-diffusion grids.)
        for (std::int32_t i : lp) {
            auto h = u(hash[u(i)]);
            hnext[u(i)] = hhead[h];
            hhead[h] = i;
        }
        for (std::int32_t i0 : lp) {
            auto h = u(hash[u(i0)]);
            std::int32_t head = hhead[h];
            if (head < 0) {
                continue; // bucket done
            }
            hhead[h] = -1;
            if (hnext[u(head)] < 0) {
                continue; // alone in its bucket
            }
            group.clear();
            for (std::int32_t i = head; i >= 0; i = hnext[u(i)]) {
                group.push_back(i);
            }
            std::sort(group.begin(), group.end());
            for (std::size_t a = 0; a + 1 < group.size(); ++a) {
                std::int32_t i = group[a];
                if (status[u(i)] != kVariable) {
                    continue;
                }
                std::int64_t cstamp = -1;
                for (std::size_t b = a + 1; b < group.size(); ++b) {
                    std::int32_t j = group[b];
                    if (status[u(j)] != kVariable || adj.size(i) != adj.size(j) ||
                        nvar[u(i)] != nvar[u(j)]) {
                        continue;
                    }
                    // Lists hold no repeats, so equal sizes and every entry of j marked by i
                    // mean equal sets.
                    if (cstamp < 0) {
                        cstamp = ++stamp;
                        for (std::int32_t x : span(adj, i)) {
                            mark[u(x)] = cstamp;
                        }
                    }
                    bool equal = true;
                    for (std::int32_t x : span(adj, j)) {
                        equal = equal && mark[u(x)] == cstamp;
                    }
                    if (!equal) {
                        continue;
                    }
                    weight[u(i)] += weight[u(j)];
                    status[u(j)] = kMerged;
                    chain_next[u(chain_last[u(i)])] = j;
                    chain_last[u(i)] = chain_last[u(j)];
                    adj.clear(j);
                    nvar[u(j)] = 0;
                }
            }
        }
        lp.erase(std::remove_if(lp.begin(), lp.end(),
                                [&](std::int32_t i) { return status[u(i)] != kVariable; }),
                 lp.end());
        evars.assign(p, lp.data(), lp.data() + lp.size());
        elemw[u(p)] = lpw;
        // Approximate external degrees.
        for (std::int32_t i : lp) {
            std::int64_t d = lpw - weight[u(i)] + external[u(i)];
            d = std::min(d, degree[u(i)] + lpw - weight[u(i)]);
            d = std::min(d, remaining - weight[u(i)]);
            degree[u(i)] = std::max<std::int64_t>(d, 0);
            buckets.insert(i, degree[u(i)]);
            mindeg = std::min(mindeg, degree[u(i)]);
        }
    }
}

std::vector<std::int32_t> amd(const Graph& g) {
    const std::int64_t n = g.n;
    std::vector<std::int32_t> order;
    order.reserve(static_cast<std::size_t>(n));
    if (n == 0) {
        return order;
    }
    auto u = [](std::int64_t i) {
        return static_cast<std::size_t>(i);
    };
    std::vector<char> status(u(n), kVariable);
    // Rows far denser than average would make every step expensive: they are ordered last.
    auto dense_limit =
        static_cast<std::int64_t>(std::max(16.0, 10.0 * std::sqrt(static_cast<double>(n))));
    for (std::int64_t i = 0; i < n; ++i) {
        if (g.ptr[u(i + 1)] - g.ptr[u(i)] > dense_limit) {
            status[u(i)] = kDense;
        }
    }
    Lists adj(n), evars(n);
    std::vector<std::int32_t> nvar(u(n), 0);
    std::vector<std::int32_t> tmp;
    std::vector<std::int64_t> degree(u(n), 0), elemw(u(n), 0);
    std::int64_t remaining = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        if (status[u(i)] != kVariable) {
            continue;
        }
        ++remaining;
        tmp.clear();
        for (std::int64_t t = g.ptr[u(i)]; t < g.ptr[u(i + 1)]; ++t) {
            std::int32_t j = g.adj[u(t)];
            if (j != i && status[u(j)] == kVariable) {
                tmp.push_back(j);
            }
        }
        adj.assign(i, tmp.data(), tmp.data() + tmp.size());
        nvar[u(i)] = static_cast<std::int32_t>(tmp.size());
        degree[u(i)] = static_cast<std::int64_t>(tmp.size());
    }
    eliminate(n, n, status, adj, nvar, evars, elemw, degree, remaining, order);
    for (std::int64_t i = 0; i < n; ++i) {
        if (status[u(i)] == kDense) {
            order.push_back(static_cast<std::int32_t>(i));
        }
    }
    return order;
}

std::vector<std::int32_t> colamd(std::int64_t m, std::int64_t n,
                                 const std::vector<std::int64_t>& colptr,
                                 const std::vector<std::int32_t>& rowind) {
    // Columns are the variables and rows the initial elements (ids n .. n + m - 1): eliminating a
    // column joins the rows it touches, which is minimum degree on the pattern of a^T a without
    // forming it. Rows denser than 10 sqrt(n) are ignored, columns denser than 10 sqrt(m) are
    // ordered last.
    auto u = [](std::int64_t i) {
        return static_cast<std::size_t>(i);
    };
    std::vector<std::int32_t> order;
    order.reserve(u(n));
    std::int64_t N = n + m;
    std::vector<char> status(u(N), kVariable);
    auto dense_row =
        static_cast<std::int64_t>(std::max(16.0, 10.0 * std::sqrt(static_cast<double>(n))));
    auto dense_col =
        static_cast<std::int64_t>(std::max(16.0, 10.0 * std::sqrt(static_cast<double>(m))));
    std::vector<std::int64_t> row_count(u(m), 0);
    for (std::int64_t t = 0; t < colptr[u(n)]; ++t) {
        ++row_count[u(rowind[u(t)])];
    }
    for (std::int64_t j = 0; j < n; ++j) {
        if (colptr[u(j + 1)] - colptr[u(j)] > dense_col) {
            status[u(j)] = kDense;
        }
    }
    for (std::int64_t r = 0; r < m; ++r) {
        status[u(n + r)] = row_count[u(r)] > dense_row ? kAbsorbed : kElement;
    }
    Lists adj(n), evars(N);
    std::vector<std::int32_t> nvar(u(n), 0);
    std::vector<std::int64_t> degree(u(n), 0), elemw(u(N), 0);
    // Rows' columns (only columns still variables), in increasing order.
    std::vector<std::int64_t> row_ptr(u(m + 1), 0);
    for (std::int64_t j = 0; j < n; ++j) {
        if (status[u(j)] != kVariable) {
            continue;
        }
        for (std::int64_t t = colptr[u(j)]; t < colptr[u(j + 1)]; ++t) {
            std::int64_t r = rowind[u(t)];
            if (status[u(n + r)] == kElement) {
                ++row_ptr[u(r + 1)];
            }
        }
    }
    for (std::int64_t r = 0; r < m; ++r) {
        row_ptr[u(r + 1)] += row_ptr[u(r)];
    }
    std::vector<std::int32_t> row_cols(u(row_ptr[u(m)]));
    {
        std::vector<std::int64_t> next(row_ptr.begin(), row_ptr.end() - 1);
        for (std::int64_t j = 0; j < n; ++j) {
            if (status[u(j)] != kVariable) {
                continue;
            }
            for (std::int64_t t = colptr[u(j)]; t < colptr[u(j + 1)]; ++t) {
                std::int64_t r = rowind[u(t)];
                if (status[u(n + r)] == kElement) {
                    row_cols[u(next[u(r)]++)] = static_cast<std::int32_t>(j);
                }
            }
        }
    }
    for (std::int64_t r = 0; r < m; ++r) {
        const std::int32_t* first = row_cols.data() + row_ptr[u(r)];
        const std::int32_t* last = row_cols.data() + row_ptr[u(r + 1)];
        evars.assign(n + r, first, last);
        elemw[u(n + r)] = last - first;
        if (first == last) {
            status[u(n + r)] = kAbsorbed;
        }
    }
    std::int64_t remaining = 0;
    std::vector<std::int32_t> tmp;
    for (std::int64_t j = 0; j < n; ++j) {
        if (status[u(j)] != kVariable) {
            continue;
        }
        ++remaining;
        tmp.clear();
        std::int64_t d = 0;
        for (std::int64_t t = colptr[u(j)]; t < colptr[u(j + 1)]; ++t) {
            std::int64_t r = rowind[u(t)];
            if (status[u(n + r)] == kElement) {
                tmp.push_back(static_cast<std::int32_t>(n + r));
                d += elemw[u(n + r)] - 1;
            }
        }
        if (std::adjacent_find(tmp.begin(), tmp.end(), std::greater_equal<>()) != tmp.end()) {
            std::sort(tmp.begin(), tmp.end());
            tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
        }
        adj.assign(j, tmp.data(), tmp.data() + tmp.size());
        degree[u(j)] = d;
    }
    for (std::int64_t j = 0; j < n; ++j) {
        if (status[u(j)] == kVariable) {
            degree[u(j)] = std::min(degree[u(j)], remaining - 1);
        }
    }
    eliminate(n, N, status, adj, nvar, evars, elemw, degree, remaining, order);
    for (std::int64_t j = 0; j < n; ++j) {
        if (status[u(j)] == kDense) {
            order.push_back(static_cast<std::int32_t>(j));
        }
    }
    return order;
}

} // namespace pyst::sparse
