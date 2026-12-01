// SPDX-License-Identifier: MIT
/**
 * @file
 * Products of sparse matrices with dense arrays and with each other (docs/design/sparse.md
 * section 6).
 */

#include "sparse/product.hpp"

#include <algorithm>
#include <bit>
#include <complex>
#include <cstddef>
#include <cstring>
#include <memory>
#include <numeric>
#include <vector>

#include "array/cast.hpp"
#include "array/iterate.hpp"
#include "array/matmul.hpp"
#include "base/error.hpp"
#include "base/thread_pool.hpp"
#include "base/workspace.hpp"
#include "linalg/csr.hpp"

namespace pyst::sparse {

namespace {

using linalg::detail::madd;

/** The dtype of the dense product of dtypes a and b. */
DType product_dtype(DType a, DType b) {
    return matmul(NDArray::allocate(a, {1, 1}, true), NDArray::allocate(b, {1, 1}, true)).dtype();
}

/** The accumulation dtype for result dtype r. */
DType compute_dtype(DType r) {
    switch (r) {
    case DType::Float32:
    case DType::Float64:
        return DType::Float64;
    case DType::Complex64:
    case DType::Complex128:
        return DType::Complex128;
    default:
        return DType::Int64;
    }
}

NDArray as_dtype(const NDArray& x, DType d) {
    if (x.dtype() == d && x.c_contiguous()) {
        return x;
    }
    WarningFlags ignored;
    NDArray c = x.c_contiguous() ? x : x.copy();
    return c.dtype() == d ? c : cast(c, d, ignored);
}

/** a + b, wrapping for the integer accumulator. */
template <class C>
inline C add(C a, C b) {
    if constexpr (std::is_same_v<C, std::int64_t>) {
        return static_cast<std::int64_t>(static_cast<std::uint64_t>(a) +
                                         static_cast<std::uint64_t>(b));
    } else {
        return a + b;
    }
}

/** y (m x k) = a x for CSR a with values v and dense x (n x k), all in type C. */
template <class C>
void csr_times(const SparseMatrix& a, const C* v, const C* x, std::int64_t k, C* y) {
    const std::int64_t* p = a.ptr();
    const std::int32_t* ix = a.idx();
    if (k == 1) {
        linalg::detail::csr_matvec(a.rows, p, ix, v, x, y);
        return;
    }
    parallel_lines(a.rows, a.nnz() * k, [&](std::int64_t i) {
        C* out = y + i * k;
        std::int64_t c0 = 0;
        if constexpr (std::is_same_v<C, double>) {
            // Columns in chunks of 16 or 8 held in registers over the row's entries: the same
            // sums in the same order.
            auto chunk = [&]<int W>() {
                C acc[W] = {};
                for (std::int64_t t = p[i]; t < p[i + 1]; ++t) {
                    const C* row = x + static_cast<std::int64_t>(ix[t]) * k + c0;
                    C w = v[t];
                    for (int c = 0; c < W; ++c) {
                        acc[c] = madd(acc[c], w, row[c]);
                    }
                }
                for (int c = 0; c < W; ++c) {
                    out[c0 + c] = acc[c];
                }
                c0 += W;
            };
            while (c0 + 16 <= k) {
                chunk.template operator()<16>();
            }
            if (c0 + 8 <= k) {
                chunk.template operator()<8>();
            }
        }
        if (c0 == k) {
            return;
        }
        std::fill(out + c0, out + k, C{});
        for (std::int64_t t = p[i]; t < p[i + 1]; ++t) {
            const C* row = x + static_cast<std::int64_t>(ix[t]) * k;
            C w = v[t];
            for (std::int64_t c = c0; c < k; ++c) {
                out[c] = madd(out[c], w, row[c]);
            }
        }
    });
}

/** y = a x for CSC a: per-block buffers added in block order. */
template <class C>
void csc_times(const SparseMatrix& a, const C* v, const C* x, std::int64_t k, C* y) {
    const std::int64_t* p = a.ptr();
    const std::int32_t* ix = a.idx();
    std::int64_t size = a.rows * k;
    std::vector<std::int64_t> bounds = scatter_blocks(p, a.cols, size);
    std::int64_t blocks = static_cast<std::int64_t>(bounds.size()) - 1;
    if (blocks == 0) {
        std::fill(y, y + size, C{});
        return;
    }
    // Each block clears its own buffer in parallel; the buffers of several blocks live in a
    // per-thread workspace reused from call to call, since a fresh allocation of large ones
    // costs page faults. A single block accumulates into y itself: its sums start from +0.0,
    // as y's would.
    auto storage = workspace<C, kSparseSlots + 3>(blocks > 1 ? blocks * size : 0);
    C* buf = blocks > 1 ? static_cast<C*>(storage) : y;
    parallel_for(blocks, [&](std::int64_t b) {
        C* r = buf + b * size;
        std::fill(r, r + size, C{});
        std::int64_t first = bounds[static_cast<std::size_t>(b)];
        std::int64_t last = bounds[static_cast<std::size_t>(b + 1)];
        if (k == 1) {
            for (std::int64_t j = first; j < last; ++j) {
                C xj = x[j];
                for (std::int64_t t = p[j]; t < p[j + 1]; ++t) {
                    r[ix[t]] = madd(r[ix[t]], v[t], xj);
                }
            }
            return;
        }
        for (std::int64_t j = first; j < last; ++j) {
            const C* xj = x + j * k;
            for (std::int64_t t = p[j]; t < p[j + 1]; ++t) {
                C* out = r + static_cast<std::int64_t>(ix[t]) * k;
                for (std::int64_t c = 0; c < k; ++c) {
                    out[c] = madd(out[c], v[t], xj[c]);
                }
            }
        }
    });
    if (blocks <= 1) {
        return;
    }
    parallel_lines(size, size * blocks, [&](std::int64_t e) {
        C s{};
        for (std::int64_t b = 0; b < blocks; ++b) {
            s = add(s, buf[b * size + e]);
        }
        y[e] = s;
    });
}

} // namespace

NDArray times_dense(const SparseMatrix& a, const NDArray& x) {
    if (x.ndim() != 1 && x.ndim() != 2) {
        throw ValueError(
            "__matmul__: a sparse matrix multiplies one- or two-dimensional arrays, got " +
            std::to_string(x.ndim()) + " dimensions; multiply each matrix of a stack separately");
    }
    if (x.shape()[0] != a.cols) {
        throw ValueError("__matmul__: shapes (" + std::to_string(a.rows) + ", " +
                         std::to_string(a.cols) + ") and (" + std::to_string(x.shape()[0]) +
                         (x.ndim() == 2 ? ", " + std::to_string(x.shape()[1]) : std::string(",")) +
                         ") do not match; the operand needs " + std::to_string(a.cols) +
                         " rows, one per column of the matrix");
    }
    if (x.dtype() == DType::String) {
        throw TypeError("__matmul__: not defined for strings; convert numbers stored as text with "
                        "astype(pyst.float64)");
    }
    std::int64_t k = x.ndim() == 2 ? x.shape()[1] : 1;
    DType result = product_dtype(a.dtype(), x.dtype());
    DType compute = compute_dtype(result);
    NDArray v = as_dtype(a.data, compute);
    NDArray xc = as_dtype(x, compute);
    Shape shape = x.ndim() == 2 ? Shape{a.rows, k} : Shape{a.rows};
    NDArray y = NDArray::allocate(compute, shape);
    SparseMatrix m = a;
    // Buffers of the scatter path above 512 MiB: convert to CSR instead.
    std::int64_t limit = std::int64_t{512} << 20;
    std::int64_t est =
        (a.nnz() / std::max<std::int64_t>(std::int64_t{1} << 18, 4 * a.rows * k) + 1) * a.rows * k *
        info(compute).itemsize;
    if (!m.csr && est > limit) {
        m = asformat(m, true);
        v = as_dtype(m.data, compute);
    }
    auto run = [&]<class C>() {
        const C* vv = reinterpret_cast<const C*>(v.data());
        const C* xv = reinterpret_cast<const C*>(xc.data());
        C* yv = reinterpret_cast<C*>(y.data());
        if (m.csr) {
            csr_times<C>(m, vv, xv, k, yv);
        } else {
            csc_times<C>(m, vv, xv, k, yv);
        }
    };
    if (compute == DType::Float64) {
        run.template operator()<double>();
    } else if (compute == DType::Complex128) {
        run.template operator()<std::complex<double>>();
    } else {
        run.template operator()<std::int64_t>();
    }
    if (compute == result) {
        return y;
    }
    WarningFlags ignored;
    return cast(y, result, ignored);
}

NDArray dense_times(const NDArray& x, const SparseMatrix& a) {
    if (x.ndim() != 1 && x.ndim() != 2) {
        throw ValueError(
            "__matmul__: a sparse matrix multiplies one- or two-dimensional arrays, got " +
            std::to_string(x.ndim()) + " dimensions; multiply each matrix of a stack separately");
    }
    if (x.shape().back() != a.rows) {
        throw ValueError("__matmul__: the dense operand's last axis has length " +
                         std::to_string(x.shape().back()) + ", the sparse matrix " +
                         std::to_string(a.rows) + " rows; pass an operand with " +
                         std::to_string(a.rows) + " columns");
    }
    if (x.ndim() == 1) {
        return times_dense(a.transposed(), x);
    }
    // x a = (a^T x^T)^T.
    NDArray r = times_dense(a.transposed(), x.reversed_axes());
    return r.reversed_axes().copy();
}

namespace {

/**
 * The set bits of words[0, count) as ascending positions base + 64 k + bit, written to out, and
 * the words cleared; returns how many. Each word is handled without branches on its contents:
 * four positions are always written (out needs four entries of room past the result) and the
 * rare words with more bits take a loop.
 */
inline std::int64_t take_bits(std::uint64_t* words, const std::int32_t* which, std::int64_t count,
                              std::int32_t* out) {
    std::int64_t q = 0;
    for (std::int64_t k = 0; k < count; ++k) {
        std::int32_t w = which == nullptr ? static_cast<std::int32_t>(k) : which[k];
        std::uint64_t v = words[w];
        words[w] = 0;
        int bits = std::popcount(v);
        std::int32_t base = w * 64;
        for (int u = 0; u < 4; ++u) {
            out[q + u] = base + std::countr_zero(v | (std::uint64_t{1} << 63U));
            v &= v - 1;
        }
        for (int u = 4; u < bits; ++u) {
            out[q + u] = base + std::countr_zero(v);
            v &= v - 1;
        }
        q += bits;
    }
    return q;
}

/**
 * The columns of one row of a product as a two-level bitmap: bit j of `low` marks column j,
 * bit w of `high` marks word w of `low` as nonempty. Marking has no branches, and the marked
 * columns come out in ascending order by scanning only the nonempty words.
 */
struct ColumnSet {
    std::vector<std::uint64_t> low;
    std::vector<std::uint64_t> high;
    std::vector<std::int32_t> words; // nonempty words of low, ascending
    std::vector<std::int32_t> columns;
    std::int64_t high_words = 0; // the words of high in use for the current width

    /** Room for columns 0 .. n - 1; the set is empty between rows, whatever n was before. */
    void reserve(std::int64_t n) {
        auto nl = static_cast<std::size_t>((n + 63) / 64);
        if (low.size() < nl) {
            low.assign(nl, 0);
            high.assign((nl + 63) / 64, 0);
            words.resize(nl + 4);
        }
        high_words = static_cast<std::int64_t>((nl + 63) / 64);
    }

    void mark(std::int32_t j) {
        auto w = static_cast<std::uint32_t>(j) >> 6U;
        low[w] |= std::uint64_t{1} << (static_cast<std::uint32_t>(j) & 63U);
        high[w >> 6U] |= std::uint64_t{1} << (w & 63U);
    }

    /** The nonempty words of low into `words` (clearing high); returns their number. */
    std::int64_t nonempty() { return take_bits(high.data(), nullptr, high_words, words.data()); }

    /** The marked columns in ascending order (into `columns`), clearing the set. */
    std::int64_t take(std::int64_t at_most) {
        std::int64_t nw = nonempty();
        if (static_cast<std::int64_t>(columns.size()) < at_most + 4) {
            columns.resize(static_cast<std::size_t>(at_most + 4));
        }
        return take_bits(low.data(), words.data(), nw, columns.data());
    }
};

} // namespace

SparseMatrix times_sparse(const SparseMatrix& a_in, const SparseMatrix& b_in) {
    if (a_in.cols != b_in.rows) {
        throw ValueError("__matmul__: shapes (" + std::to_string(a_in.rows) + ", " +
                         std::to_string(a_in.cols) + ") and (" + std::to_string(b_in.rows) + ", " +
                         std::to_string(b_in.cols) +
                         ") do not match; the columns of the first must equal the rows of the "
                         "second");
    }
    if (!a_in.csr) {
        // (a b)^T = b^T a^T, a CSR product when a is CSC and b is CSC.
        SparseMatrix b = b_in.csr ? asformat(b_in, false) : b_in;
        return times_sparse(b.transposed(), a_in.transposed()).transposed();
    }
    SparseMatrix a = a_in;
    SparseMatrix b = b_in.csr ? b_in : asformat(b_in, true);
    DType result = product_dtype(a.dtype(), b.dtype());
    DType compute = compute_dtype(result);
    NDArray va = as_dtype(a.data, compute);
    NDArray vb = as_dtype(b.data, compute);
    std::int64_t m = a.rows, n = b.cols;
    const std::int64_t* pa = a.ptr();
    const std::int32_t* ia = a.idx();
    const std::int64_t* pb = b.ptr();
    const std::int32_t* ib = b.idx();
    // Rows in blocks of about kBlockElements products (the split depends on the matrices
    // only). Each block forms its rows into its own buffers in one pass, then the blocks are
    // copied into place; every row is computed on its own, so the bits do not depend on the
    // split or the thread count.
    // The rows of b that a's entries name lie anywhere in b: both passes fetch them ahead, the
    // row pointers kAhead entries of a ahead and the row's indices and values kAhead / 2 ahead
    // (whose pointers have arrived by then).
    constexpr std::int64_t kAhead = 16;
    const std::int64_t a_nnz = pa[m];
    std::vector<std::int64_t> starts{0};
    std::vector<std::int64_t> block_work;
    std::int64_t work = 0, here = 0;
    for (std::int64_t i = 0; i < m; ++i) {
        for (std::int64_t s = pa[i]; s < pa[i + 1]; ++s) {
            if (s + kAhead < a_nnz) {
                __builtin_prefetch(pb + ia[s + kAhead]);
            }
            here += pb[ia[s] + 1] - pb[ia[s]];
        }
        here += 1;
        if (here >= kBlockElements) {
            starts.push_back(i + 1);
            block_work.push_back(here);
            work += here;
            here = 0;
        }
    }
    work += here;
    if (starts.back() != m) {
        starts.push_back(m);
        block_work.push_back(here);
    }
    auto blocks = static_cast<std::int64_t>(starts.size()) - 1;
    std::vector<std::int64_t> counts(static_cast<std::size_t>(m + 1), 0);
    SparseMatrix out;
    auto numeric = [&]<class C>() {
        const C* x = reinterpret_cast<const C*>(va.data());
        const C* y = reinterpret_cast<const C*>(vb.data());
        // Each block's rows, in buffers sized by its products (a row has at most as many
        // entries as products), written without being cleared first.
        std::vector<std::unique_ptr<std::int32_t[]>> block_index(static_cast<std::size_t>(blocks));
        std::vector<std::unique_ptr<C[]>> block_value(static_cast<std::size_t>(blocks));
        auto form = [&](std::int64_t blk) {
            // A dense accumulator that is zero outside the row being formed (entries are
            // cleared as they are read out, and the workspace grows with zeros), and the row's
            // columns as a bitmap, which stays a thread_local of its own: it is a structure of
            // several buffers, not one workspace.
            auto acc = workspace<C, kSparseSlots + 1>(n);
            thread_local ColumnSet set;
            set.reserve(n);
            C* sum = acc.data();
            auto room = static_cast<std::size_t>(block_work[static_cast<std::size_t>(blk)]);
            block_index[static_cast<std::size_t>(blk)] =
                std::make_unique_for_overwrite<std::int32_t[]>(room);
            block_value[static_cast<std::size_t>(blk)] = std::make_unique_for_overwrite<C[]>(room);
            std::int32_t* bi = block_index[static_cast<std::size_t>(blk)].get();
            C* bv = block_value[static_cast<std::size_t>(blk)].get();
            std::int64_t q = 0;
            for (std::int64_t i = starts[static_cast<std::size_t>(blk)];
                 i < starts[static_cast<std::size_t>(blk) + 1]; ++i) {
                std::int64_t products = 0;
                for (std::int64_t s = pa[i]; s < pa[i + 1]; ++s) {
                    if (s + kAhead < a_nnz) {
                        __builtin_prefetch(pb + ia[s + kAhead]);
                        std::int64_t next = pb[ia[s + kAhead / 2]];
                        __builtin_prefetch(ib + next);
                        __builtin_prefetch(y + next);
                    }
                    std::int64_t r = ia[s];
                    C w = x[s];
                    products += pb[r + 1] - pb[r];
                    for (std::int64_t t = pb[r]; t < pb[r + 1]; ++t) {
                        std::int32_t j = ib[t];
                        set.mark(j);
                        sum[j] = madd(sum[j], w, y[t]);
                    }
                }
                std::int64_t c = set.take(std::min(products, n));
                const std::int32_t* cols = set.columns.data();
                for (std::int64_t k = 0; k < c; ++k) {
                    std::int32_t j = cols[k];
                    bi[q + k] = j;
                    bv[q + k] = sum[j];
                    sum[j] = C{};
                }
                q += c;
                counts[static_cast<std::size_t>(i + 1)] = c;
            }
        };
        if (work < kSerialElements) {
            for (std::int64_t blk = 0; blk < blocks; ++blk) {
                form(blk);
            }
        } else {
            parallel_for(blocks, form);
        }
        std::partial_sum(counts.begin(), counts.end(), counts.begin());
        out = allocate(m, n, true, compute, counts.back());
        std::copy(counts.begin(), counts.end(), reinterpret_cast<std::int64_t*>(out.indptr.data()));
        C* o = reinterpret_cast<C*>(out.data.data());
        auto* oi = reinterpret_cast<std::int32_t*>(out.indices.data());
        auto place = [&](std::int64_t blk) {
            std::int64_t q =
                counts[static_cast<std::size_t>(starts[static_cast<std::size_t>(blk)])];
            std::int64_t len =
                counts[static_cast<std::size_t>(starts[static_cast<std::size_t>(blk) + 1])] - q;
            const std::int32_t* bi = block_index[static_cast<std::size_t>(blk)].get();
            const C* bv = block_value[static_cast<std::size_t>(blk)].get();
            std::copy(bi, bi + len, oi + q);
            std::copy(bv, bv + len, o + q);
        };
        if (work < kSerialElements) {
            for (std::int64_t blk = 0; blk < blocks; ++blk) {
                place(blk);
            }
        } else {
            parallel_for(blocks, place);
        }
    };
    if (compute == DType::Float64) {
        numeric.template operator()<double>();
    } else if (compute == DType::Complex128) {
        numeric.template operator()<std::complex<double>>();
    } else {
        numeric.template operator()<std::int64_t>();
    }
    if (compute != result) {
        WarningFlags ignored;
        out.data = cast(out.data, result, ignored);
    }
    return out;
}

} // namespace pyst::sparse
