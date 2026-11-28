// SPDX-License-Identifier: MIT
/**
 * @file
 * Products of sparse matrices with dense arrays and with each other (docs/design/sparse.md
 * section 6).
 */

#include "sparse/product.hpp"

#include <algorithm>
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

namespace pyst::sparse {

namespace {

template <class F>
void each_line(std::int64_t lines, std::int64_t work_items, F f) {
    if (lines == 0) {
        return;
    }
    std::int64_t work = work_items + lines;
    if (work < kSerialElements) {
        for (std::int64_t i = 0; i < lines; ++i) {
            f(i);
        }
        return;
    }
    std::int64_t per = std::max<std::int64_t>(1, kBlockElements * lines / work);
    parallel_for((lines + per - 1) / per, [&](std::int64_t b) {
        for (std::int64_t i = b * per; i < std::min(lines, (b + 1) * per); ++i) {
            f(i);
        }
    });
}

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

/** Wrapping arithmetic for the integer accumulator, ordinary arithmetic otherwise. */
template <class C>
inline C madd(C acc, C a, C b) {
    if constexpr (std::is_same_v<C, std::int64_t>) {
        return static_cast<std::int64_t>(static_cast<std::uint64_t>(acc) +
                                         static_cast<std::uint64_t>(a) *
                                             static_cast<std::uint64_t>(b));
    } else {
        return acc + a * b;
    }
}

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
    each_line(a.rows, a.nnz() * k, [&](std::int64_t i) {
        C* out = y + i * k;
        if (k == 1) {
            C s{};
            for (std::int64_t t = p[i]; t < p[i + 1]; ++t) {
                s = madd(s, v[t], x[ix[t]]);
            }
            out[0] = s;
            return;
        }
        std::fill(out, out + k, C{});
        for (std::int64_t t = p[i]; t < p[i + 1]; ++t) {
            const C* row = x + static_cast<std::int64_t>(ix[t]) * k;
            C w = v[t];
            for (std::int64_t c = 0; c < k; ++c) {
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
    // Uninitialized storage, each block clears its own buffer in parallel.
    auto storage = std::make_unique<std::byte[]>(
        static_cast<std::size_t>(std::max<std::int64_t>(blocks, 1) * size) * sizeof(C));
    C* buf = reinterpret_cast<C*>(storage.get());
    parallel_for(blocks, [&](std::int64_t b) {
        C* r = buf + b * size;
        std::fill(r, r + size, C{});
        for (std::int64_t j = bounds[static_cast<std::size_t>(b)];
             j < bounds[static_cast<std::size_t>(b + 1)]; ++j) {
            const C* xj = x + j * k;
            for (std::int64_t t = p[j]; t < p[j + 1]; ++t) {
                C* out = r + static_cast<std::int64_t>(ix[t]) * k;
                for (std::int64_t c = 0; c < k; ++c) {
                    out[c] = madd(out[c], v[t], xj[c]);
                }
            }
        }
    });
    each_line(size, size * blocks, [&](std::int64_t e) {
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
    // Symbolic pass: the number of distinct columns of each result row.
    std::vector<std::int64_t> counts(static_cast<std::size_t>(m + 1), 0);
    std::int64_t work = 0;
    for (std::int64_t i = 0; i < m; ++i) {
        for (std::int64_t s = pa[i]; s < pa[i + 1]; ++s) {
            work += pb[ia[s] + 1] - pb[ia[s]];
        }
    }
    each_line(m, work, [&](std::int64_t i) {
        // A generation number per row and thread marks the columns already counted.
        thread_local std::vector<std::uint64_t> mark;
        thread_local std::uint64_t generation = 0;
        if (static_cast<std::int64_t>(mark.size()) < n) {
            mark.assign(static_cast<std::size_t>(n), 0);
        }
        std::uint64_t g = ++generation;
        std::int64_t c = 0;
        for (std::int64_t s = pa[i]; s < pa[i + 1]; ++s) {
            std::int64_t r = ia[s];
            for (std::int64_t t = pb[r]; t < pb[r + 1]; ++t) {
                auto j = static_cast<std::size_t>(ib[t]);
                if (mark[j] != g) {
                    mark[j] = g;
                    ++c;
                }
            }
        }
        counts[static_cast<std::size_t>(i + 1)] = c;
    });
    std::partial_sum(counts.begin(), counts.end(), counts.begin());
    SparseMatrix out = allocate(m, n, true, compute, counts.back());
    std::copy(counts.begin(), counts.end(), reinterpret_cast<std::int64_t*>(out.indptr.data()));
    auto numeric = [&]<class C>() {
        const C* x = reinterpret_cast<const C*>(va.data());
        const C* y = reinterpret_cast<const C*>(vb.data());
        C* o = reinterpret_cast<C*>(out.data.data());
        auto* oi = reinterpret_cast<std::int32_t*>(out.indices.data());
        each_line(m, work, [&](std::int64_t i) {
            thread_local std::vector<C> acc;
            thread_local std::vector<char> seen;
            thread_local std::vector<std::int32_t> touched;
            if (static_cast<std::int64_t>(acc.size()) < n) {
                acc.assign(static_cast<std::size_t>(n), C{});
                seen.assign(static_cast<std::size_t>(n), 0);
            }
            touched.clear();
            for (std::int64_t s = pa[i]; s < pa[i + 1]; ++s) {
                std::int64_t r = ia[s];
                C w = x[s];
                for (std::int64_t t = pb[r]; t < pb[r + 1]; ++t) {
                    auto j = static_cast<std::size_t>(ib[t]);
                    if (!seen[j]) {
                        seen[j] = 1;
                        acc[j] = C{};
                        touched.push_back(ib[t]);
                    }
                    acc[j] = madd(acc[j], w, y[t]);
                }
            }
            std::sort(touched.begin(), touched.end());
            std::int64_t q = counts[static_cast<std::size_t>(i)];
            for (std::int32_t j : touched) {
                oi[q] = j;
                o[q] = acc[static_cast<std::size_t>(j)];
                seen[static_cast<std::size_t>(j)] = 0;
                ++q;
            }
        });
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
