// SPDX-License-Identifier: MIT
/**
 * @file
 * Pattern alignment and gathering for element-wise operations (docs/design/sparse.md section 3).
 */

#include "sparse/arith.hpp"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <vector>

#include "array/iterate.hpp"
#include "base/error.hpp"
#include "base/thread_pool.hpp"

namespace pyst::sparse {

namespace {

template <class F>
void each_line(std::int64_t lines, std::int64_t nnz, F f) {
    if (lines == 0) {
        return;
    }
    std::int64_t work = nnz + lines;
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

/** Copy the item-byte value at source position s to destination position d, or zero it. */
inline void put(char* dst, std::int64_t d, const char* src, std::int64_t s, std::int64_t item) {
    if (s < 0) {
        std::memset(dst + d * item, 0, static_cast<std::size_t>(item));
    } else {
        std::memcpy(dst + d * item, src + s * item, static_cast<std::size_t>(item));
    }
}

} // namespace

SparseMatrix with_values(const SparseMatrix& a, const NDArray& values) {
    return {a.rows, a.cols, a.csr, values, a.indices, a.indptr};
}

void align(const SparseMatrix& a, const SparseMatrix& b, bool intersect, SparseMatrix& pattern,
           NDArray& va, NDArray& vb) {
    std::int64_t lines = a.major();
    const std::int64_t* pa = a.ptr();
    const std::int64_t* pb = b.ptr();
    const std::int32_t* ia = a.idx();
    const std::int32_t* ib = b.idx();
    // Pass 1: the size of each merged line; pass 2: the merged indices and both value arrays.
    std::vector<std::int64_t> count(static_cast<std::size_t>(lines + 1), 0);
    auto merge = [&](std::int64_t i, auto emit) {
        std::int64_t s = pa[i], t = pb[i];
        while (s < pa[i + 1] || t < pb[i + 1]) {
            std::int32_t x = s < pa[i + 1] ? ia[s] : INT32_MAX;
            std::int32_t y = t < pb[i + 1] ? ib[t] : INT32_MAX;
            if (x == y) {
                emit(x, s++, t++);
            } else if (x < y) {
                if (!intersect) {
                    emit(x, s, std::int64_t{-1});
                }
                ++s;
            } else {
                if (!intersect) {
                    emit(y, std::int64_t{-1}, t);
                }
                ++t;
            }
        }
    };
    std::int64_t work = a.nnz() + b.nnz();
    each_line(lines, work, [&](std::int64_t i) {
        std::int64_t c = 0;
        merge(i, [&](std::int32_t, std::int64_t, std::int64_t) { ++c; });
        count[static_cast<std::size_t>(i + 1)] = c;
    });
    std::partial_sum(count.begin(), count.end(), count.begin());
    std::int64_t nnz = count.back();
    pattern.rows = a.rows;
    pattern.cols = a.cols;
    pattern.csr = a.csr;
    pattern.indices = NDArray::allocate(DType::Int32, {nnz});
    pattern.indptr = NDArray::allocate(DType::Int64, {lines + 1});
    std::copy(count.begin(), count.end(), reinterpret_cast<std::int64_t*>(pattern.indptr.data()));
    va = NDArray::allocate(a.dtype(), {nnz});
    vb = NDArray::allocate(b.dtype(), {nnz});
    pattern.data = va;
    auto* idx = reinterpret_cast<std::int32_t*>(pattern.indices.data());
    std::int64_t item_a = va.itemsize();
    std::int64_t item_b = vb.itemsize();
    const char* da = a.data.data();
    const char* db = b.data.data();
    char* oa = va.data();
    char* ob = vb.data();
    each_line(lines, work, [&](std::int64_t i) {
        std::int64_t q = count[static_cast<std::size_t>(i)];
        merge(i, [&](std::int32_t j, std::int64_t s, std::int64_t t) {
            idx[q] = j;
            put(oa, q, da, s, item_a);
            put(ob, q, db, t, item_b);
            ++q;
        });
    });
}

NDArray gather(const SparseMatrix& a, const NDArray& x, const char* function) {
    if (x.ndim() > 2) {
        throw ValueError(std::string(function) + ": the dense operand has " +
                         std::to_string(x.ndim()) +
                         " dimensions, but a sparse matrix broadcasts with at most two; pass a "
                         "one- or two-dimensional array");
    }
    // Strides of x broadcast to (rows, cols).
    Shape shape = x.shape();
    Shape strides = x.strides();
    while (shape.size() < 2) {
        shape.insert(shape.begin(), 1);
        strides.insert(strides.begin(), 0);
    }
    std::int64_t want[2] = {a.rows, a.cols};
    std::int64_t step[2];
    for (int d = 0; d < 2; ++d) {
        if (shape[static_cast<std::size_t>(d)] == want[d]) {
            step[d] = strides[static_cast<std::size_t>(d)];
        } else if (shape[static_cast<std::size_t>(d)] == 1) {
            step[d] = 0;
        } else {
            throw ValueError(std::string(function) + ": the dense operand of shape (" +
                             std::to_string(shape[0]) + ", " + std::to_string(shape[1]) +
                             ") does not broadcast to (" + std::to_string(a.rows) + ", " +
                             std::to_string(a.cols) + "); pass an array whose extents are 1 or " +
                             "those of the matrix");
        }
    }
    NDArray out = NDArray::allocate(x.dtype(), {a.nnz()});
    std::int64_t item = x.itemsize();
    const char* src = x.data();
    char* dst = out.data();
    const std::int64_t* p = a.ptr();
    const std::int32_t* ix = a.idx();
    std::int64_t major_step = a.csr ? step[0] : step[1];
    std::int64_t minor_step = a.csr ? step[1] : step[0];
    each_line(a.major(), a.nnz(), [&](std::int64_t i) {
        for (std::int64_t t = p[i]; t < p[i + 1]; ++t) {
            std::memcpy(dst + t * item, src + i * major_step + ix[t] * minor_step,
                        static_cast<std::size_t>(item));
        }
    });
    return out;
}

bool all_zero(const NDArray& x) {
    NDArray c = x.c_contiguous() ? x : x.copy();
    return visit_numeric(c.dtype(), [&]<class T>() {
        const T* v = reinterpret_cast<const T*>(c.data());
        for (std::int64_t i = 0; i < c.size(); ++i) {
            if (!(v[i] == T(0))) {
                return false;
            }
        }
        return true;
    });
}

} // namespace pyst::sparse
