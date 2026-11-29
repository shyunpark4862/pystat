// SPDX-License-Identifier: MIT
/**
 * @file
 * Storage, conversion and construction of sparse matrices (docs/design/sparse.md sections 1
 * and 2).
 */

#include "sparse/matrix.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>

#include "array/cast.hpp"
#include "array/iterate.hpp"
#include "base/error.hpp"
#include "base/thread_pool.hpp"
#include "random/sample.hpp"

namespace pyst::sparse {

namespace {

/** Run f(line) for every major line, in parallel blocks of about kBlockElements stored values
 * plus lines; each line is handled by one thread, so results do not depend on the split. */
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
    std::int64_t blocks = (lines + per - 1) / per;
    parallel_for(blocks, [&](std::int64_t b) {
        for (std::int64_t i = b * per; i < std::min(lines, (b + 1) * per); ++i) {
            f(i);
        }
    });
}

/** A one-dimensional integer array as contiguous int64. */
NDArray int64_array(const NDArray& x, const char* function, const char* name) {
    if (x.ndim() != 1) {
        throw ValueError(std::string(function) + ": '" + name + "' must be one-dimensional, got " +
                         std::to_string(x.ndim()) + " dimensions; pass a flat array of shape (k,)");
    }
    char kind = info(x.dtype()).kind;
    if (kind != 'i' && kind != 'u') {
        throw TypeError(std::string(function) + ": '" + name + "' must be an integer array, got " +
                        std::string(info(x.dtype()).name) + "; convert with " + name +
                        ".astype(pyst.int64)");
    }
    WarningFlags ignored;
    return x.dtype() == DType::Int64 && x.c_contiguous() ? x : cast(x, DType::Int64, ignored);
}

template <class T>
T* as(const NDArray& a) {
    return reinterpret_cast<T*>(a.data());
}

} // namespace

void check_shape(std::int64_t rows, std::int64_t cols, const char* function) {
    if (rows < 0 || cols < 0) {
        throw ValueError(std::string(function) + ": the shape must not be negative, got (" +
                         std::to_string(rows) + ", " + std::to_string(cols) +
                         "); pass non-negative extents");
    }
    if (rows > kMaxExtent || cols > kMaxExtent) {
        throw ValueError(std::string(function) +
                         ": sparse matrices have fewer than 2^31 rows and columns; split the "
                         "problem into smaller matrices");
    }
}

bool parse_format(const std::string& format, const char* function) {
    if (format == "csr") {
        return true;
    }
    if (format == "csc") {
        return false;
    }
    throw ValueError(std::string(function) + ": format must be \"csr\" or \"csc\", got \"" +
                     format + "\"; pass one of these");
}

SparseMatrix allocate(std::int64_t rows, std::int64_t cols, bool csr, DType d, std::int64_t nnz) {
    SparseMatrix a;
    a.rows = rows;
    a.cols = cols;
    a.csr = csr;
    a.data = NDArray::allocate(d, {nnz});
    a.indices = NDArray::allocate(DType::Int32, {nnz});
    a.indptr = NDArray::allocate(DType::Int64, {a.major() + 1}, true);
    return a;
}

std::vector<std::int64_t> scatter_blocks(const std::int64_t* indptr, std::int64_t lines,
                                         std::int64_t width) {
    std::int64_t per = std::max<std::int64_t>(std::int64_t{1} << 18, 4 * width);
    std::vector<std::int64_t> bounds{0};
    for (std::int64_t i = 0; i < lines; ++i) {
        if (indptr[i + 1] - indptr[bounds.back()] >= per) {
            bounds.push_back(i + 1);
        }
    }
    if (bounds.back() != lines) {
        bounds.push_back(lines);
    }
    return bounds;
}

SparseMatrix copy(const SparseMatrix& a) {
    return {a.rows, a.cols, a.csr, a.data.copy(), a.indices.copy(), a.indptr.copy()};
}

SparseMatrix astype(const SparseMatrix& a, DType d, WarningFlags& flags) {
    return {a.rows, a.cols, a.csr, cast(a.data, d, flags), a.indices.copy(), a.indptr.copy()};
}

SparseMatrix asformat(const SparseMatrix& a, bool csr) {
    if (a.csr == csr) {
        return copy(a);
    }
    // Line j of the result collects, in increasing order of the old major index, the entries
    // whose old minor index is j: a stable counting sort. The canonical result is unique, so the
    // parallel version (blocks of old lines: counts per block, offsets in block order, scatter)
    // gives the same bits for any split.
    std::int64_t nnz = a.nnz();
    SparseMatrix out = allocate(a.rows, a.cols, csr, a.dtype(), nnz);
    std::int64_t lines = out.major();
    std::int64_t old_lines = a.major();
    auto* ptr = as<std::int64_t>(out.indptr);
    const std::int32_t* old_idx = a.idx();
    const std::int64_t* old_ptr = a.ptr();
    auto* idx = as<std::int32_t>(out.indices);
    std::int64_t item = a.data.itemsize();
    const char* src = a.data.data();
    char* dst = out.data.data();
    // Blocks of old lines: enough work each, count arrays (blocks x lines) no larger than the
    // indices, and no more blocks than threads, since every split gives the same result and
    // each block adds a pass over its count array.
    std::int64_t blocks = 1;
    if (nnz + old_lines >= kSerialElements) {
        blocks = std::clamp<std::int64_t>(
            std::min({nnz / kBlockElements, nnz / std::max<std::int64_t>(lines, 1),
                      static_cast<std::int64_t>(num_threads())}),
            1, 64);
    }
    std::vector<std::int64_t> bounds(static_cast<std::size_t>(blocks + 1));
    for (std::int64_t b = 0; b <= blocks; ++b) {
        // Split by stored values: the first line whose start reaches b / blocks of nnz.
        std::int64_t target = nnz / blocks * b;
        bounds[static_cast<std::size_t>(b)] =
            b == blocks ? old_lines
                        : std::lower_bound(old_ptr, old_ptr + old_lines, target) - old_ptr;
    }
    bounds[0] = 0;
    std::vector<std::int64_t> count(static_cast<std::size_t>(blocks * lines), 0);
    auto range = [&](std::int64_t b, auto&& body) {
        std::int64_t lo = bounds[static_cast<std::size_t>(b)];
        std::int64_t hi = bounds[static_cast<std::size_t>(b + 1)];
        for (std::int64_t i = lo; i < hi; ++i) {
            for (std::int64_t t = old_ptr[i]; t < old_ptr[i + 1]; ++t) {
                body(i, t);
            }
        }
    };
    auto run = [&](auto&& per_block) {
        if (blocks == 1) {
            per_block(0);
        } else {
            parallel_for(blocks, per_block);
        }
    };
    run([&](std::int64_t b) {
        std::int64_t* c = count.data() + b * lines;
        range(b, [&](std::int64_t, std::int64_t t) { ++c[old_idx[t]]; });
    });
    // ptr: totals per new line, then the prefix sum; each block's offset within a line follows
    // the blocks before it.
    ptr[0] = 0;
    for (std::int64_t j = 0; j < lines; ++j) {
        std::int64_t base = ptr[j];
        for (std::int64_t b = 0; b < blocks; ++b) {
            std::int64_t& c = count[static_cast<std::size_t>(b * lines + j)];
            std::int64_t k = c;
            c = base;
            base += k;
        }
        ptr[j + 1] = base;
    }
    // The value copy with the item size known at compile time for the common sizes.
    auto scatter = [&]<std::size_t N>() {
        run([&](std::int64_t b) {
            std::int64_t* next = count.data() + b * lines;
            range(b, [&](std::int64_t i, std::int64_t t) {
                std::int64_t p = next[old_idx[t]]++;
                idx[p] = static_cast<std::int32_t>(i);
                if constexpr (N > 0) {
                    std::memcpy(dst + p * static_cast<std::int64_t>(N),
                                src + t * static_cast<std::int64_t>(N), N);
                } else {
                    std::memcpy(dst + p * item, src + t * item, static_cast<std::size_t>(item));
                }
            });
        });
    };
    switch (item) {
    case 1:
        scatter.template operator()<1>();
        break;
    case 4:
        scatter.template operator()<4>();
        break;
    case 8:
        scatter.template operator()<8>();
        break;
    case 16:
        scatter.template operator()<16>();
        break;
    default:
        scatter.template operator()<0>();
    }
    return out;
}

SparseMatrix from_coordinates(const NDArray& rows_in, const NDArray& cols_in,
                              const NDArray& values_in, std::int64_t m, std::int64_t n, bool csr) {
    const char* function = "from_coordinates";
    check_shape(m, n, function);
    NDArray rows = int64_array(rows_in, function, "rows");
    NDArray cols = int64_array(cols_in, function, "cols");
    std::int64_t k = rows.size();
    if (cols.size() != k) {
        throw ValueError(std::string(function) + ": rows and cols have different lengths (" +
                         std::to_string(k) + " and " + std::to_string(cols.size()) +
                         "); pass one row and one column index per stored value");
    }
    if (values_in.ndim() != 1 || (values_in.size() != k && values_in.size() != 1)) {
        throw ValueError(std::string(function) +
                         ": values must be one-dimensional with one value per coordinate; pass "
                         "an array of shape (" +
                         std::to_string(k) + ",) or a single value");
    }
    const std::int64_t* r = as<std::int64_t>(rows);
    const std::int64_t* c = as<std::int64_t>(cols);
    for (std::int64_t t = 0; t < k; ++t) {
        if (r[t] < 0 || r[t] >= m || c[t] < 0 || c[t] >= n) {
            throw ValueError(std::string(function) + ": coordinate " + std::to_string(t) + " (" +
                             std::to_string(r[t]) + ", " + std::to_string(c[t]) +
                             ") is outside the shape (" + std::to_string(m) + ", " +
                             std::to_string(n) + "); pass a larger shape or drop the coordinate");
        }
    }
    const std::int64_t* major = csr ? r : c;
    const std::int64_t* minor = csr ? c : r;
    std::int64_t lines = csr ? m : n;
    // Bucket the entries by major line (a stable counting sort), then sort each line by
    // (minor, input position) in parallel: entries ordered by (major, minor), duplicates in input
    // order.
    std::vector<std::int64_t> start(static_cast<std::size_t>(lines + 1), 0);
    for (std::int64_t t = 0; t < k; ++t) {
        ++start[static_cast<std::size_t>(major[t] + 1)];
    }
    std::partial_sum(start.begin(), start.end(), start.begin());
    struct Entry {
        std::int64_t minor;
        std::int64_t pos;
    };
    std::vector<Entry> entries(static_cast<std::size_t>(k));
    {
        std::vector<std::int64_t> next(start.begin(), start.end() - 1);
        for (std::int64_t t = 0; t < k; ++t) {
            entries[static_cast<std::size_t>(next[static_cast<std::size_t>(major[t])]++)] = {
                minor[t], t};
        }
    }
    std::vector<std::int64_t> distinct(static_cast<std::size_t>(lines + 1), 0);
    each_line(lines, k, [&](std::int64_t i) {
        auto first = entries.begin() + start[static_cast<std::size_t>(i)];
        auto last = entries.begin() + start[static_cast<std::size_t>(i + 1)];
        std::sort(first, last, [](const Entry& x, const Entry& y) {
            return x.minor < y.minor || (x.minor == y.minor && x.pos < y.pos);
        });
        std::int64_t count = 0;
        for (auto it = first; it != last; ++it) {
            count += it == first || it->minor != (it - 1)->minor ? 1 : 0;
        }
        distinct[static_cast<std::size_t>(i + 1)] = count;
    });
    std::partial_sum(distinct.begin(), distinct.end(), distinct.begin());
    NDArray values = values_in.c_contiguous() ? values_in : values_in.copy();
    bool single = values.size() == 1 && k != 1;
    return visit_numeric(values.dtype(), [&]<class T>() {
        const T* v = as<T>(values);
        SparseMatrix out = allocate(m, n, csr, values.dtype(), distinct.back());
        std::copy(distinct.begin(), distinct.end(), as<std::int64_t>(out.indptr));
        T* data = as<T>(out.data);
        auto* idx = as<std::int32_t>(out.indices);
        each_line(lines, k, [&](std::int64_t i) {
            std::int64_t q = distinct[static_cast<std::size_t>(i)] - 1;
            std::int64_t from = start[static_cast<std::size_t>(i)];
            for (std::int64_t t = from; t < start[static_cast<std::size_t>(i + 1)]; ++t) {
                const Entry& e = entries[static_cast<std::size_t>(t)];
                T value = v[single ? 0 : e.pos];
                if (t > from && e.minor == entries[static_cast<std::size_t>(t - 1)].minor) {
                    if constexpr (std::is_same_v<T, bool>) {
                        data[q] = data[q] || value;
                    } else {
                        data[q] = static_cast<T>(data[q] + value);
                    }
                } else {
                    ++q;
                    data[q] = value;
                    idx[q] = static_cast<std::int32_t>(e.minor);
                }
            }
        });
        return out;
    });
}

SparseMatrix from_components(const NDArray& values, const NDArray& indices_in,
                             const NDArray& indptr_in, std::int64_t m, std::int64_t n, bool csr) {
    const char* function = "from_components";
    check_shape(m, n, function);
    if (values.ndim() != 1) {
        throw ValueError(std::string(function) +
                         ": values must be one-dimensional; pass the stored values as a flat "
                         "array");
    }
    NDArray indices = int64_array(indices_in, function, "indices");
    NDArray indptr = int64_array(indptr_in, function, "indptr");
    std::int64_t lines = csr ? m : n;
    std::int64_t width = csr ? n : m;
    if (indptr.size() != lines + 1) {
        throw ValueError(std::string(function) + ": indptr must have " + std::to_string(lines + 1) +
                         " entries (one more than the " + (csr ? "rows" : "columns") + "), got " +
                         std::to_string(indptr.size()) +
                         "; pass an indptr that matches the shape and format");
    }
    const std::int64_t* p = as<std::int64_t>(indptr);
    const std::int64_t* ix = as<std::int64_t>(indices);
    std::int64_t nnz = values.size();
    if (indices.size() != nnz) {
        throw ValueError(std::string(function) +
                         ": values and indices have different lengths; pass one index per stored "
                         "value");
    }
    if (p[0] != 0 || p[lines] != nnz) {
        throw ValueError(std::string(function) +
                         ": indptr must start at 0 and end at the number of values; pass "
                         "indptr[0] = 0 and indptr[-1] = " +
                         std::to_string(nnz));
    }
    for (std::int64_t i = 0; i < lines; ++i) {
        if (p[i + 1] < p[i]) {
            throw ValueError(std::string(function) + ": indptr must not decrease (at " +
                             std::to_string(i) + "); pass offsets in non-decreasing order");
        }
    }
    for (std::int64_t i = 0; i < lines; ++i) {
        for (std::int64_t t = p[i]; t < p[i + 1]; ++t) {
            if (ix[t] < 0 || ix[t] >= width) {
                throw ValueError(std::string(function) + ": index " + std::to_string(ix[t]) +
                                 " at position " + std::to_string(t) + " is outside 0 .. " +
                                 std::to_string(width - 1) +
                                 "; pass indices within the shape, or a larger shape");
            }
            if (t > p[i] && ix[t] <= ix[t - 1]) {
                throw ValueError(std::string(function) + ": indices of " +
                                 (csr ? "row " : "column ") + std::to_string(i) +
                                 " are not strictly increasing; build the matrix with "
                                 "from_coordinates to sort and sum duplicates");
            }
        }
    }
    SparseMatrix out;
    out.rows = m;
    out.cols = n;
    out.csr = csr;
    out.data = values.c_contiguous() ? values : values.copy();
    WarningFlags ignored;
    // indices and indptr are copied: the checked canonical form must not change when the
    // caller's arrays do.
    out.indices =
        indices.dtype() == DType::Int32 ? indices.copy() : cast(indices, DType::Int32, ignored);
    out.indptr = indptr.copy();
    return out;
}

SparseMatrix from_dense(const NDArray& x_in, bool csr) {
    const char* function = "from_dense";
    if (x_in.ndim() != 2) {
        throw ValueError(std::string(function) + ": x must be two-dimensional, got " +
                         std::to_string(x_in.ndim()) +
                         " dimensions; reshape a vector of n values to (n, 1) or (1, n)");
    }
    std::int64_t m = x_in.shape()[0];
    std::int64_t n = x_in.shape()[1];
    check_shape(m, n, function);
    // Major lines of x as contiguous rows.
    NDArray x = csr ? x_in : x_in.reversed_axes();
    if (!x.c_contiguous()) {
        x = x.copy();
    }
    std::int64_t lines = x.shape()[0];
    std::int64_t width = x.shape()[1];
    return visit_numeric(x.dtype(), [&]<class T>() {
        const T* v = as<T>(x);
        std::vector<std::int64_t> count(static_cast<std::size_t>(lines + 1), 0);
        each_line(lines, lines * width, [&](std::int64_t i) {
            std::int64_t c = 0;
            for (std::int64_t j = 0; j < width; ++j) {
                c += v[i * width + j] != T(0) ? 1 : 0;
            }
            count[static_cast<std::size_t>(i + 1)] = c;
        });
        std::partial_sum(count.begin(), count.end(), count.begin());
        SparseMatrix out = allocate(m, n, csr, x.dtype(), count.back());
        std::copy(count.begin(), count.end(), as<std::int64_t>(out.indptr));
        T* data = as<T>(out.data);
        auto* idx = as<std::int32_t>(out.indices);
        each_line(lines, lines * width, [&](std::int64_t i) {
            std::int64_t q = count[static_cast<std::size_t>(i)];
            for (std::int64_t j = 0; j < width; ++j) {
                T value = v[i * width + j];
                if (value != T(0)) {
                    data[q] = value;
                    idx[q] = static_cast<std::int32_t>(j);
                    ++q;
                }
            }
        });
        return out;
    });
}

NDArray to_dense(const SparseMatrix& a) {
    // Unzeroed memory that the allocator may already have resident, cleared line by line by the
    // threads that fill it: cheaper than fresh zero pages faulted in one by one.
    NDArray out = NDArray::allocate(a.dtype(), {a.rows, a.cols});
    visit_numeric(a.dtype(), [&]<class T>() {
        const T* data = as<T>(a.data);
        T* o = as<T>(out);
        const std::int64_t* p = a.ptr();
        const std::int32_t* ix = a.idx();
        std::int64_t n = a.cols;
        if (a.csr) {
            each_line(a.rows, a.nnz() + a.rows * n, [&](std::int64_t i) {
                std::fill(o + i * n, o + (i + 1) * n, T(0));
                for (std::int64_t t = p[i]; t < p[i + 1]; ++t) {
                    o[i * n + ix[t]] = data[t];
                }
            });
            return;
        }
        each_line(a.rows, a.rows * n,
                  [&](std::int64_t i) { std::fill(o + i * n, o + (i + 1) * n, T(0)); });
        each_line(a.cols, a.nnz(), [&](std::int64_t j) {
            for (std::int64_t t = p[j]; t < p[j + 1]; ++t) {
                o[static_cast<std::int64_t>(ix[t]) * n + j] = data[t];
            }
        });
    });
    return out;
}

void coordinates(const SparseMatrix& a, NDArray& rows, NDArray& cols, NDArray& values) {
    std::int64_t nnz = a.nnz();
    rows = NDArray::allocate(DType::Int64, {nnz});
    cols = NDArray::allocate(DType::Int64, {nnz});
    values = a.data.copy();
    std::int64_t* major = as<std::int64_t>(a.csr ? rows : cols);
    std::int64_t* minor = as<std::int64_t>(a.csr ? cols : rows);
    const std::int64_t* p = a.ptr();
    const std::int32_t* ix = a.idx();
    each_line(a.major(), nnz, [&](std::int64_t i) {
        for (std::int64_t t = p[i]; t < p[i + 1]; ++t) {
            major[t] = i;
            minor[t] = ix[t];
        }
    });
}

SparseMatrix from_diagonals(const NDArray& diagonals_in, const NDArray& offsets_in, std::int64_t m,
                            std::int64_t n, bool csr) {
    const char* function = "from_diagonals";
    check_shape(m, n, function);
    NDArray offsets = int64_array(offsets_in, function, "offsets");
    std::int64_t k = offsets.size();
    NDArray diagonals = diagonals_in;
    if (diagonals.ndim() == 1) {
        diagonals = diagonals.reshaped({1, diagonals.size()});
    }
    if (diagonals.ndim() != 2 || diagonals.shape()[0] != k) {
        throw ValueError(std::string(function) +
                         ": diagonals must have one row per offset; pass an array of shape "
                         "(len(offsets), n), or a 1-D array for one offset");
    }
    if (!diagonals.c_contiguous()) {
        diagonals = diagonals.copy();
    }
    std::int64_t width = diagonals.shape()[1];
    const std::int64_t* off = as<std::int64_t>(offsets);
    // Offsets in increasing order give increasing columns within each row.
    std::vector<std::int64_t> order(static_cast<std::size_t>(k));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](std::int64_t a, std::int64_t b) { return off[a] < off[b]; });
    for (std::int64_t t = 0; t < k; ++t) {
        std::int64_t d = off[order[static_cast<std::size_t>(t)]];
        if (t > 0 && d == off[order[static_cast<std::size_t>(t - 1)]]) {
            throw ValueError(std::string(function) + ": offset " + std::to_string(d) +
                             " is repeated; give each offset once");
        }
        std::int64_t length = d >= 0 ? std::max<std::int64_t>(0, std::min(m, n - d))
                                     : std::max<std::int64_t>(0, std::min(m + d, n));
        if (length > width) {
            throw ValueError(std::string(function) + ": diagonal " + std::to_string(d) + " has " +
                             std::to_string(length) + " entries but its row holds " +
                             std::to_string(width) + "; pass diagonals with at least " +
                             std::to_string(length) + " columns");
        }
    }
    SparseMatrix result = visit_numeric(diagonals.dtype(), [&]<class T>() {
        const T* v = as<T>(diagonals);
        std::vector<std::int64_t> count(static_cast<std::size_t>(m + 1), 0);
        for (std::int64_t i = 0; i < m; ++i) {
            std::int64_t c = 0;
            for (std::int64_t t = 0; t < k; ++t) {
                std::int64_t j = i + off[t];
                c += j >= 0 && j < n ? 1 : 0;
            }
            count[static_cast<std::size_t>(i + 1)] = c;
        }
        std::partial_sum(count.begin(), count.end(), count.begin());
        SparseMatrix out = allocate(m, n, true, diagonals.dtype(), count.back());
        std::copy(count.begin(), count.end(), as<std::int64_t>(out.indptr));
        T* data = as<T>(out.data);
        auto* idx = as<std::int32_t>(out.indices);
        each_line(m, count.back(), [&](std::int64_t i) {
            std::int64_t q = count[static_cast<std::size_t>(i)];
            for (std::int64_t s = 0; s < k; ++s) {
                std::int64_t t = order[static_cast<std::size_t>(s)];
                std::int64_t j = i + off[t];
                if (j >= 0 && j < n) {
                    data[q] = v[t * width + (off[t] >= 0 ? i : j)];
                    idx[q] = static_cast<std::int32_t>(j);
                    ++q;
                }
            }
        });
        return out;
    });
    return csr ? result : asformat(result, false);
}

SparseMatrix random(std::int64_t m, std::int64_t n, double density, DType d, bool csr,
                    const random::Draws& draws) {
    const char* function = "random";
    check_shape(m, n, function);
    if (!(density >= 0 && density <= 1)) {
        throw ValueError(std::string(function) +
                         ": density must be in [0, 1]; pass the fraction of entries to store");
    }
    if (d != DType::Float32 && d != DType::Float64 && d != DType::Complex64 &&
        d != DType::Complex128) {
        throw TypeError(std::string(function) +
                        ": dtype must be a floating or complex dtype; convert a pattern with "
                        "astype");
    }
    std::int64_t total = m * n;
    auto k = static_cast<std::int64_t>(std::nearbyint(density * static_cast<double>(total)));
    k = std::min(k, total);
    std::vector<std::int64_t> pos(static_cast<std::size_t>(k));
    if (k > 0) {
        random::random_order_prefix(draws, total, k, pos.data());
    }
    std::sort(pos.begin(), pos.end());
    SparseMatrix out = allocate(m, n, true, d, k);
    auto* ptr = as<std::int64_t>(out.indptr);
    auto* idx = as<std::int32_t>(out.indices);
    for (std::int64_t t = 0; t < k; ++t) {
        std::int64_t i = pos[static_cast<std::size_t>(t)] / n;
        idx[t] = static_cast<std::int32_t>(pos[static_cast<std::size_t>(t)] - i * n);
        ++ptr[i + 1];
    }
    for (std::int64_t i = 0; i < m; ++i) {
        ptr[i + 1] += ptr[i];
    }
    // Values from stream 2, in row-major order of the positions, so both formats hold the same
    // values at the same positions.
    random::Draws values = draws;
    values.stream = 2;
    bool complex = d == DType::Complex64 || d == DType::Complex128;
    std::int64_t count = complex ? 2 * k : k;
    if (d == DType::Float32 || d == DType::Complex64) {
        random::fill_uniform(values, count, as<float>(out.data));
    } else {
        random::fill_uniform(values, count, as<double>(out.data));
    }
    return csr ? out : asformat(out, false);
}

} // namespace pyst::sparse
