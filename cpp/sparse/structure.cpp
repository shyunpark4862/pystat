// SPDX-License-Identifier: MIT
/**
 * @file
 * Indexing and structural operations of sparse matrices (docs/design/sparse.md section 5).
 */

#include "sparse/structure.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

#include "array/cast.hpp"
#include "array/elementwise.hpp"
#include "array/iterate.hpp"
#include "base/error.hpp"
#include "base/thread_pool.hpp"
#include "base/workspace.hpp"
#include "linalg/element.hpp"
#include "linalg/linalg.hpp"
#include "sparse/arith.hpp"
#include "sparse/reduce.hpp"

namespace pyst::sparse {

namespace {

/** memcpy in parallel pieces of 1 MiB. */
void copy_bytes(char* dst, const char* src, std::int64_t bytes) {
    constexpr std::int64_t kPiece = std::int64_t{1} << 20;
    if (bytes < 4 * kPiece) {
        std::memcpy(dst, src, static_cast<std::size_t>(bytes));
        return;
    }
    parallel_for((bytes + kPiece - 1) / kPiece, [&](std::int64_t b) {
        std::int64_t lo = b * kPiece;
        std::memcpy(dst + lo, src + lo, static_cast<std::size_t>(std::min(kPiece, bytes - lo)));
    });
}

std::int64_t* ptr_of(SparseMatrix& a) {
    return reinterpret_cast<std::int64_t*>(a.indptr.data());
}

std::int32_t* idx_of(SparseMatrix& a) {
    return reinterpret_cast<std::int32_t*>(a.indices.data());
}

/** Build a matrix from per-line counts, then fill each line with fill(line, first position). */
template <class Fill>
SparseMatrix build(std::int64_t rows, std::int64_t cols, bool csr, DType d,
                   std::vector<std::int64_t>& counts, std::int64_t work, Fill fill) {
    std::int64_t lines = csr ? rows : cols;
    std::partial_sum(counts.begin(), counts.end(), counts.begin());
    SparseMatrix out = allocate(rows, cols, csr, d, counts.back());
    std::copy(counts.begin(), counts.end(), ptr_of(out));
    parallel_lines(lines, work,
                   [&](std::int64_t i) { fill(out, i, counts[static_cast<std::size_t>(i)]); });
    return out;
}

/** The lines of a in the order of `which`. */
SparseMatrix select_major(const SparseMatrix& a, const std::vector<std::int64_t>& which) {
    auto lines = static_cast<std::int64_t>(which.size());
    const std::int64_t* p = a.ptr();
    // The selected lines lie anywhere in a, so both passes fetch the line kAhead places ahead:
    // the count pass its pointers, the copy pass its indices and values.
    constexpr std::int64_t kAhead = 8;
    std::vector<std::int64_t> counts(static_cast<std::size_t>(lines + 1), 0);
    std::vector<std::int64_t> from(static_cast<std::size_t>(lines));
    for (std::int64_t r = 0; r < lines; ++r) {
        if (r + kAhead < lines) {
            __builtin_prefetch(p + which[static_cast<std::size_t>(r + kAhead)]);
        }
        std::int64_t i = which[static_cast<std::size_t>(r)];
        from[static_cast<std::size_t>(r)] = p[i];
        counts[static_cast<std::size_t>(r + 1)] = p[i + 1] - p[i];
    }
    std::partial_sum(counts.begin(), counts.end(), counts.begin());
    std::int64_t rows = a.csr ? lines : a.rows;
    std::int64_t cols = a.csr ? a.cols : lines;
    SparseMatrix out = allocate(rows, cols, a.csr, a.dtype(), counts.back());
    std::copy(counts.begin(), counts.end(), ptr_of(out));
    std::int32_t* oi = idx_of(out);
    with_item_word(a.data.itemsize(), [&]<class V>() {
        const V* src = reinterpret_cast<const V*>(a.data.data());
        const std::int32_t* ix = a.idx();
        V* od = reinterpret_cast<V*>(out.data.data());
        const std::int64_t* start = from.data();
        const std::int64_t* q = counts.data();
        auto block = [&](std::int64_t lo, std::int64_t hi) {
            for (std::int64_t r = lo; r < hi; ++r) {
                if (r + kAhead < hi) {
                    std::int64_t s = start[r + kAhead];
                    __builtin_prefetch(ix + s);
                    __builtin_prefetch(src + s);
                    __builtin_prefetch(src + s + (q[r + kAhead + 1] - q[r + kAhead]) - 1);
                }
                std::int64_t s = start[r], n = q[r + 1] - q[r];
                std::copy(ix + s, ix + s + n, oi + q[r]);
                std::copy(src + s, src + s + n, od + q[r]);
            }
        };
        std::int64_t total = counts.back() + lines;
        if (total < kSerialElements) {
            block(0, lines);
            return;
        }
        std::int64_t per = std::max<std::int64_t>(1, kBlockElements * lines / total);
        parallel_for((lines + per - 1) / per,
                     [&](std::int64_t b) { block(b * per, std::min(lines, (b + 1) * per)); });
    });
    return out;
}

/** Sort the n entries of a line by their distinct indices, moving the values along: insertion
 * for short lines, an index sort through scratch space otherwise. */
template <class V>
void sort_line(std::int32_t* idx, V* val, std::int64_t n) {
    constexpr std::int64_t kInsertion = 32;
    if (n <= kInsertion) {
        for (std::int64_t t = 1; t < n; ++t) {
            std::int32_t k = idx[t];
            V v = val[t];
            std::int64_t u = t;
            while (u > 0 && idx[u - 1] > k) {
                idx[u] = idx[u - 1];
                val[u] = val[u - 1];
                --u;
            }
            idx[u] = k;
            val[u] = v;
        }
        return;
    }
    auto scratch = workspace<std::pair<std::int32_t, V>, kSparseSlots>(n);
    for (std::int64_t t = 0; t < n; ++t) {
        scratch[t] = {idx[t], val[t]};
    }
    std::sort(scratch.data(), scratch.data() + n,
              [](const auto& x, const auto& y) { return x.first < y.first; });
    for (std::int64_t t = 0; t < n; ++t) {
        idx[t] = scratch[t].first;
        val[t] = scratch[t].second;
    }
}

SparseMatrix select_minor(const SparseMatrix& a, const std::vector<std::int64_t>& which) {
    std::int64_t width = a.minor();
    auto count = static_cast<std::int64_t>(which.size());
    const std::int64_t* p = a.ptr();
    const std::int32_t* ix = a.idx();
    std::int64_t item = a.data.itemsize();
    std::int64_t nnz = a.nnz();
    constexpr std::int64_t kAhead = 16;
    bool far = width > (std::int64_t{1} << 18);
    std::int64_t rows = a.csr ? a.rows : count;
    std::int64_t cols = a.csr ? count : a.cols;
    bool increasing = true;
    for (std::int64_t q = 1; q < count; ++q) {
        increasing = increasing &&
                     which[static_cast<std::size_t>(q)] > which[static_cast<std::size_t>(q - 1)];
    }
    // Inverse table: the new positions of every old minor index, increasing (CSR-like). New
    // positions fit in 32 bits (they are indices), which halves the table that every stored
    // entry looks up.
    std::vector<std::int32_t> start(static_cast<std::size_t>(width + 1), 0);
    for (std::int64_t j : which) {
        ++start[static_cast<std::size_t>(j + 1)];
    }
    std::partial_sum(start.begin(), start.end(), start.begin());
    // One more target than selected columns: a line reads targets[start[j]] for unselected j
    // too, where start[j] may be count.
    std::vector<std::int32_t> targets(static_cast<std::size_t>(count + 1), 0);
    {
        std::vector<std::int32_t> next(start.begin(), start.end() - 1);
        for (std::int64_t q = 0; q < count; ++q) {
            auto j = static_cast<std::size_t>(which[static_cast<std::size_t>(q)]);
            targets[static_cast<std::size_t>(next[j]++)] = static_cast<std::int32_t>(q);
        }
    }
    // The count pass marks the stored entries whose column is selected (one byte each), so that
    // the fill pass visits only those.
    auto marks = workspace<std::uint8_t, kSparseSlots + 4>(nnz + 8);
    std::uint8_t* selected = marks;
    std::vector<std::int64_t> counts(static_cast<std::size_t>(a.major() + 1), 0);
    // Both passes run over blocks of consecutive lines; the blocks depend on the data only.
    std::int64_t lines = a.major();
    auto in_blocks = [&](auto&& block) {
        std::int64_t total = nnz + lines;
        if (total < kSerialElements) {
            block(0, lines);
            return;
        }
        std::int64_t per = std::max<std::int64_t>(1, kBlockElements * lines / total);
        parallel_for((lines + per - 1) / per,
                     [&](std::int64_t b) { block(b * per, std::min(lines, (b + 1) * per)); });
    };
    // The count pass runs over a block's entries in one loop, without a branch at the end of
    // each line (lines of random lengths would mispredict it): it keeps a running count per
    // entry, and each line's count is the difference at its ends. The running counts wrap in 32
    // bits, which leaves the differences exact: a line holds each minor index once, so it counts
    // at most `count` < 2^31 selections.
    auto running = workspace<std::uint32_t, kSparseSlots + 5>(nnz);
    in_blocks([&](std::int64_t lo, std::int64_t hi) {
        // Locals, so that the stores of the marks (bytes, which may alias anything) do not make
        // the loop reload them.
        const std::int32_t* first = start.data();
        const std::int32_t* index = ix;
        std::uint8_t* mark = selected;
        std::uint32_t* sum = running;
        const bool ahead = far;
        std::uint32_t c = 0;
        std::int64_t t0 = p[lo], t_end = p[hi];
        for (std::int64_t t = t0; t < t_end; ++t) {
            // The lookups are random: beyond the core's cache, fetch the one a few entries
            // ahead.
            if (ahead && t + kAhead < nnz) {
                __builtin_prefetch(first + index[t + kAhead]);
            }
            std::int32_t j = index[t];
            std::int32_t times = first[j + 1] - first[j];
            c += static_cast<std::uint32_t>(times);
            mark[t] = times > 0 ? 1 : 0;
            sum[t] = c;
        }
        std::uint32_t before = 0;
        for (std::int64_t i = lo; i < hi; ++i) {
            std::int64_t e = p[i + 1];
            std::uint32_t after = e > t0 ? sum[e - 1] : 0;
            counts[static_cast<std::size_t>(i + 1)] = after - before;
            before = after;
        }
    });
    std::partial_sum(counts.begin(), counts.end(), counts.begin());
    SparseMatrix out = allocate(rows, cols, a.csr, a.dtype(), counts.back());
    std::copy(counts.begin(), counts.end(), ptr_of(out));
    std::int32_t* oi = idx_of(out);
    with_item_word(item, [&]<class V>() {
        const V* src = reinterpret_cast<const V*>(a.data.data());
        V* od = reinterpret_cast<V*>(out.data.data());
        // Blocks of consecutive lines, each one run over the marks of its stored entries eight
        // at a time (the lines of the result follow one another, so the position in the result
        // crosses line boundaries by itself): most columns are not selected, at random, and the
        // selected entries are found without a branch per entry.
        auto block = [&](std::int64_t lo, std::int64_t hi) {
            // Locals, so that the stores below cannot be taken to change them.
            const std::int32_t* first = start.data();
            const std::int32_t* target = targets.data();
            const std::int32_t* index = ix;
            const V* value = src;
            const std::uint8_t* mark = selected;
            std::int64_t q = counts[static_cast<std::size_t>(lo)];
            std::int64_t t_end = p[hi];
            for (std::int64_t base = p[lo]; base < t_end; base += 8) {
                std::uint64_t word;
                std::memcpy(&word, mark + base, sizeof(word));
                word &= 0x0101010101010101ULL;
                if (t_end - base < 8) {
                    word &= ~std::uint64_t{0} >> (8 * (8 - (t_end - base)));
                }
                while (word != 0) {
                    std::int64_t t = base + (std::countr_zero(word) >> 3);
                    word &= word - 1;
                    std::int32_t j = index[t];
                    V x = value[t];
                    for (std::int32_t r = first[j]; r < first[j + 1]; ++r) {
                        oi[q] = target[r];
                        od[q] = x;
                        ++q;
                    }
                }
            }
            if (!increasing) {
                for (std::int64_t i = lo; i < hi; ++i) {
                    std::int64_t q0 = counts[static_cast<std::size_t>(i)];
                    std::int64_t n = counts[static_cast<std::size_t>(i + 1)] - q0;
                    if (n > 1) {
                        sort_line(oi + q0, od + q0, n);
                    }
                }
            }
        };
        in_blocks(block);
    });
    return out;
}

SparseMatrix cast_to(const SparseMatrix& a, DType d, bool csr) {
    SparseMatrix b = a.csr == csr ? a : asformat(a, csr);
    if (b.dtype() != d) {
        WarningFlags ignored;
        b.data = cast(b.data, d, ignored);
    }
    return b;
}

DType promoted(const std::vector<SparseMatrix>& parts, const char* function) {
    DType d = parts[0].dtype();
    for (const SparseMatrix& m : parts) {
        auto p = promote(d, m.dtype());
        if (!p) {
            throw TypeError(std::string(function) +
                            ": incompatible dtypes; convert the matrices to one dtype with astype");
        }
        d = *p;
    }
    return d;
}

template <class T>
double magnitude(T v) {
    if constexpr (requires { v.real(); }) {
        return std::hypot(static_cast<double>(v.real()), static_cast<double>(v.imag()));
    } else {
        return std::fabs(static_cast<double>(v));
    }
}

/** The p-norm of the stored values t in [s, e), scaled against overflow and underflow. */
template <class T>
double line_norm(const T* v, std::int64_t s, std::int64_t e, double ord) {
    if (std::isinf(ord)) {
        double m = 0;
        for (std::int64_t t = s; t < e; ++t) {
            double x = magnitude(v[t]);
            if (std::isnan(x)) {
                return x;
            }
            m = std::max(m, x);
        }
        return m;
    }
    if (ord == 1) {
        double sum = 0, err = 0;
        for (std::int64_t t = s; t < e; ++t) {
            double x = magnitude(v[t]);
            double y = sum + x;
            err += (sum - y) + x;
            sum = y;
        }
        return sum + err;
    }
    double scale = 0;
    for (std::int64_t t = s; t < e; ++t) {
        double x = magnitude(v[t]);
        if (std::isnan(x)) {
            return x;
        }
        scale = std::max(scale, x);
    }
    if (scale == 0 || std::isinf(scale)) {
        return scale;
    }
    double sum = 0, err = 0;
    for (std::int64_t t = s; t < e; ++t) {
        double r = magnitude(v[t]) / scale;
        double x = ord == 2 ? r * r : std::pow(r, ord);
        double y = sum + x;
        err += (sum - y) + x;
        sum = y;
    }
    double total = sum + err;
    return scale * (ord == 2 ? std::sqrt(total) : std::pow(total, 1.0 / ord));
}

/** One norm per major line. */
std::vector<double> line_norms(const SparseMatrix& a, double ord) {
    std::vector<double> out(static_cast<std::size_t>(a.major()));
    visit_numeric(a.dtype(), [&]<class T>() {
        const T* v = reinterpret_cast<const T*>(a.data.data());
        const std::int64_t* p = a.ptr();
        parallel_lines(a.major(), a.nnz(), [&](std::int64_t i) {
            out[static_cast<std::size_t>(i)] = line_norm(v, p[i], p[i + 1], ord);
        });
    });
    return out;
}

} // namespace

SparseMatrix select(const SparseMatrix& a, const Selection& rows, const Selection& cols) {
    if (!a.csr) {
        return select(a.transposed(), cols, rows).transposed();
    }
    SparseMatrix out = rows ? select_major(a, *rows) : a;
    if (cols) {
        out = select_minor(out, *cols);
    }
    return rows || cols ? out : copy(a);
}

NDArray entry(const SparseMatrix& a, std::int64_t i, std::int64_t j) {
    std::int64_t line = a.csr ? i : j;
    std::int64_t pos = a.csr ? j : i;
    const std::int64_t* p = a.ptr();
    const std::int32_t* ix = a.idx();
    const std::int32_t* first = ix + p[line];
    const std::int32_t* last = ix + p[line + 1];
    const std::int32_t* it = std::lower_bound(first, last, static_cast<std::int32_t>(pos));
    NDArray out = NDArray::allocate(a.dtype(), {}, true);
    if (it != last && *it == pos) {
        std::int64_t item = a.data.itemsize();
        std::memcpy(out.data(), a.data.data() + (it - ix) * item, static_cast<std::size_t>(item));
    }
    return out;
}

SparseMatrix concat(const std::vector<SparseMatrix>& parts_in, int axis) {
    if (parts_in.empty()) {
        throw ValueError("concat: needs at least one matrix; pass a non-empty list of "
                         "matrices");
    }
    bool csr = parts_in[0].csr;
    DType d = promoted(parts_in, "concat");
    std::vector<SparseMatrix> parts;
    for (const SparseMatrix& m : parts_in) {
        parts.push_back(cast_to(m, d, csr));
    }
    // Stacking along the major axis joins the lines; along the minor axis it joins each line.
    bool along_major = (axis == 0) == csr;
    std::int64_t rows = 0, cols = 0;
    for (const SparseMatrix& m : parts) {
        if (axis == 0) {
            if (m.cols != parts[0].cols) {
                throw ValueError("concat: the matrices have different numbers of columns; "
                                 "stack along axis=0 only matrices with equal numbers of columns");
            }
            rows += m.rows;
            cols = m.cols;
        } else {
            if (m.rows != parts[0].rows) {
                throw ValueError("concat: the matrices have different numbers of rows; "
                                 "stack along axis=1 only matrices with equal numbers of rows");
            }
            cols += m.cols;
            rows = m.rows;
        }
    }
    check_shape(rows, cols, "concat");
    std::int64_t item = info(d).itemsize;
    std::int64_t total = 0;
    for (const SparseMatrix& m : parts) {
        total += m.nnz();
    }
    std::int64_t lines = csr ? rows : cols;
    std::vector<std::int64_t> counts(static_cast<std::size_t>(lines + 1), 0);
    if (along_major) {
        // The parts are consecutive blocks of the result: copy each in one piece and shift its
        // line pointers.
        SparseMatrix out = allocate(rows, cols, csr, d, total);
        std::int64_t* op = ptr_of(out);
        std::int64_t line = 0, base = 0;
        for (const SparseMatrix& m : parts) {
            const std::int64_t* p = m.ptr();
            for (std::int64_t i = 0; i < m.major(); ++i) {
                op[line + i + 1] = base + p[i + 1];
            }
            copy_bytes(reinterpret_cast<char*>(idx_of(out) + base),
                       reinterpret_cast<const char*>(m.idx()),
                       m.nnz() * static_cast<std::int64_t>(sizeof(std::int32_t)));
            copy_bytes(out.data.data() + base * item, m.data.data(), m.nnz() * item);
            line += m.major();
            base += m.nnz();
        }
        return out;
    }
    for (std::int64_t i = 0; i < lines; ++i) {
        std::int64_t c = 0;
        for (const SparseMatrix& m : parts) {
            c += m.ptr()[i + 1] - m.ptr()[i];
        }
        counts[static_cast<std::size_t>(i + 1)] = c;
    }
    return build(
        rows, cols, csr, d, counts, total, [&](SparseMatrix& out, std::int64_t i, std::int64_t q) {
            std::int64_t offset = 0;
            for (const SparseMatrix& m : parts) {
                std::int64_t s = m.ptr()[i], n = m.ptr()[i + 1] - s;
                for (std::int64_t t = 0; t < n; ++t) {
                    idx_of(out)[q + t] = static_cast<std::int32_t>(m.idx()[s + t] + offset);
                }
                std::memcpy(out.data.data() + q * item, m.data.data() + s * item,
                            static_cast<std::size_t>(n * item));
                q += n;
                offset += m.minor();
            }
        });
}

SparseMatrix kron(const SparseMatrix& a_in, const SparseMatrix& b_in) {
    if (!a_in.csr) {
        // kron(a, b)^T = kron(a^T, b^T): the CSC product is the transposed CSR product.
        return kron(a_in.transposed(),
                    b_in.csr ? asformat(b_in, false).transposed() : b_in.transposed())
            .transposed();
    }
    SparseMatrix a = a_in;
    SparseMatrix b = b_in.csr ? b_in : asformat(b_in, true);
    std::int64_t rows = a.rows * b.rows, cols = a.cols * b.cols;
    check_shape(rows, cols, "kron");
    const std::int64_t* pa = a.ptr();
    const std::int64_t* pb = b.ptr();
    std::vector<std::int64_t> counts(static_cast<std::size_t>(rows + 1), 0);
    for (std::int64_t i = 0; i < a.rows; ++i) {
        for (std::int64_t r = 0; r < b.rows; ++r) {
            counts[static_cast<std::size_t>(i * b.rows + r + 1)] =
                (pa[i + 1] - pa[i]) * (pb[r + 1] - pb[r]);
        }
    }
    std::int64_t nnz = std::accumulate(counts.begin(), counts.end(), std::int64_t{0});
    // Pattern with both operands' values side by side, multiplied by the array kernel.
    SparseMatrix pattern;
    NDArray va = NDArray::allocate(a.dtype(), {nnz});
    NDArray vb = NDArray::allocate(b.dtype(), {nnz});
    std::int64_t ia = a.data.itemsize(), ib = b.data.itemsize();
    pattern = build(rows, cols, true, a.dtype(), counts, nnz,
                    [&](SparseMatrix& out, std::int64_t row, std::int64_t q) {
                        std::int64_t i = row / b.rows, r = row % b.rows;
                        std::int64_t t0 = pb[r], nb = pb[r + 1] - t0;
                        std::int32_t* oi = idx_of(out);
                        for (std::int64_t s = pa[i]; s < pa[i + 1]; ++s) {
                            auto shift = static_cast<std::int32_t>(a.idx()[s] * b.cols);
                            for (std::int64_t t = 0; t < nb; ++t) {
                                oi[q + t] = shift + b.idx()[t0 + t];
                            }
                            // a's value repeated, one word per entry where the size allows;
                            // b's values of the line as one block.
                            const char* x = a.data.data() + s * ia;
                            with_unit_word(ia, [&]<class W>() {
                                if constexpr (std::is_void_v<W>) {
                                    for (std::int64_t t = 0; t < nb; ++t) {
                                        std::memcpy(va.data() + (q + t) * ia, x,
                                                    static_cast<std::size_t>(ia));
                                    }
                                } else {
                                    W w;
                                    std::memcpy(&w, x, sizeof(W));
                                    W* to = reinterpret_cast<W*>(va.data()) + q;
                                    std::fill(to, to + nb, w);
                                }
                            });
                            std::memcpy(vb.data() + q * ib, b.data.data() + t0 * ib,
                                        static_cast<std::size_t>(nb * ib));
                            q += nb;
                        }
                    });
    return with_values(pattern, binary(Binary::Multiply, va, vb, nullptr, "kron"));
}

SparseMatrix block_diag(const std::vector<SparseMatrix>& blocks_in) {
    if (blocks_in.empty()) {
        throw ValueError("block_diag: needs at least one matrix; pass a non-empty list of "
                         "matrices");
    }
    bool csr = blocks_in[0].csr;
    DType d = promoted(blocks_in, "block_diag");
    std::vector<SparseMatrix> blocks;
    std::int64_t rows = 0, cols = 0, total = 0;
    for (const SparseMatrix& m : blocks_in) {
        blocks.push_back(cast_to(m, d, csr));
        rows += m.rows;
        cols += m.cols;
        total += m.nnz();
    }
    check_shape(rows, cols, "block_diag");
    std::int64_t lines = csr ? rows : cols;
    std::vector<std::int64_t> counts(static_cast<std::size_t>(lines + 1), 0);
    std::vector<std::int64_t> owner(static_cast<std::size_t>(lines));
    std::vector<std::int64_t> local(static_cast<std::size_t>(lines));
    std::vector<std::int64_t> shift(blocks.size());
    std::int64_t base = 0, minor_base = 0;
    for (std::size_t k = 0; k < blocks.size(); ++k) {
        shift[k] = minor_base;
        for (std::int64_t i = 0; i < blocks[k].major(); ++i) {
            counts[static_cast<std::size_t>(base + i + 1)] =
                blocks[k].ptr()[i + 1] - blocks[k].ptr()[i];
            owner[static_cast<std::size_t>(base + i)] = static_cast<std::int64_t>(k);
            local[static_cast<std::size_t>(base + i)] = i;
        }
        base += blocks[k].major();
        minor_base += blocks[k].minor();
    }
    std::int64_t item = info(d).itemsize;
    return build(rows, cols, csr, d, counts, total,
                 [&](SparseMatrix& out, std::int64_t i, std::int64_t q) {
                     auto k = static_cast<std::size_t>(owner[static_cast<std::size_t>(i)]);
                     const SparseMatrix& m = blocks[k];
                     std::int64_t li = local[static_cast<std::size_t>(i)];
                     std::int64_t s = m.ptr()[li], n = m.ptr()[li + 1] - s;
                     for (std::int64_t t = 0; t < n; ++t) {
                         idx_of(out)[q + t] = static_cast<std::int32_t>(m.idx()[s + t] + shift[k]);
                     }
                     std::memcpy(out.data.data() + q * item, m.data.data() + s * item,
                                 static_cast<std::size_t>(n * item));
                 });
}

SparseMatrix triangle(const SparseMatrix& a, std::int64_t k, bool lower) {
    const std::int64_t* p = a.ptr();
    const std::int32_t* ix = a.idx();
    auto keep = [&](std::int64_t line, std::int64_t t) {
        std::int64_t i = a.csr ? line : ix[t];
        std::int64_t j = a.csr ? ix[t] : line;
        return lower ? j - i <= k : j - i >= k;
    };
    std::vector<std::int64_t> counts(static_cast<std::size_t>(a.major() + 1), 0);
    parallel_lines(a.major(), a.nnz(), [&](std::int64_t i) {
        std::int64_t c = 0;
        for (std::int64_t t = p[i]; t < p[i + 1]; ++t) {
            c += keep(i, t) ? 1 : 0;
        }
        counts[static_cast<std::size_t>(i + 1)] = c;
    });
    std::int64_t item = a.data.itemsize();
    return build(a.rows, a.cols, a.csr, a.dtype(), counts, a.nnz(),
                 [&](SparseMatrix& out, std::int64_t i, std::int64_t q) {
                     // The kept entries of a line form one run (the triangle's boundary cuts
                     // each sorted line once), copied as a block.
                     std::int64_t first = -1, last = -1;
                     for (std::int64_t t = p[i]; t < p[i + 1]; ++t) {
                         if (keep(i, t)) {
                             first = first < 0 ? t : first;
                             last = t + 1;
                         }
                     }
                     if (first < 0) {
                         return;
                     }
                     std::memcpy(idx_of(out) + q, ix + first,
                                 static_cast<std::size_t>(last - first) * sizeof(std::int32_t));
                     std::memcpy(out.data.data() + q * item, a.data.data() + first * item,
                                 static_cast<std::size_t>((last - first) * item));
                 });
}

namespace {

/** The position in [first, last) of the sorted minor index `pos`, or -1: a branch-free count of
 * the smaller entries for short lines (the common case, where a binary search mispredicts), a
 * binary search for long ones. */
inline std::int64_t find_minor(const std::int32_t* first, const std::int32_t* last,
                               std::int32_t pos) {
    constexpr std::int64_t kShort = 32;
    std::int64_t len = last - first;
    std::int64_t at = 0;
    if (len <= kShort) {
        for (std::int64_t t = 0; t < len; ++t) {
            at += first[t] < pos ? 1 : 0;
        }
    } else {
        at = std::lower_bound(first, last, pos) - first;
    }
    return at < len && first[at] == pos ? at : -1;
}

template <class W>
void gather_diagonal(const SparseMatrix& a, std::int64_t k, std::int64_t len, W* out) {
    const std::int64_t* p = a.ptr();
    const std::int32_t* ix = a.idx();
    const W* v = reinterpret_cast<const W*>(a.data.data());
    parallel_lines(len, len, [&](std::int64_t s) {
        std::int64_t i = k >= 0 ? s : s - k;
        std::int64_t j = k >= 0 ? s + k : s;
        std::int64_t line = a.csr ? i : j;
        auto pos = static_cast<std::int32_t>(a.csr ? j : i);
        std::int64_t at = find_minor(ix + p[line], ix + p[line + 1], pos);
        out[s] = at >= 0 ? v[p[line] + at] : W{};
    });
}

} // namespace

NDArray diagonal(const SparseMatrix& a, std::int64_t k) {
    std::int64_t len = k >= 0 ? std::max<std::int64_t>(0, std::min(a.rows, a.cols - k))
                              : std::max<std::int64_t>(0, std::min(a.rows + k, a.cols));
    NDArray out = NDArray::allocate(a.dtype(), {len});
    // Values are moved as words of their size: an unstored entry is the zero word.
    with_item_word(a.data.itemsize(), [&]<class W>() {
        gather_diagonal(a, k, len, reinterpret_cast<W*>(out.data()));
    });
    return out;
}

SparseMatrix drop_zeros(const SparseMatrix& a, double tol) {
    if (!(tol >= 0)) {
        throw ValueError("drop_zeros: tol must be non-negative; pass tol >= 0");
    }
    const std::int64_t* p = a.ptr();
    const std::int32_t* ix = a.idx();
    return visit_numeric(a.dtype(), [&]<class T>() {
        const T* v = reinterpret_cast<const T*>(a.data.data());
        // An entry stays when its magnitude exceeds tol or it is nan; with tol = 0 that is
        // every entry that is not zero.
        auto keep = [&](std::int64_t t) -> std::int64_t {
            if (tol == 0) {
                return v[t] == T(0) ? 0 : 1;
            }
            double m = magnitude(v[t]);
            return std::isnan(m) || m > tol ? 1 : 0;
        };
        std::vector<std::int64_t> counts(static_cast<std::size_t>(a.major() + 1), 0);
        parallel_lines(a.major(), a.nnz(), [&](std::int64_t i) {
            std::int64_t c = 0;
            for (std::int64_t t = p[i]; t < p[i + 1]; ++t) {
                c += keep(t);
            }
            counts[static_cast<std::size_t>(i + 1)] = c;
        });
        return build(a.rows, a.cols, a.csr, a.dtype(), counts, a.nnz(),
                     [&](SparseMatrix& out, std::int64_t i, std::int64_t q) {
                         std::int32_t* oi = idx_of(out);
                         T* ov = reinterpret_cast<T*>(out.data.data());
                         std::int64_t end = counts[static_cast<std::size_t>(i + 1)];
                         // Every entry is written at the next position, which only advances
                         // past a kept one; the line's last slot bounds the writes.
                         for (std::int64_t t = p[i]; t < p[i + 1] && q < end; ++t) {
                             oi[q] = ix[t];
                             ov[q] = v[t];
                             q += keep(t);
                         }
                     });
    });
}

NDArray vector_norm(const SparseMatrix& a, double ord, std::optional<int> axis) {
    DType out = linalg::detail::real_dtype(a.dtype());
    WarningFlags ignored;
    if (!axis) {
        // The norm of all stored values is the dense vector norm of the data array.
        return linalg::vector_norm(a.data, ord, {}, true, false);
    }
    bool want_csr = *axis == 1;
    SparseMatrix lines = a.csr == want_csr ? a : asformat(a, want_csr);
    std::vector<double> v = line_norms(lines, ord);
    NDArray r = NDArray::allocate(DType::Float64, {static_cast<std::int64_t>(v.size())});
    std::copy(v.begin(), v.end(), reinterpret_cast<double*>(r.data()));
    return cast(r, out, ignored);
}

double matrix_norm(const SparseMatrix& a, double ord, bool frobenius) {
    if (frobenius) {
        NDArray r = vector_norm(a, 2.0, std::nullopt);
        WarningFlags ignored;
        return *reinterpret_cast<double*>(cast(r, DType::Float64, ignored).data());
    }
    // The 1-norm is the largest absolute column sum, the inf-norm the largest row sum: sums of
    // the magnitudes along an axis (block buffers across the compressed axis).
    SparseMatrix magnitudes =
        with_values(a, unary(Unary::Absolute, a.data, nullptr, "matrix_norm"));
    NDArray r = reduce(magnitudes, Reduce::Sum, ord == 1 ? 0 : 1, false, NanPolicy::Propagate, 0,
                       "matrix_norm");
    WarningFlags ignored;
    NDArray rd = cast(r, DType::Float64, ignored);
    const double* rv = reinterpret_cast<const double*>(rd.data());
    std::vector<double> sums(rv, rv + rd.size());
    if (sums.empty()) {
        return 0.0;
    }
    double best = sums[0];
    for (double s : sums) {
        if (std::isnan(s)) {
            return s;
        }
        best = std::max(best, s);
    }
    return best;
}

} // namespace pyst::sparse
