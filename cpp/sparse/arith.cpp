// SPDX-License-Identifier: MIT
/**
 * @file
 * Pattern alignment and gathering for element-wise operations (docs/design/sparse.md section 3).
 */

#include "sparse/arith.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <optional>
#include <type_traits>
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

/** Values of `bytes` bytes as an unsigned type or an array of words: copies keep every bit, and
 * the zero of every dtype is all bits zero. */
template <int Bytes>
using Bits = std::conditional_t<
    Bytes == 1, std::uint8_t,
    std::conditional_t<Bytes == 2, std::uint16_t,
                       std::conditional_t<Bytes == 4, std::uint32_t,
                                          std::conditional_t<Bytes == 8, std::uint64_t,
                                                             std::array<std::uint64_t, 2>>>>>;

/** Run f.template operator()<Bits<size>>() for the value sizes of the dtypes. */
template <class F>
void with_bits(std::int64_t size, F f) {
    switch (size) {
    case 1:
        f.template operator()<Bits<1>>();
        return;
    case 2:
        f.template operator()<Bits<2>>();
        return;
    case 4:
        f.template operator()<Bits<4>>();
        return;
    case 8:
        f.template operator()<Bits<8>>();
        return;
    default:
        f.template operator()<Bits<16>>();
        return;
    }
}

/** The position of a merge in line i of a and b: [s, ea) of a, [t, eb) of b, output q. */
struct Cursor {
    std::int64_t s, ea, t, eb, q;
};

/** Lines merged side by side: each merge step waits for its loads and comparisons, so the
 * steps of independent lines overlap. */
constexpr int kMergeLanes = 4;

/** Count the indices stored in both lists of every cursor (added to its q), and finish. The
 * merges have no branches on the comparisons, whose outcome is random for random patterns. */
inline void common_counts(const std::int32_t* ia, const std::int32_t* ib, Cursor* c, int lanes) {
    auto step = [&](Cursor& u) {
        std::int32_t x = ia[u.s];
        std::int32_t y = ib[u.t];
        u.q += x == y ? 1 : 0;
        u.s += x <= y ? 1 : 0;
        u.t += y <= x ? 1 : 0;
    };
    auto active = [](const Cursor& u) {
        return u.s < u.ea && u.t < u.eb;
    };
    if (lanes == kMergeLanes) {
        while (active(c[0]) && active(c[1]) && active(c[2]) && active(c[3])) {
            for (int l = 0; l < kMergeLanes; ++l) {
                step(c[l]);
            }
        }
    }
    for (int l = 0; l < lanes; ++l) {
        while (active(c[l])) {
            step(c[l]);
        }
    }
}

/** All bits of v when `keep`, else zero: a select without a branch. */
template <class A>
inline A keep_bits(A v, bool keep) {
    if constexpr (std::is_same_v<A, std::array<std::uint64_t, 2>>) {
        std::uint64_t m = 0 - static_cast<std::uint64_t>(keep);
        return {v[0] & m, v[1] & m};
    } else {
        return static_cast<A>(v & static_cast<A>(0 - static_cast<A>(keep)));
    }
}

/**
 * Merge the lines of the cursors into the outputs: the union (or intersection) of the indices,
 * and each operand's value bits there (zero where it stores none) passed to emit(q, a, b) after
 * the index is written to idx[q]. The union merge has no branches on the comparisons: both
 * values are loaded and masked.
 */
template <bool Intersect, class A, class B, class Emit>
void merge_lines(const std::int32_t* ia, const A* va, const std::int32_t* ib, const B* vb,
                 std::int32_t* idx, Cursor* c, int lanes, Emit emit) {
    std::int64_t s[kMergeLanes], ea[kMergeLanes], t[kMergeLanes], eb[kMergeLanes], q[kMergeLanes];
    for (int l = 0; l < lanes; ++l) {
        s[l] = c[l].s;
        ea[l] = c[l].ea;
        t[l] = c[l].t;
        eb[l] = c[l].eb;
        q[l] = c[l].q;
    }
    auto step = [&](int l) {
        std::int32_t x = ia[s[l]];
        std::int32_t y = ib[t[l]];
        bool take_a = x <= y;
        bool take_b = y <= x;
        if constexpr (Intersect) {
            if (x == y) {
                idx[q[l]] = x;
                emit(q[l], va[s[l]], vb[t[l]]);
                ++q[l];
            }
        } else {
            idx[q[l]] = take_a ? x : y;
            emit(q[l], keep_bits(va[s[l]], take_a), keep_bits(vb[t[l]], take_b));
            ++q[l];
        }
        s[l] += take_a ? 1 : 0;
        t[l] += take_b ? 1 : 0;
    };
    auto active = [&](int l) {
        return s[l] < ea[l] && t[l] < eb[l];
    };
    if (lanes == kMergeLanes) {
        while (active(0) && active(1) && active(2) && active(3)) {
            step(0);
            step(1);
            step(2);
            step(3);
        }
    }
    for (int l = 0; l < lanes; ++l) {
        while (active(l)) {
            step(l);
        }
        if constexpr (!Intersect) {
            for (; s[l] < ea[l]; ++s[l]) {
                idx[q[l]] = ia[s[l]];
                emit(q[l]++, va[s[l]], B{});
            }
            for (; t[l] < eb[l]; ++t[l]) {
                idx[q[l]] = ib[t[l]];
                emit(q[l]++, A{}, vb[t[l]]);
            }
        }
    }
}

/** Merge the lines of a and b from `first` (count from merged_pointers) into the outputs. */
template <bool Intersect, class A, class B, class Emit>
void merge_group(const SparseMatrix& a, const SparseMatrix& b,
                 const std::vector<std::int64_t>& count, std::int32_t* idx, std::int64_t first,
                 int lanes, Emit emit) {
    const std::int64_t* pa = a.ptr();
    const std::int64_t* pb = b.ptr();
    Cursor c[kMergeLanes];
    for (int l = 0; l < lanes; ++l) {
        std::int64_t i = first + l;
        c[l] = {pa[i], pa[i + 1], pb[i], pb[i + 1], count[static_cast<std::size_t>(i)]};
    }
    merge_lines<Intersect>(a.idx(), reinterpret_cast<const A*>(a.data.data()), b.idx(),
                           reinterpret_cast<const B*>(b.data.data()), idx, c, lanes, emit);
}

/** Run f(first, lanes) over the lines [0, lines) in groups of kMergeLanes, in parallel blocks
 * of groups (each line is merged on its own, so the grouping does not change the result). */
template <class F>
void each_line_group(std::int64_t lines, std::int64_t nnz, F f) {
    std::int64_t groups = (lines + kMergeLanes - 1) / kMergeLanes;
    each_line(groups, nnz, [&](std::int64_t g) {
        std::int64_t first = g * kMergeLanes;
        f(first, static_cast<int>(std::min<std::int64_t>(kMergeLanes, lines - first)));
    });
}

/** The merged pattern's line pointers (union or intersection of a's and b's lines). */
std::vector<std::int64_t> merged_pointers(const SparseMatrix& a, const SparseMatrix& b,
                                          bool intersect) {
    std::int64_t lines = a.major();
    const std::int64_t* pa = a.ptr();
    const std::int64_t* pb = b.ptr();
    const std::int32_t* ia = a.idx();
    const std::int32_t* ib = b.idx();
    std::vector<std::int64_t> count(static_cast<std::size_t>(lines + 1), 0);
    each_line_group(lines, a.nnz() + b.nnz(), [&](std::int64_t first, int lanes) {
        Cursor c[kMergeLanes];
        for (int l = 0; l < lanes; ++l) {
            std::int64_t i = first + l;
            c[l] = {pa[i], pa[i + 1], pb[i], pb[i + 1], 0};
        }
        common_counts(ia, ib, c, lanes);
        for (int l = 0; l < lanes; ++l) {
            std::int64_t i = first + l;
            count[static_cast<std::size_t>(i + 1)] =
                intersect ? c[l].q : (pa[i + 1] - pa[i]) + (pb[i + 1] - pb[i]) - c[l].q;
        }
    });
    std::partial_sum(count.begin(), count.end(), count.begin());
    return count;
}

/** The pattern with the shape and format of a and the given line pointers; its data is unset. */
SparseMatrix pattern_of(const SparseMatrix& a, const std::vector<std::int64_t>& count) {
    SparseMatrix pattern;
    pattern.rows = a.rows;
    pattern.cols = a.cols;
    pattern.csr = a.csr;
    std::int64_t nnz = count.back();
    pattern.indices = NDArray::allocate(DType::Int32, {nnz});
    pattern.indptr = NDArray::allocate(DType::Int64, {a.major() + 1});
    std::copy(count.begin(), count.end(), reinterpret_cast<std::int64_t*>(pattern.indptr.data()));
    return pattern;
}

} // namespace

SparseMatrix with_values(const SparseMatrix& a, const NDArray& values) {
    return {a.rows, a.cols, a.csr, values, a.indices, a.indptr};
}

void align(const SparseMatrix& a, const SparseMatrix& b, bool intersect, SparseMatrix& pattern,
           NDArray& va, NDArray& vb) {
    // Pass 1: the size of each merged line; pass 2: the merged indices and both value arrays.
    std::vector<std::int64_t> count = merged_pointers(a, b, intersect);
    pattern = pattern_of(a, count);
    std::int64_t nnz = count.back();
    va = NDArray::allocate(a.dtype(), {nnz});
    vb = NDArray::allocate(b.dtype(), {nnz});
    pattern.data = va;
    auto* idx = reinterpret_cast<std::int32_t*>(pattern.indices.data());
    with_bits(va.itemsize(), [&]<class A>() {
        with_bits(vb.itemsize(), [&]<class B>() {
            A* oa = reinterpret_cast<A*>(va.data());
            B* ob = reinterpret_cast<B*>(vb.data());
            auto put = [&](std::int64_t q, A x, B y) {
                oa[q] = x;
                ob[q] = y;
            };
            each_line_group(a.major(), a.nnz() + b.nnz(), [&](std::int64_t first, int lanes) {
                if (intersect) {
                    merge_group<true, A, B>(a, b, count, idx, first, lanes, put);
                } else {
                    merge_group<false, A, B>(a, b, count, idx, first, lanes, put);
                }
            });
        });
    });
}

/** a op b on the merged pattern for float32 or float64 T (Op: 0 add, 1 subtract, 2 multiply). */
template <class T, int Op>
void fused_values(const SparseMatrix& a, const SparseMatrix& b,
                  const std::vector<std::int64_t>& count, SparseMatrix& out) {
    using U = Bits<sizeof(T)>;
    auto* idx = reinterpret_cast<std::int32_t*>(out.indices.data());
    T* o = reinterpret_cast<T*>(out.data.data());
    // An operand without an entry contributes its zero, as in the operation on the aligned
    // value arrays (x + 0, 0 - y), so signed zeros come out the same.
    auto value = [o](std::int64_t q, U x, U y) {
        T u = std::bit_cast<T>(x);
        T v = std::bit_cast<T>(y);
        o[q] = Op == 0 ? u + v : (Op == 1 ? u - v : u * v);
    };
    each_line_group(a.major(), a.nnz() + b.nnz(), [&](std::int64_t first, int lanes) {
        merge_group<Op == 2, U, U>(a, b, count, idx, first, lanes, value);
    });
}

std::optional<SparseMatrix> fused_binary(const SparseMatrix& a, const SparseMatrix& b, Binary op) {
    bool add = op == Binary::Add, subtract = op == Binary::Subtract;
    bool multiply = op == Binary::Multiply;
    if (a.dtype() != b.dtype() || a.csr != b.csr || !(add || subtract || multiply) ||
        (a.dtype() != DType::Float64 && a.dtype() != DType::Float32)) {
        return std::nullopt;
    }
    std::vector<std::int64_t> count = merged_pointers(a, b, multiply);
    SparseMatrix out = pattern_of(a, count);
    out.data = NDArray::allocate(a.dtype(), {count.back()});
    auto run = [&]<class T>() {
        if (add) {
            fused_values<T, 0>(a, b, count, out);
        } else if (subtract) {
            fused_values<T, 1>(a, b, count, out);
        } else {
            fused_values<T, 2>(a, b, count, out);
        }
    };
    if (a.dtype() == DType::Float64) {
        run.template operator()<double>();
    } else {
        run.template operator()<float>();
    }
    return out;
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
