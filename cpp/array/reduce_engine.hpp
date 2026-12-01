// SPDX-License-Identifier: MIT
/**
 * @file
 * The reduction engine: one axis at a time, over any memory layout, without copying the input.
 *
 * A reduction over several axes reduces the last of them first, then the next-to-last over the
 * partial results, and so on (a nested reduction in the logical order of the axes). Each single
 * axis is reduced by a fixed tree that depends only on its extent: either chunks of kChunk
 * elements, pairwise within a chunk, with the chunk results combined pairwise in index order, or
 * one pairwise tree over the whole axis (halving_v). Folds that are not trees (min, max) visit
 * elements in index order. The result therefore depends on the values and the shape only, never
 * on the memory layout or the thread count (conventions section 8).
 *
 * Two kernels evaluate the same tree. The line kernel walks along the reduced axis when that axis
 * is the most contiguous one. The lane kernel walks across a kept axis that is more contiguous:
 * it keeps a tile of neighbouring lanes and evaluates every lane's tree at once, a row of the
 * reduced axis at a time, so the reduced axis needs no copy into the innermost position.
 */

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <memory>
#include <type_traits>
#include <vector>

#include "array/element.hpp"
#include "array/iterate.hpp"
#include "array/ndarray.hpp"
#include "base/thread_pool.hpp"

namespace pyst::reduce_detail {

using detail::is_nan;
using detail::wrap_add;
using detail::wrap_mul;

/** Elements of one chunk of a reduced axis: the unit of parallel work and of combination. */
inline constexpr std::int64_t kChunk = 8192;

/** Rows fetched ahead by the lane kernel. */
inline constexpr std::int64_t kAhead = 8;

/** Rows a folding policy's rows_fold takes in one pass over the partial row. */
inline constexpr std::int64_t kFoldRows = 8;

/** Rows of a tile up to this many bytes are fetched ahead in software. */
inline constexpr std::int64_t kPrefetchSpan = 2048;

/**
 * Elements below which a reduction runs on the calling thread. A reduction reads each element
 * once with an add or a compare, so it takes some 10^5 elements to outweigh waking the pool.
 */
inline constexpr std::int64_t kSerialReduce = std::int64_t{1} << 17;

/** A list of axes; short lists stay inside the object. */
using AxisList = SmallVector<int, kInlineDims>;

/** The {first element, length} spans of a line that are reduced as units. */
using Spans = SmallVector<std::array<std::int64_t, 2>, 8>;

/** Loads element i of a run whose elements are adjacent. */
template <class T>
struct Dense {
    const T* p;
    T operator()(std::int64_t i) const { return p[i]; }
};

/** Loads element i of a run with any byte step (zero for a broadcast operand). */
template <class T>
struct Strided {
    const char* p;
    std::int64_t step;
    T operator()(std::int64_t i) const {
        T v;
        std::memcpy(&v, p + i * step, sizeof(T));
        return v;
    }
};

/**
 * Call f with a loader for the run at p with byte step `step`: Dense when the elements are
 * adjacent, so that the compiler vectorizes the loop, Strided otherwise.
 */
template <class T, class F>
decltype(auto) with_loader(const char* p, std::int64_t step, F&& f) {
    if (step == static_cast<std::int64_t>(sizeof(T))) {
        return f(Dense<T>{reinterpret_cast<const T*>(p)});
    }
    return f(Strided<T>{p, step});
}

/**
 * Pairwise combination of at(lo), ..., at(lo + n - 1) with `op`: eight running partial results for
 * runs up to 128 elements, halves above. The grouping depends only on n.
 */
template <class P, class At, class Op>
P pairwise(std::int64_t lo, std::int64_t n, const P& identity, const At& at, const Op& op) {
    if (n < 8) {
        P s = identity;
        for (std::int64_t i = 0; i < n; ++i) {
            s = op(s, at(lo + i));
        }
        return s;
    }
    if (n <= 128) {
        P r[8];
        for (int k = 0; k < 8; ++k) {
            r[k] = at(lo + k);
        }
        std::int64_t i = 8;
        for (; i + 8 <= n; i += 8) {
            for (int k = 0; k < 8; ++k) {
                r[k] = op(r[k], at(lo + i + k));
            }
        }
        P s = op(op(op(r[0], r[1]), op(r[2], r[3])), op(op(r[4], r[5]), op(r[6], r[7])));
        for (; i < n; ++i) {
            s = op(s, at(lo + i));
        }
        return s;
    }
    std::int64_t half = n / 2;
    half -= half % 8;
    P left = pairwise<P>(lo, half, identity, at, op);
    P right = pairwise<P>(lo + half, n - half, identity, at, op);
    return op(left, right);
}

/**
 * The pairwise tree of `pairwise` evaluated for nl lanes at once. `row(i, dst, init)` sets
 * dst[l] to the leaf of row i and lane l when init, and to op(dst[l], leaf) otherwise. The
 * result goes to out[0, nl); scratch holds (8 + L) * nl values for a recursion depth of L, at
 * most log2(n / 128) + 2.
 */
template <class P, class Row, class Op, class Leaf>
void pairwise_rows(std::int64_t lo, std::int64_t n, std::int64_t nl, const P& identity,
                   const Row& row, const Op& op, P* out, P* scratch, std::int64_t level,
                   const Leaf& leaf) {
    // A leaf may compute the tree of up to 128 rows below itself in one pass, with the same
    // operations in the same order for every lane.
    if (n <= 128 && leaf(lo, n, out)) {
        return;
    }
    if (n < 8) {
        std::fill(out, out + nl, identity);
        for (std::int64_t i = 0; i < n; ++i) {
            row(lo + i, out, false);
        }
        return;
    }
    if (n <= 128) {
        P* r = scratch;
        for (int k = 0; k < 8; ++k) {
            row(lo + k, r + k * nl, true);
        }
        std::int64_t i = 8;
        for (; i + 8 <= n; i += 8) {
            for (int k = 0; k < 8; ++k) {
                row(lo + i + k, r + k * nl, false);
            }
        }
        for (std::int64_t l = 0; l < nl; ++l) {
            out[l] = op(op(op(r[l], r[nl + l]), op(r[2 * nl + l], r[3 * nl + l])),
                        op(op(r[4 * nl + l], r[5 * nl + l]), op(r[6 * nl + l], r[7 * nl + l])));
        }
        for (; i < n; ++i) {
            row(lo + i, out, false);
        }
        return;
    }
    std::int64_t half = n / 2;
    half -= half % 8;
    pairwise_rows<P>(lo, half, nl, identity, row, op, out, scratch, level + 1, leaf);
    P* right = scratch + (8 + level) * nl;
    pairwise_rows<P>(lo + half, n - half, nl, identity, row, op, right, scratch, level + 1, leaf);
    for (std::int64_t l = 0; l < nl; ++l) {
        out[l] = op(out[l], right[l]);
    }
}

/** K strided operands over a common logical shape (byte strides; zero for broadcast). */
template <int K>
struct Source {
    Shape shape;
    std::array<const char*, K> base{};
    std::array<Shape, K> strides{};
};

template <int K>
using Ptrs = std::array<const char*, K>;
template <int K>
using Steps = std::array<std::int64_t, K>;

/**
 * A reduction policy supplies:
 *   - `P`, the partial result, and `static constexpr int kOperands`;
 *   - `static constexpr bool kTree`: true when partials combine by the pairwise tree (sums), false
 *     when they are folded in index order (min, max, any): every line, row sequence, chunk
 *     sequence and later pass is then visited in increasing index, so `combine(a, b)` may
 *     assume that a holds the smaller indices;
 *   - `P identity() const` and `P combine(const P&, const P&) const`;
 *   - `P line(ptrs, steps, lo, n) const`: the reduction of n elements along the axis, starting at
 *     ptrs (element lo of the axis);
 *   - `void row(ptrs, lane_steps, i, nl, dst, init) const`: the leaves of row i (element i of the
 *     axis) for nl lanes into dst, as for pairwise_rows;
 *   - optionally, for trees, `bool rows_leaf(first, row_step, lane_step, n, nl, out, scratch,
 *     total) const`: a leaf of pairwise_rows in one call, in a reduction of `total` elements;
 *   - optionally, for folds, `bool rows_fold(first, row_step, lane_step, count, nl, dst) const`:
 *     `count` rows from `first` folded into dst in their order.
 *   The optional members decline with false.
 */

/**
 * The subtrees of pairwise(lo, n) that hold at most kChunk elements, in index order: the units of
 * parallel work. Combining their results with combine_spans rebuilds pairwise(lo, n) exactly.
 */
inline void spans_of(std::int64_t lo, std::int64_t n, Spans& out) {
    if (n <= kChunk) {
        out.push_back({lo, n});
        return;
    }
    std::int64_t half = n / 2;
    half -= half % 8;
    spans_of(lo, half, out);
    spans_of(lo + half, n - half, out);
}

/** The top of the pairwise tree over n elements, from its span results get(k), k = 0, 1, ... */
template <class P, class Get, class Op>
P combine_spans(std::int64_t n, std::int64_t& k, const Get& get, const Op& op) {
    if (n <= kChunk) {
        return get(k++);
    }
    std::int64_t half = n / 2;
    half -= half % 8;
    P left = combine_spans<P>(half, k, get, op);
    P right = combine_spans<P>(n - half, k, get, op);
    return op(left, right);
}

/** combine_spans for nl lanes: the result of span k for lane l is rows[k * stride + l]. */
template <class P, class Op>
void combine_span_rows(std::int64_t n, std::int64_t& k, std::int64_t nl, const P* rows,
                       std::int64_t stride, const Op& op, P* out, P* scratch, std::int64_t level) {
    if (n <= kChunk) {
        std::copy(rows + k * stride, rows + k * stride + nl, out);
        ++k;
        return;
    }
    std::int64_t half = n / 2;
    half -= half % 8;
    combine_span_rows<P>(half, k, nl, rows, stride, op, out, scratch, level + 1);
    P* right = scratch + level * nl;
    combine_span_rows<P>(n - half, k, nl, rows, stride, op, right, scratch, level + 1);
    for (std::int64_t l = 0; l < nl; ++l) {
        out[l] = op(out[l], right[l]);
    }
}

/**
 * True when the policy's lines use one pairwise tree over the whole line (`kHalving`), whose
 * subtrees of at most kChunk elements are the parallel spans. Otherwise a line splits into chunks
 * of kChunk elements whose results combine by a second pairwise tree.
 */
template <class Policy>
inline constexpr bool halving_v = requires { requires Policy::kHalving; };

/** Byte offsets of every operand for the C-order index `index` over the axes `axes`. */
template <int K>
Ptrs<K> locate(const Source<K>& s, const AxisList& axes, std::int64_t index) {
    Ptrs<K> p = s.base;
    for (std::size_t j = axes.size(); j-- > 0;) {
        auto d = static_cast<std::size_t>(axes[j]);
        std::int64_t e = s.shape[d];
        std::int64_t k = index % e;
        index /= e;
        for (int o = 0; o < K; ++o) {
            p[static_cast<std::size_t>(o)] += k * s.strides[static_cast<std::size_t>(o)][d];
        }
    }
    return p;
}

template <int K>
Ptrs<K> advance(Ptrs<K> p, const Steps<K>& steps, std::int64_t by) {
    for (int o = 0; o < K; ++o) {
        p[static_cast<std::size_t>(o)] += by * steps[static_cast<std::size_t>(o)];
    }
    return p;
}

/**
 * Reduce axis `axis` of `src` with `policy`, calling emit(index, partial) once per position of
 * the other axes; `index` is the C-order index over the other axes. emit is called from several
 * threads, for distinct indices.
 */
template <class Policy, class Emit>
void run_pass(const Source<Policy::kOperands>& src, int axis, const Policy& policy,
              const Emit& emit) {
    constexpr int K = Policy::kOperands;
    using P = typename Policy::P;
    const auto ax = static_cast<std::size_t>(axis);
    const std::int64_t n = src.shape[ax];
    Steps<K> step{};
    for (int o = 0; o < K; ++o) {
        step[static_cast<std::size_t>(o)] = src.strides[static_cast<std::size_t>(o)][ax];
    }
    AxisList others;
    std::int64_t lines = 1;
    for (std::size_t d = 0; d < src.shape.size(); ++d) {
        if (d != ax) {
            others.push_back(static_cast<int>(d));
            lines *= src.shape[d];
        }
    }
    if (lines == 0) {
        return;
    }
    const std::int64_t total = lines * n;
    constexpr bool kHalving = halving_v<Policy>;
    Spans spans;
    if constexpr (kHalving) {
        spans_of(0, n, spans);
    } else {
        for (std::int64_t lo = 0; lo < n || lo == 0; lo += kChunk) {
            spans.push_back({lo, std::min(kChunk, n - lo)});
        }
    }
    const auto chunks = static_cast<std::int64_t>(spans.size());
    const P identity = policy.identity();
    auto combine = [&policy](const P& a, const P& b) {
        return policy.combine(a, b);
    };
    // How span results combine: by the top of one pairwise tree (halving), by a pairwise tree
    // over the chunk results (chunked), or folded in order (not a tree).
    auto fold = [&](const auto& get) {
        if constexpr (Policy::kTree && kHalving) {
            std::int64_t k = 0;
            return combine_spans<P>(n, k, get, combine);
        } else if constexpr (Policy::kTree) {
            return pairwise<P>(0, chunks, identity, get, combine);
        } else {
            P v = get(0);
            for (std::int64_t k = 1; k < chunks; ++k) {
                v = combine(v, get(k));
            }
            return v;
        }
    };
    auto abs64 = [](std::int64_t v) {
        return v < 0 ? -v : v;
    };

    // The lane axis: the most contiguous other axis, used when it is more contiguous than the
    // reduced axis.
    int lane = -1;
    std::int64_t lane_stride = 0;
    for (int d : others) {
        std::int64_t s = abs64(src.strides[0][static_cast<std::size_t>(d)]);
        if (src.shape[static_cast<std::size_t>(d)] > 1 && s != 0 && (lane < 0 || s < lane_stride)) {
            lane = d;
            lane_stride = s;
        }
    }
    bool use_lanes = lane >= 0 && n > 1 && (abs64(step[0]) == 0 || lane_stride < abs64(step[0]));

    if (!use_lanes) {
        const std::int64_t tasks = lines * chunks;
        const std::int64_t per_task = std::max<std::int64_t>(1, spans[0][1]);
        const std::int64_t per_block =
            total < kSerialReduce ? tasks : std::max<std::int64_t>(1, kBlockElements / per_task);
        std::vector<P> partial(chunks > 1 ? static_cast<std::size_t>(tasks) : 0);
        parallel_for((tasks + per_block - 1) / per_block, [&](std::int64_t b) {
            std::int64_t last = std::min(tasks, (b + 1) * per_block);
            for (std::int64_t t = b * per_block; t < last; ++t) {
                std::int64_t line = t / chunks;
                auto [lo, len] = spans[static_cast<std::size_t>(t % chunks)];
                Ptrs<K> p = advance<K>(locate<K>(src, others, line), step, lo);
                P v = policy.line(p, step, lo, len);
                if (chunks == 1) {
                    emit(line, fold([&v](std::int64_t) { return v; }));
                } else {
                    partial[static_cast<std::size_t>(t)] = v;
                }
            }
        });
        if (chunks > 1) {
            const std::int64_t lines_per_block = std::max<std::int64_t>(1, kBlockElements / chunks);
            parallel_for((lines + lines_per_block - 1) / lines_per_block, [&](std::int64_t b) {
                std::int64_t last = std::min(lines, (b + 1) * lines_per_block);
                for (std::int64_t line = b * lines_per_block; line < last; ++line) {
                    const P* q = partial.data() + line * chunks;
                    emit(line, fold([q](std::int64_t k) { return q[k]; }));
                }
            });
        }
        return;
    }

    // Lane kernel. The C-order index over `others` of (outer position, lane l) is
    // outer_index + l * lane_index_step.
    const auto la = static_cast<std::size_t>(lane);
    const std::int64_t n_lanes = src.shape[la];
    AxisList outer;
    std::int64_t n_outer = 1;
    std::int64_t lane_index_step = 1;
    bool after_lane = false;
    for (int d : others) {
        if (d == lane) {
            after_lane = true;
            continue;
        }
        outer.push_back(d);
        n_outer *= src.shape[static_cast<std::size_t>(d)];
        if (after_lane) {
            lane_index_step *= src.shape[static_cast<std::size_t>(d)];
        }
    }
    Steps<K> lane_step{};
    for (int o = 0; o < K; ++o) {
        lane_step[static_cast<std::size_t>(o)] = src.strides[static_cast<std::size_t>(o)][la];
    }
    // Tiles of lanes are independent, so their width changes only the speed, never a result.
    // Wide tiles read each row of the input in long runs, which the hardware prefetches; a tree
    // keeps a partial row per level and takes narrower tiles than a fold. Tiles narrow only when
    // there would be too few tasks for the threads, and never below two cache lines of partial
    // results, so that no two threads share the lines they write and each row is read in runs.
    const std::int64_t tile_bytes = Policy::kTree ? 32768 : 32768;
    const std::int64_t narrowest =
        std::max<std::int64_t>(16, 128 / static_cast<std::int64_t>(sizeof(P)));
    std::int64_t tile =
        std::max<std::int64_t>(narrowest, tile_bytes / static_cast<std::int64_t>(sizeof(P)));
    if (total >= kSerialReduce && num_threads() > 1) {
        std::int64_t want = independent_blocks(4);
        while (tile > narrowest && n_outer * ((n_lanes + tile - 1) / tile) * chunks < want) {
            tile /= 2;
        }
    }
    tile = std::min(tile, n_lanes);
    const std::int64_t tiles = (n_lanes + tile - 1) / tile;
    const std::int64_t tasks = n_outer * tiles * chunks;
    const std::int64_t per_task = tile * spans[0][1];
    const std::int64_t per_block =
        total < kSerialReduce ? tasks : std::max<std::int64_t>(1, kBlockElements / per_task);
    // Index over `others` of the first lane of outer position o.
    Shape outer_extent, outer_index_step;
    {
        std::int64_t scale = 1;
        Shape steps_by_axis(src.shape.size(), 0);
        for (std::size_t j = others.size(); j-- > 0;) {
            auto d = static_cast<std::size_t>(others[j]);
            steps_by_axis[d] = scale;
            scale *= src.shape[d];
        }
        for (int d : outer) {
            outer_extent.push_back(src.shape[static_cast<std::size_t>(d)]);
            outer_index_step.push_back(steps_by_axis[static_cast<std::size_t>(d)]);
        }
    }
    auto outer_index = [&](std::int64_t o) {
        std::int64_t index = 0;
        for (std::size_t j = outer.size(); j-- > 0;) {
            index += (o % outer_extent[j]) * outer_index_step[j];
            o /= outer_extent[j];
        }
        return index;
    };
    // Recursion depth of the lane trees, for the scratch rows.
    std::int64_t levels = 2;
    for (std::int64_t m = n; m > 128; m /= 2) {
        ++levels;
    }
    std::vector<P> partial(chunks > 1 ? static_cast<std::size_t>(tasks * tile) : 0);
    parallel_for((tasks + per_block - 1) / per_block, [&](std::int64_t b) {
        auto scratch = std::make_unique_for_overwrite<P[]>(
            static_cast<std::size_t>((Policy::kTree ? 9 + levels : 1) * tile));
        P* result = scratch.get() + (Policy::kTree ? 8 + levels : 0) * tile;
        std::int64_t last = std::min(tasks, (b + 1) * per_block);
        for (std::int64_t t = b * per_block; t < last; ++t) {
            std::int64_t c = t % chunks;
            std::int64_t g = t / chunks;
            std::int64_t o = g / tiles, first = (g % tiles) * tile;
            std::int64_t nl = std::min(tile, n_lanes - first);
            auto [lo, len] = spans[static_cast<std::size_t>(c)];
            Ptrs<K> p =
                advance<K>(advance<K>(locate<K>(src, outer, o), lane_step, first), step, lo);
            P* dst = chunks > 1 ? partial.data() + t * tile : result;
            // The rows of a tile are far apart in memory; fetching a few rows ahead keeps short
            // runs streaming (long runs, and rows that follow each other without a gap, the
            // hardware prefetches by itself, and fetching them again only costs).
            const std::int64_t span = lane_step[0] * nl;
            auto prefetch_ahead = [&](std::int64_t i) {
                if (span > 0 && span <= kPrefetchSpan && span != step[0] && i + kAhead < len) {
                    const char* q = p[0] + (i + kAhead) * step[0];
                    for (std::int64_t b = 0; b < span; b += 64) {
                        __builtin_prefetch(q + b);
                    }
                }
            };
            auto row = [&](std::int64_t i, P* d, bool init) {
                prefetch_ahead(i);
                policy.row(advance<K>(p, step, i), lane_step, lo + i, nl, d, init);
            };
            if constexpr (Policy::kTree) {
                // A leaf may use the first 8 nl values of the scratch, which pairwise_rows keeps
                // for its own leaves.
                auto leaf = [&](std::int64_t i, std::int64_t m, P* d) {
                    if constexpr (requires {
                                      policy.rows_leaf(p[0], step[0], lane_step[0], m, nl, d, d,
                                                       total);
                                  }) {
                        return policy.rows_leaf(advance<K>(p, step, i)[0], step[0], lane_step[0], m,
                                                nl, d, scratch.get(), total);
                    } else {
                        return false;
                    }
                };
                pairwise_rows<P>(0, len, nl, identity, row, combine, dst, scratch.get(), 0, leaf);
            } else {
                row(0, dst, true);
                std::int64_t i = 1;
                // A policy may fold several rows in one pass over the partial row, in their order
                // for every lane, or decline.
                if constexpr (requires {
                                  policy.rows_fold(p[0], step[0], lane_step[0], i, nl, dst);
                              }) {
                    for (; i + kFoldRows <= len; i += kFoldRows) {
                        for (std::int64_t r = i; r < i + kFoldRows; ++r) {
                            prefetch_ahead(r);
                        }
                        if (!policy.rows_fold(advance<K>(p, step, i)[0], step[0], lane_step[0],
                                              kFoldRows, nl, dst)) {
                            break;
                        }
                    }
                }
                for (; i < len; ++i) {
                    row(i, dst, false);
                }
            }
            if (chunks == 1) {
                std::int64_t index = outer_index(o) + first * lane_index_step;
                for (std::int64_t l = 0; l < nl; ++l) {
                    const P& v = dst[l];
                    emit(index + l * lane_index_step, fold([&v](std::int64_t) { return v; }));
                }
            }
        }
    });
    if (chunks > 1) {
        const std::int64_t groups = n_outer * tiles;
        parallel_for(groups, [&](std::int64_t g) {
            auto scratch = std::make_unique_for_overwrite<P[]>(
                static_cast<std::size_t>((Policy::kTree ? 9 + levels : 1) * tile));
            P* result = scratch.get() + (Policy::kTree ? 8 + levels : 0) * tile;
            std::int64_t o = g / tiles, first = (g % tiles) * tile;
            std::int64_t nl = std::min(tile, n_lanes - first);
            const P* q = partial.data() + g * chunks * tile;
            if constexpr (Policy::kTree && kHalving) {
                std::int64_t k = 0;
                combine_span_rows<P>(n, k, nl, q, tile, combine, result, scratch.get(), 0);
            } else if constexpr (Policy::kTree) {
                auto row = [&](std::int64_t k, P* d, bool init) {
                    const P* v = q + k * tile;
                    for (std::int64_t l = 0; l < nl; ++l) {
                        d[l] = init ? v[l] : combine(d[l], v[l]);
                    }
                };
                pairwise_rows<P>(0, chunks, nl, identity, row, combine, result, scratch.get(), 0,
                                 [](std::int64_t, std::int64_t, P*) { return false; });
            } else {
                std::copy(q, q + nl, result);
                for (std::int64_t k = 1; k < chunks; ++k) {
                    for (std::int64_t l = 0; l < nl; ++l) {
                        result[l] = combine(result[l], q[k * tile + l]);
                    }
                }
            }
            std::int64_t index = outer_index(o) + first * lane_index_step;
            for (std::int64_t l = 0; l < nl; ++l) {
                emit(index + l * lane_index_step, result[l]);
            }
        });
    }
}

/**
 * Partial results of an earlier pass as the source of the next one. `lift(value, i)` adapts a
 * partial at position i of the axis (argmin and argmax turn the index within the inner axes into
 * a flat index).
 */
template <class Base>
struct Merge {
    using P = typename Base::P;
    static constexpr int kOperands = 1;
    static constexpr bool kTree = Base::kTree;
    static constexpr bool kHalving = halving_v<Base>;
    const Base& base;
    std::int64_t inner;

    P identity() const { return base.identity(); }
    P combine(const P& a, const P& b) const { return base.combine(a, b); }
    P lift(const P& v, std::int64_t i) const {
        if constexpr (requires { base.lift(v, i, inner); }) {
            return base.lift(v, i, inner);
        } else {
            (void)i;
            return v;
        }
    }
    P line(const Ptrs<1>& p, const Steps<1>& s, std::int64_t lo, std::int64_t n) const {
        return with_loader<P>(p[0], s[0], [&](auto at) {
            if constexpr (kTree) {
                return pairwise<P>(
                    0, n, identity(), [&](std::int64_t i) { return lift(at(i), lo + i); },
                    [this](const P& a, const P& b) { return combine(a, b); });
            } else {
                P acc = lift(at(0), lo);
                for (std::int64_t i = 1; i < n; ++i) {
                    acc = combine(acc, lift(at(i), lo + i));
                }
                return acc;
            }
        });
    }
    void row(const Ptrs<1>& p, const Steps<1>& s, std::int64_t i, std::int64_t nl, P* dst,
             bool init) const {
        with_loader<P>(p[0], s[0], [&](auto at) {
            for (std::int64_t l = 0; l < nl; ++l) {
                P v = lift(at(l), i);
                dst[l] = init ? v : combine(dst[l], v);
            }
            return 0;
        });
    }
};

/** C-order strides of `shape` for elements of `itemsize` bytes. */
inline Shape c_strides(const Shape& shape, std::int64_t itemsize) {
    Shape s(shape.size());
    std::int64_t step = itemsize;
    for (std::size_t d = shape.size(); d-- > 0;) {
        s[d] = step;
        step *= shape[d];
    }
    return s;
}

/**
 * Reduce the axes `axes` (sorted, at least one) of `src`: the last axis first, then each earlier
 * one over the partial results. emit(index, partial) receives the C-order index over the
 * remaining axes.
 */
template <class Policy, class Emit>
void reduce_axes(const Source<Policy::kOperands>& src, const AxisList& axes, const Policy& policy,
                 const Emit& emit) {
    using P = typename Policy::P;
    if (axes.size() == 1) {
        run_pass(src, axes[0], policy, emit);
        return;
    }
    Shape shape = src.shape;
    auto drop = [&shape](int a) {
        shape.erase(shape.begin() + a);
    };
    std::int64_t remaining = 1;
    for (std::size_t d = 0; d < shape.size(); ++d) {
        if (static_cast<int>(d) != axes.back()) {
            remaining *= shape[d];
        }
    }
    std::vector<P> buffer(static_cast<std::size_t>(remaining));
    run_pass(src, axes.back(), policy,
             [&](std::int64_t i, const P& v) { buffer[static_cast<std::size_t>(i)] = v; });
    std::int64_t inner = shape[static_cast<std::size_t>(axes.back())];
    drop(axes.back());
    Merge<Policy> merge{policy, 1};
    for (std::size_t j = axes.size() - 1; j-- > 0;) {
        Source<1> s;
        s.shape = shape;
        s.base[0] = reinterpret_cast<const char*>(buffer.data());
        s.strides[0] = c_strides(shape, static_cast<std::int64_t>(sizeof(P)));
        merge.inner = inner;
        int a = axes[j];
        std::int64_t extent = shape[static_cast<std::size_t>(a)];
        if (j == 0) {
            run_pass(s, a, merge, emit);
            return;
        }
        std::vector<P> next(buffer.size() / static_cast<std::size_t>(extent));
        run_pass(s, a, merge,
                 [&](std::int64_t i, const P& v) { next[static_cast<std::size_t>(i)] = v; });
        buffer = std::move(next);
        inner *= extent;
        drop(a);
    }
}

/** Where results go: a C-contiguous fresh array or a strided `out`, over the kept axes. */
struct Target {
    char* base = nullptr;
    Shape shape;
    Shape strides;
    std::int64_t itemsize = 0;
    bool contiguous = true;

    char* at(std::int64_t index) const {
        if (contiguous) {
            return base + index * itemsize;
        }
        char* p = base;
        for (std::size_t d = shape.size(); d-- > 0;) {
            p += (index % shape[d]) * strides[d];
            index /= shape[d];
        }
        return p;
    }

    template <class V>
    void put(std::int64_t index, V v) const {
        std::memcpy(at(index), &v, sizeof(V));
    }
};

/** Conditions found while reducing, turned into errors after the parallel work. */
struct Outcome {
    /** A line without values after nan="omit". */
    std::atomic<bool> omitted_all{false};
    /** The (weighted) count of observations is not above ddof. */
    std::atomic<bool> too_few{false};
    /** Some result is nan, so the input may hold nan (checked under nan="raise"). */
    std::atomic<bool> maybe_nan{false};
};

/** One reduction to run: the input, the axes and where the results go. */
struct Job {
    Source<1> x;            ///< The input.
    AxisList axes;          ///< Reduced axes, sorted; extents of 1 dropped while others remain.
    std::int64_t count = 0; ///< Elements per result.
    Shape kept;             ///< Extents of the kept axes, in order.
    std::int64_t outputs = 0;
    bool omit = false;
    std::int64_t ddof = 0;
    const char* weights = nullptr; ///< float64 weights broadcast to x, or null.
    Shape weight_strides;
    Target target;
};

/**
 * Strides over the input's axes of an array of `itemsize`-byte values laid out in C order over the
 * kept axes (zero along reduced axes): a per-result operand, such as a mean, for a second pass.
 */
inline Shape result_strides(const Job& job, std::int64_t itemsize) {
    Shape s(job.x.shape.size(), 0);
    SmallVector<bool, kInlineDims> reduced(job.x.shape.size(), false);
    for (int a : job.axes) {
        reduced[static_cast<std::size_t>(a)] = true;
    }
    std::int64_t step = itemsize;
    for (std::size_t d = s.size(); d-- > 0;) {
        if (!reduced[d]) {
            s[d] = step;
            step *= job.x.shape[d];
        }
    }
    return s;
}

/** Var, Std and LogSumExp (reduce_moments.cpp). */
template <class T>
void reduce_moments(bool log_sum_exp, bool std_dev, const Job& job, Outcome& outcome);

} // namespace pyst::reduce_detail
