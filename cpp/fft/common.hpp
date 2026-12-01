// SPDX-License-Identifier: MIT
/**
 * @file
 * The axis driver shared by the transforms (docs/design/fft.md section 1): contiguous rows along
 * the last axis, blocks of interleaved lines along any axis, parallel blocks, norm factors.
 * Internal to cpp/fft.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "array/iterate.hpp"
#include "array/ndarray.hpp"
#include "base/thread_pool.hpp"
#include "base/workspace.hpp"
#include "fft/fft.hpp"

namespace pyst::fft::detail {

inline bool is_single(DType d) {
    return d == DType::Float32 || d == DType::Complex64;
}

inline bool is_complex(DType d) {
    return d == DType::Complex64 || d == DType::Complex128;
}

/** The rows of x along its last axis as a C-contiguous array of dtype d whose last axis has
 * length n (truncated, or padded with zeros): x itself when it already is one. */
NDArray last_rows(const NDArray& x, std::int64_t n, DType d);

/** x as a C-contiguous array of dtype d: x itself when it already is one. */
NDArray contiguous_as(const NDArray& x, DType d);

/** The shape of x with the length of `axis` set to n. */
Shape with_length(const NDArray& x, int axis, std::int64_t n);

/** The factor that a transform of length n in direction `inverse` multiplies by under `norm`. */
double norm_factor(Norm norm, std::int64_t n, bool inverse);

/** fft or ifft over the axes; with `owned`, x is a temporary that may be overwritten. */
NDArray complex_axes(const NDArray& x, const AxesSpec& spec, Norm norm, bool inverse, bool owned);

/** The full transform (fft, or ifft for `inverse`) of length n of real x along `axis`, by the
 * real plan of precision `real` and conjugate symmetry, scaled by `factor`: complex of the
 * matching precision. */
NDArray real_to_complex(const NDArray& x, int axis, std::int64_t n, bool inverse, double factor,
                        DType real);

/** The fewest values of a parallel block of a pass (one block below kSerialElements values in
 * all): waking the pool costs 10 to 40 microseconds, the time of a pass over 2^14 to 2^16
 * values. */
inline constexpr std::int64_t kMinBlockValues = std::int64_t{1} << 13;

/** Lines per parallel block: about four blocks per thread, each of kMinBlockValues to
 * kBlockElements values (one block below kSerialElements values in all). Every caller
 * transforms its lines independently, so the blocks may follow the thread count. */
inline std::int64_t lines_per_block(std::int64_t count, std::int64_t values_per_line) {
    std::int64_t v = std::max<std::int64_t>(values_per_line, 1);
    if (count * v < kSerialElements) {
        return std::max<std::int64_t>(count, 1);
    }
    std::int64_t want = independent_blocks(4);
    std::int64_t per = std::min((count + want - 1) / want, kBlockElements / v);
    return std::max<std::int64_t>({per, (kMinBlockValues + v - 1) / v, 1});
}

/** Run f(begin, end) over [0, count) in parallel ranges: the elementwise passes over one long
 * row (scaling, separation, symmetry), whose values are each computed alone. */
template <class F>
void each_range(std::int64_t count, F f) {
    if (count < kSerialElements) {
        f(std::int64_t{0}, count);
        return;
    }
    std::int64_t want = independent_blocks(4);
    std::int64_t per = std::max((count + want - 1) / want, kMinBlockValues);
    parallel_blocks(
        count, per, [&](std::int64_t, std::int64_t begin, std::int64_t end) { f(begin, end); }, 0);
}

/** Run f(row index) for every one of `count` rows, in parallel blocks of rows. Rows are
 * transformed independently, so the blocks may follow the thread count. */
template <class F>
void each_row(std::int64_t count, std::int64_t n, F f) {
    if (count == 0 || n == 0) {
        return;
    }
    parallel_blocks(
        count, lines_per_block(count, n),
        [&](std::int64_t, std::int64_t begin, std::int64_t end) {
            for (std::int64_t r = begin; r < end; ++r) {
                f(r);
            }
        },
        0);
}

/**
 * A C-contiguous array seen as lines along one axis: `outer` blocks (the product of the earlier
 * axes) of `length` values along the axis, each `inner` apart (the product of the later axes).
 * Line (o, c) starts at o length inner + c.
 */
struct Lines {
    std::int64_t outer;
    std::int64_t length;
    std::int64_t inner;
};

inline Lines lines_of(const Shape& shape, int axis) {
    Lines g{1, shape[static_cast<std::size_t>(axis)], 1};
    for (int i = 0; i < static_cast<int>(shape.size()); ++i) {
        if (i < axis) {
            g.outer *= shape[static_cast<std::size_t>(i)];
        } else if (i > axis) {
            g.inner *= shape[static_cast<std::size_t>(i)];
        }
    }
    return g;
}

/** Lines at least this many values apart (a megabyte of complex128 values) are copied first at
 * any thread count (copy_first). */
inline constexpr std::int64_t kCopyFirstInner = std::int64_t{1} << 16;

/**
 * Whether a transform along an axis other than the last, from the caller's array into a new
 * result of the same shape, copies the input into the result and transforms that in place
 * (results are the same either way). Its blocks of lines would otherwise write the fresh pages of
 * the result a few values at a time, `inner` values apart, and the page faults of that pattern
 * cost more than the copy: at one thread 2.9 against 3.3 ms for 1024 x 1024 complex128 values
 * along axis 0 and 95 to 103 against 112 to 117 ms for 256^3 along all axes, at ten threads 16
 * against 17 ms for 256^3; but at ten threads 7.7 against 6.6 ms for 8192 x 1024 along axis 0,
 * where the faults are spread over the threads.
 */
inline bool copy_first(const Lines& g) {
    return g.inner > 1 && (num_threads() == 1 || g.inner >= kCopyFirstInner);
}

/** Copy `bytes` bytes from `from` to `to` (which do not overlap) in parallel blocks. */
inline void copy_bytes(const char* from, char* to, std::int64_t bytes) {
    parallel_blocks(bytes, std::int64_t{1} << 20,
                    [&](std::int64_t, std::int64_t b0, std::int64_t b1) {
                        std::memcpy(to + b0, from + b0, static_cast<std::size_t>(b1 - b0));
                    });
}

/**
 * Up to `width` neighbouring lines transformed together: lines of one outer block that follow
 * each other in memory (inner > 1), or whole rows (inner = 1). Line b of the block starts at
 * start + b step, and its values are `inner` apart, with start and step given for an array
 * whose axis has length `length`.
 */
struct LineBlock {
    std::int64_t o;     // the outer block, or the first row when inner = 1
    std::int64_t c;     // the first line within the outer block
    std::int64_t width; // the number of lines

    std::int64_t start(const Lines& g, std::int64_t length) const {
        return g.inner == 1 ? o * length : o * length * g.inner + c;
    }
    static std::int64_t step(const Lines& g, std::int64_t length) {
        return g.inner == 1 ? length : 1;
    }
};

/**
 * The number of lines per block for transforms of length n over values of `bytes` bytes: enough
 * that each value position of the block is a whole cache line or more, few enough that the
 * interleaved buffers of the block stay in the core's cache.
 */
inline std::int64_t line_width(const Lines& g, std::int64_t n, std::int64_t bytes) {
    constexpr std::int64_t kMaxLines = 32;
    // Short whole rows (inner = 1) run fastest in buffers of a few kilobytes (16 rows of 16
    // complex values: 10 against 18 ms for 2^19 rows with 32).
    if (g.inner == 1) {
        return std::clamp<std::int64_t>(
            (std::int64_t{1} << 12) / (std::max<std::int64_t>(n, 1) * bytes), 4, kMaxLines);
    }
    // Lines along another axis take buffers of up to 2 MB at one thread. When threads share the
    // second-level cache, buffers of 128 kB (the first-level cache) but at least one 128-byte
    // cache line per value position keep their working sets apart and the blocks many enough
    // to balance (ten threads, 8192 rows of 1024 values along axis 0: complex FFT 5.4 against
    // 9.4 ms with 8 lines rather than 32, DCT-II 4.1 against 5.4 ms with 16).
    std::int64_t line = std::max<std::int64_t>(n, 1) * bytes;
    std::int64_t w = num_threads() > 1
                         ? std::max<std::int64_t>((std::int64_t{1} << 17) / line, 128 / bytes)
                         : (std::int64_t{1} << 21) / line;
    return std::min(std::clamp<std::int64_t>(w, 4, kMaxLines), g.inner);
}

/** Run f(block) for every block of `width` lines of g, in parallel groups of blocks whose size
 * may follow the thread count (each line is transformed on its own, so results do not depend on
 * the grouping or on the width). */
template <class F>
void each_line_block(const Lines& g, std::int64_t width, std::int64_t n, F f) {
    std::int64_t lines = g.outer * g.inner;
    if (lines == 0 || n == 0) {
        return;
    }
    std::int64_t chunks = g.inner == 1 ? 1 : (g.inner + width - 1) / width;
    std::int64_t blocks = g.inner == 1 ? (g.outer + width - 1) / width : g.outer * chunks;
    std::int64_t per = lines_per_block(blocks, n * width);
    std::int64_t groups = (blocks + per - 1) / per;
    parallel_for(groups, [&](std::int64_t group) {
        for (std::int64_t i = group * per; i < std::min(blocks, (group + 1) * per); ++i) {
            LineBlock b{};
            if (g.inner == 1) {
                b.o = i * width;
                b.c = 0;
                b.width = std::min(width, g.outer - b.o);
            } else {
                b.o = i / chunks;
                b.c = (i % chunks) * width;
                b.width = std::min(width, g.inner - b.c);
            }
            f(b);
        }
    });
}

/**
 * Copy the first `rows` values of each line of a block of `src` (whose axis has length `have`)
 * into `buf`, interleaved: value j of line b at buf[j w + b]. Values past `have` are zero; with
 * `reverse`, value j comes from position rows - 1 - j.
 */
template <class E>
void gather(const E* src, const Lines& g, std::int64_t have, const LineBlock& b, std::int64_t rows,
            E* buf, bool reverse = false) {
    const E* base = src + b.start(g, have);
    std::int64_t step = LineBlock::step(g, have);
    std::int64_t w = b.width;
    std::int64_t keep = std::min(rows, have);
    if (step != 1) {
        // Whole rows: each is read in order, one stream at a time.
        for (std::int64_t l = 0; l < w; ++l) {
            const E* line = base + l * step;
            for (std::int64_t j = 0; j < keep; ++j) {
                buf[(reverse ? rows - 1 - j : j) * w + l] = line[j];
            }
        }
    } else {
        for (std::int64_t j = 0; j < keep; ++j) {
            E* row = buf + (reverse ? rows - 1 - j : j) * w;
            const E* from = base + j * g.inner;
            for (std::int64_t l = 0; l < w; ++l) {
                row[l] = from[l];
            }
        }
    }
    for (std::int64_t j = keep; j < rows; ++j) {
        E* row = buf + (reverse ? rows - 1 - j : j) * w;
        std::fill(row, row + w, E(0));
    }
}

/** Write the interleaved values buf[k w + b] for k < rows into the lines of a block of `dst`
 * (whose axis has length `rows`), each passed through value(k, v). */
template <class E, class V>
void scatter(const E* buf, E* dst, const Lines& g, std::int64_t rows, const LineBlock& b, V value) {
    E* base = dst + b.start(g, rows);
    std::int64_t step = LineBlock::step(g, rows);
    std::int64_t w = b.width;
    if (step != 1) {
        // Whole rows: each is written in order, one stream at a time.
        for (std::int64_t l = 0; l < w; ++l) {
            E* line = base + l * step;
            for (std::int64_t k = 0; k < rows; ++k) {
                line[k] = value(k, buf[k * w + l]);
            }
        }
        return;
    }
    for (std::int64_t k = 0; k < rows; ++k) {
        const E* row = buf + k * w;
        E* to = base + k * g.inner;
        for (std::int64_t l = 0; l < w; ++l) {
            to[l] = value(k, row[l]);
        }
    }
}

/** scatter of the values as they are. */
template <class E>
void scatter(const E* buf, E* dst, const Lines& g, std::int64_t rows, const LineBlock& b) {
    scatter(buf, dst, g, rows, b, [](std::int64_t, E v) { return v; });
}

/** The positions in spec.axes in the order the transform runs: the last axis of the array
 * first, then the others from the end. Transforms along different axes commute; starting with
 * the contiguous rows reads the caller's array once in order and leaves only in-place passes
 * over the result. */
inline std::vector<std::size_t> last_axis_first(const AxesSpec& spec) {
    std::vector<std::size_t> order(spec.axes.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t b) { return spec.axes[a] > spec.axes[b]; });
    return order;
}

/** The transform length along spec.axes[i]: spec.n[i], or the length of that axis of x. */
inline std::int64_t length_for(const AxesSpec& spec, std::size_t i, const NDArray& x) {
    std::int64_t n = spec.n[i];
    return n < 0 ? x.shape()[static_cast<std::size_t>(spec.axes[i])] : n;
}

} // namespace pyst::fft::detail
