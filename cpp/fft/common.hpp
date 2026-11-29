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

/** Values below which a pass runs on the calling thread, and the fewest values of a parallel
 * block: waking the pool costs 10 to 40 microseconds, the time of a pass over 2^14 to 2^16
 * values. */
inline constexpr std::int64_t kSerialValues = std::int64_t{1} << 15;
inline constexpr std::int64_t kMinBlockValues = std::int64_t{1} << 13;

/** Lines per parallel block: about four blocks per thread, each of kMinBlockValues to
 * kBlockElements values (one block below kSerialValues values in all). */
inline std::int64_t lines_per_block(std::int64_t count, std::int64_t values_per_line) {
    std::int64_t v = std::max<std::int64_t>(values_per_line, 1);
    if (count * v < kSerialValues) {
        return std::max<std::int64_t>(count, 1);
    }
    std::int64_t threads = num_threads();
    std::int64_t per = std::min((count + 4 * threads - 1) / (4 * threads), kBlockElements / v);
    return std::max<std::int64_t>({per, (kMinBlockValues + v - 1) / v, 1});
}

/** Run f(begin, end) over [0, count) in parallel ranges: the elementwise passes over one long
 * row (scaling, separation, symmetry), whose values are each computed alone. */
template <class F>
void each_range(std::int64_t count, F f) {
    if (count < kSerialValues) {
        f(std::int64_t{0}, count);
        return;
    }
    std::int64_t threads = num_threads();
    std::int64_t per = std::max((count + 4 * threads - 1) / (4 * threads), kMinBlockValues);
    std::int64_t blocks = (count + per - 1) / per;
    parallel_for(blocks, [&](std::int64_t b) { f(b * per, std::min(count, (b + 1) * per)); });
}

/** Run f(row index) for every one of `count` rows, in parallel blocks of rows. Rows are
 * transformed independently, so the blocks may follow the thread count. */
template <class F>
void each_row(std::int64_t count, std::int64_t n, F f) {
    if (count == 0 || n == 0) {
        return;
    }
    std::int64_t per = lines_per_block(count, n);
    std::int64_t blocks = (count + per - 1) / per;
    parallel_for(blocks, [&](std::int64_t b) {
        for (std::int64_t r = b * per; r < std::min(count, (b + 1) * per); ++r) {
            f(r);
        }
    });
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
    constexpr std::int64_t kBufferBytes = std::int64_t{1} << 21;
    std::int64_t w = std::clamp<std::int64_t>(kBufferBytes / (std::max<std::int64_t>(n, 1) * bytes),
                                              4, kMaxLines);
    return g.inner == 1 ? w : std::min(w, g.inner);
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
    for (std::int64_t j = 0; j < keep; ++j) {
        E* row = buf + (reverse ? rows - 1 - j : j) * w;
        const E* from = base + j * g.inner;
        if (step == 1) {
            for (std::int64_t l = 0; l < w; ++l) {
                row[l] = from[l];
            }
        } else {
            for (std::int64_t l = 0; l < w; ++l) {
                row[l] = from[l * step];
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
    for (std::int64_t k = 0; k < rows; ++k) {
        const E* row = buf + k * w;
        E* to = base + k * g.inner;
        if (step == 1) {
            for (std::int64_t l = 0; l < w; ++l) {
                to[l] = value(k, row[l]);
            }
        } else {
            for (std::int64_t l = 0; l < w; ++l) {
                to[l * step] = value(k, row[l]);
            }
        }
    }
}

/** scatter with every value multiplied by f (of the real type of E) unless f is 1. */
template <class E, class T>
void scatter_scaled(const E* buf, E* dst, const Lines& g, std::int64_t rows, const LineBlock& b,
                    T f) {
    if (f == T(1)) {
        scatter(buf, dst, g, rows, b, [](std::int64_t, E v) { return v; });
    } else {
        scatter(buf, dst, g, rows, b, [f](std::int64_t, E v) { return v * f; });
    }
}

/** A thread's scratch buffer number `slot` with room for `size` values. */
template <class E, int Slot>
E* scratch(std::int64_t size) {
    thread_local std::vector<E> buffer;
    if (static_cast<std::int64_t>(buffer.size()) < size) {
        buffer.resize(static_cast<std::size_t>(size));
    }
    return buffer.data();
}

/** The transform length along spec.axes[i]: spec.n[i], or the length of that axis of x. */
inline std::int64_t length_for(const AxesSpec& spec, std::size_t i, const NDArray& x) {
    std::int64_t n = spec.n[i];
    return n < 0 ? x.shape()[static_cast<std::size_t>(spec.axes[i])] : n;
}

} // namespace pyst::fft::detail
