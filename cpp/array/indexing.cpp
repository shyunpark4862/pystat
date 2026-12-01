// SPDX-License-Identifier: MIT
/**
 * @file
 * Gather and scatter kernels for integer-array and boolean-mask indexing.
 *
 * Elements are copied as words of their item size. Work is split into blocks whose size depends
 * on the data only. A copy needs no combination of block results, so any block structure gives
 * the same bits; scatter writes each selected element once, or runs in result order on one
 * thread when the selection repeats elements, so the last value wins at any thread count.
 */

#include "array/indexing.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <utility>

#include <arm_neon.h>

#include "array/cast.hpp"
#include "array/iterate.hpp"
#include "base/error.hpp"
#include "base/thread_pool.hpp"

namespace pyst {

namespace {

template <class T>
T load(const char* p) {
    T v;
    std::memcpy(&v, p, sizeof(T));
    return v;
}

template <class T>
void store(char* p, const T& v) {
    std::memcpy(p, &v, sizeof(T));
}

/** `m ? a : b` without a branch, so random masks cost no mispredictions. */
template <class T>
T pick(bool m, T a, T b) {
    return m ? a : b;
}

Word16 pick(bool m, Word16 a, Word16 b) {
    return {m ? a.lo : b.lo, m ? a.hi : b.hi};
}

/** Add the extent to a negative index; false when the index is outside the axis. */
bool normalize(std::int64_t& v, std::int64_t extent) {
    v += v < 0 ? extent : 0;
    return static_cast<std::uint64_t>(v) < static_cast<std::uint64_t>(extent);
}

std::int64_t product(const Shape& s) {
    std::int64_t n = 1;
    for (std::int64_t e : s) {
        n *= e;
    }
    return n;
}

/** Drop extents of 1 and merge adjacent axes that are contiguous together; C order is kept. */
void merge_axes(const Shape& shape, const Shape& strides, Shape& merged_shape,
                Shape& merged_strides) {
    merged_shape.clear();
    merged_strides.clear();
    for (std::size_t d = 0; d < shape.size(); ++d) {
        if (shape[d] == 1) {
            continue;
        }
        if (!merged_shape.empty() && merged_strides.back() == strides[d] * shape[d]) {
            merged_shape.back() *= shape[d];
            merged_strides.back() = strides[d];
        } else {
            merged_shape.push_back(shape[d]);
            merged_strides.push_back(strides[d]);
        }
    }
}

/** Element strides of an index of shape `s` broadcast to `joint` (zero on broadcast axes). */
Shape element_strides(const Shape& s, const Shape& joint) {
    Shape strides(joint.size(), 0);
    std::int64_t step = 1;
    for (std::size_t d = s.size(); d-- > 0;) {
        strides[joint.size() - s.size() + d] = s[d] == 1 ? 0 : step;
        step *= s[d];
    }
    return strides;
}

/** Position in C order over a strided shape, with its offset kept up to date. */
struct Walk {
    const Shape& shape;
    const Shape& strides;
    Shape index;
    std::int64_t offset = 0;

    Walk(const Shape& s, const Shape& t) : shape(s), strides(t), index(s.size(), 0) {}

    void seek(std::int64_t k) {
        offset = 0;
        for (std::size_t d = shape.size(); d-- > 0;) {
            index[d] = k % shape[d];
            k /= shape[d];
            offset += index[d] * strides[d];
        }
    }

    void next() {
        for (std::size_t d = shape.size(); d-- > 0;) {
            offset += strides[d];
            if (++index[d] < shape[d]) {
                return;
            }
            offset -= strides[d] * shape[d];
            index[d] = 0;
        }
    }
};

/** Copies of the inner elements of one selected position. */
struct Inner {
    const Shape& shape; ///< Merged inner axes.
    const Shape& strides;
    std::int64_t item;

    /** Whether the inner elements form one run that can be cut anywhere. */
    bool splittable() const { return shape.size() <= 1; }

    /** Copy inner elements [j0, j1) at `src` to contiguous `dst`. */
    void gather(char* dst, const char* src, std::int64_t j0, std::int64_t j1) const {
        if (shape.empty()) {
            std::memcpy(dst, src, static_cast<std::size_t>(item));
        } else if (shape.size() == 1 && strides[0] == item) {
            std::memcpy(dst, src + j0 * item, static_cast<std::size_t>((j1 - j0) * item));
        } else if (shape.size() == 1) {
            for (std::int64_t j = j0; j < j1; ++j) {
                std::memcpy(dst + (j - j0) * item, src + j * strides[0],
                            static_cast<std::size_t>(item));
            }
        } else {
            Walk w(shape, strides);
            w.seek(j0);
            for (std::int64_t j = j0; j < j1; ++j, w.next()) {
                std::memcpy(dst + (j - j0) * item, src + w.offset, static_cast<std::size_t>(item));
            }
        }
    }

    /** Write inner elements [j0, j1) at `dst` from contiguous `src`, or from one `src` element. */
    void scatter(char* dst, const char* src, bool scalar, std::int64_t j0, std::int64_t j1) const {
        std::int64_t step = scalar ? 0 : item;
        if (shape.empty()) {
            std::memcpy(dst, src, static_cast<std::size_t>(item));
        } else if (shape.size() == 1 && strides[0] == item && !scalar) {
            std::memcpy(dst + j0 * item, src, static_cast<std::size_t>((j1 - j0) * item));
        } else if (shape.size() == 1) {
            for (std::int64_t j = j0; j < j1; ++j) {
                std::memcpy(dst + j * strides[0], src + (j - j0) * step,
                            static_cast<std::size_t>(item));
            }
        } else {
            Walk w(shape, strides);
            w.seek(j0);
            for (std::int64_t j = j0; j < j1; ++j, w.next()) {
                std::memcpy(dst + w.offset, src + (j - j0) * step, static_cast<std::size_t>(item));
            }
        }
    }
};

/**
 * Blocks over `items` positions of `inner` elements each. Long inner runs are cut into segments
 * so that a few large positions still run in parallel. Every block writes its own elements and
 * per-block results combine exactly (first fault, lowest and highest offset), so short positions
 * are grouped by the thread count: at least two blocks per thread, of at most kBlockElements
 * elements.
 */
struct Blocks {
    std::int64_t count = 0;
    std::int64_t segments = 0; ///< Segments per position, or 0 when blocks hold whole positions.
    std::int64_t per = 1;      ///< Positions per block when segments is 0.
    std::int64_t items = 0;
    std::int64_t inner = 1;

    Blocks(std::int64_t n_items, std::int64_t n_inner, bool splittable)
        : items(n_items), inner(n_inner) {
        if (items == 0 || inner == 0) {
            return;
        }
        if (splittable && inner >= kBlockElements) {
            segments = (inner + kBlockElements - 1) / kBlockElements;
            count = items * segments;
            return;
        }
        if (items * inner < kSerialElements) {
            per = items;
        } else {
            const std::int64_t spread = (items + independent_blocks(2) - 1) / independent_blocks(2);
            per = std::max<std::int64_t>(1, std::min(kBlockElements / inner, spread));
        }
        count = (items + per - 1) / per;
    }

    /** Call `body(block, first, last, j0, j1)` for every block, in parallel. */
    template <class Body>
    void run(Body&& body) const {
        parallel_for(count, [&](std::int64_t block) {
            if (segments > 0) {
                std::int64_t item = block / segments;
                std::int64_t j0 = (block % segments) * kBlockElements;
                body(block, item, item + 1, j0, std::min(inner, j0 + kBlockElements));
            } else {
                std::int64_t first = block * per;
                body(block, first, std::min(items, first + per), std::int64_t{0}, inner);
            }
        });
    }

    /** Call `body` for the whole range on the calling thread, in order. */
    template <class Body>
    void run_in_order(Body&& body) const {
        if (count > 0) {
            body(std::int64_t{0}, std::int64_t{0}, items, std::int64_t{0}, inner);
        }
    }
};

/** The first fault in block order. */
template <class Faults>
IndexFault first_fault(const Faults& faults) {
    for (const IndexFault& f : faults) {
        if (f.found) {
            return f;
        }
    }
    return {};
}

void note(IndexFault& f, std::int64_t value, std::int64_t extent) {
    if (!f.found) {
        f = {true, value, extent};
    }
}

/** Lanes of a repeat check: contiguous ranges of positions, a number fixed by the data. */
std::int64_t lane_count(std::int64_t positions) {
    return std::clamp<std::int64_t>(positions / kBlockElements, 1, 32);
}

/**
 * Detects positions that a scatter writes more than once. The positions are split into lanes,
 * each marking a private bitmap of the possible offsets, and the bitmaps are then combined word
 * by word. No two threads write the same bitmap, and the answer does not depend on the thread
 * count.
 */
class RepeatCheck {
public:
    /**
     * Prepare for `positions` offsets of the form `low + k * step` with k in [0, span).
     * @return false when the bitmaps would cost more than writing in order.
     */
    bool start(std::int64_t low, std::int64_t step, std::int64_t span, std::int64_t positions) {
        if (step <= 0) {
            return false;
        }
        words_ = span / 64 + 1;
        // The bitmaps may take up to four times the memory of the int64 positions.
        std::int64_t budget = 4 * positions + 4096;
        if (words_ > budget) {
            return false;
        }
        // Lanes only spread the work: whether an offset repeats is the same for any split, so
        // their number may follow the thread count.
        lanes_ = std::min({lane_count(positions), budget / words_, independent_blocks(1)});
        positions_ = positions;
        low_ = low;
        step_ = step;
        bits_.assign(static_cast<std::size_t>(lanes_ * words_), 0);
        repeated_.assign(static_cast<std::size_t>(lanes_), 0);
        return true;
    }

    std::int64_t lanes() const { return lanes_; }

    /** The bitmap of lane `lane`, indexed by (offset - low) / step. */
    std::uint64_t* bits(std::int64_t lane) {
        return bits_.data() + static_cast<std::size_t>(lane * words_);
    }

    /** Record whether lane `lane` marked some offset twice itself. */
    void note(std::int64_t lane, bool repeated) {
        repeated_[static_cast<std::size_t>(lane)] |= static_cast<char>(repeated);
    }

    /** Mark `offset`, a position of lane `lane`. */
    void mark(std::int64_t lane, std::int64_t offset) {
        auto k = static_cast<std::uint64_t>((offset - low_) / step_);
        std::uint64_t bit = std::uint64_t{1} << (k & 63);
        std::uint64_t& word = bits_[static_cast<std::size_t>(lane * words_) + (k >> 6)];
        repeated_[static_cast<std::size_t>(lane)] |= (word & bit) != 0;
        word |= bit;
    }

    /** Whether some offset was marked twice, in one lane or in several. */
    bool repeated() const {
        for (char r : repeated_) {
            if (r != 0) {
                return true;
            }
        }
        constexpr std::int64_t kChunk = 4096;
        std::int64_t chunks = (words_ + kChunk - 1) / kChunk;
        std::vector<char> found(static_cast<std::size_t>(chunks), 0);
        parallel_for(lanes_ > 1 ? chunks : 0, [&](std::int64_t c) {
            std::int64_t last = std::min(words_, (c + 1) * kChunk);
            std::uint64_t clash = 0;
            for (std::int64_t w = c * kChunk; w < last; ++w) {
                std::uint64_t seen = 0;
                for (std::int64_t l = 0; l < lanes_; ++l) {
                    std::uint64_t v = bits_[static_cast<std::size_t>(l * words_ + w)];
                    clash |= seen & v;
                    seen |= v;
                }
            }
            found[static_cast<std::size_t>(c)] = clash != 0;
        });
        return std::find(found.begin(), found.end(), 1) != found.end();
    }

private:
    std::int64_t lanes_ = 1;
    std::int64_t words_ = 0;
    std::int64_t positions_ = 0;
    std::int64_t low_ = 0;
    std::int64_t step_ = 1;
    std::vector<std::uint64_t> bits_;
    std::vector<char> repeated_;
};

/** Positions [first, last) of lane `lane` out of `lanes` over `n` positions. */
std::pair<std::int64_t, std::int64_t> lane_range(std::int64_t lane, std::int64_t lanes,
                                                 std::int64_t n) {
    return {n * lane / lanes, n * (lane + 1) / lanes};
}

// The hot loops take every value as a parameter: element stores through `char*` may alias
// anything, which would otherwise make the compiler reload captured variables each iteration.

template <class T>
void take_loop(char* out, const char* origin, const std::int64_t* idx, std::int64_t first,
               std::int64_t last, std::int64_t extent, std::int64_t stride, IndexFault& f) {
    // Random reads of a source larger than the caches wait on memory; prefetching the element
    // kPrefetch positions ahead keeps more of them in flight. Only valid indices are prefetched.
    // Sources that fit the caches lose by the extra work.
    constexpr std::int64_t kPrefetch = 32;
    constexpr std::int64_t kPrefetchBytes = std::int64_t{8} << 20;
    const bool far = extent * (stride < 0 ? -stride : stride) > kPrefetchBytes;
    for (std::int64_t b = first; b < last; ++b) {
        if (far && b + kPrefetch < last) {
            std::int64_t p = idx[b + kPrefetch];
            if (static_cast<std::uint64_t>(p) < static_cast<std::uint64_t>(extent)) {
                __builtin_prefetch(origin + p * stride);
            }
        }
        std::int64_t i = idx[b];
        if (!normalize(i, extent)) [[unlikely]] {
            note(f, idx[b], extent);
            continue;
        }
        store<T>(out + b * static_cast<std::int64_t>(sizeof(T)), load<T>(origin + i * stride));
    }
}

template <class T>
void put_loop(char* origin, const std::int64_t* idx, std::int64_t first, std::int64_t last,
              std::int64_t extent, std::int64_t stride, const char* value, std::int64_t step) {
    for (std::int64_t b = first; b < last; ++b) {
        std::int64_t i = idx[b];
        normalize(i, extent);
        store<T>(origin + i * stride, load<T>(value + b * step));
    }
}

template <class T>
void offset_take_loop(char* out, const char* origin, const std::int64_t* where, std::int64_t n) {
    for (std::int64_t k = 0; k < n; ++k) {
        store<T>(out + k * static_cast<std::int64_t>(sizeof(T)), load<T>(origin + where[k]));
    }
}

template <class T>
void offset_put_loop(char* origin, const std::int64_t* where, std::int64_t n, const char* value,
                     std::int64_t step) {
    for (std::int64_t k = 0; k < n; ++k) {
        store<T>(origin + where[k], load<T>(value + k * step));
    }
}

/** Whether every index lies in [-extent, extent), without a branch per index. */
bool in_bounds(const std::int64_t* idx, std::int64_t n, std::int64_t extent) {
    bool bad = false;
    for (std::int64_t k = 0; k < n; ++k) {
        std::int64_t i = idx[k] + (idx[k] < 0 ? extent : 0);
        bad |= static_cast<std::uint64_t>(i) >= static_cast<std::uint64_t>(extent);
    }
    return !bad;
}

/** Mark each index in `bits`; returns whether one was marked already. */
bool mark_loop(const std::int64_t* idx, std::int64_t first, std::int64_t last, std::int64_t extent,
               std::uint64_t* bits) {
    std::uint64_t clash = 0;
    for (std::int64_t b = first; b < last; ++b) {
        std::int64_t i = idx[b];
        normalize(i, extent);
        auto k = static_cast<std::uint64_t>(i);
        std::uint64_t bit = std::uint64_t{1} << (k & 63);
        clash |= bits[k >> 6] & bit;
        bits[k >> 6] |= bit;
    }
    return clash != 0;
}

/** Mask elements per group of the mask loops: a group without True elements is skipped. */
constexpr std::int64_t kMaskGroup = 8;

/** Whether the kMaskGroup mask elements at `m` hold no True element. */
inline bool group_empty(const unsigned char* m) {
    return load<std::uint64_t>(reinterpret_cast<const char*>(m)) == 0;
}

/**
 * The first index from `i` on, before `n`, that does not start a run of 64 False mask elements:
 * such runs, common in a sparse mask, are passed over whole. `i` itself is kept when fewer than
 * 64 elements remain.
 */
inline std::int64_t skip_false_runs(const unsigned char* m, std::int64_t i, std::int64_t n) {
    while (i + 64 <= n &&
           vmaxvq_u8(vorrq_u8(vorrq_u8(vld1q_u8(m + i), vld1q_u8(m + i + 16)),
                              vorrq_u8(vld1q_u8(m + i + 32), vld1q_u8(m + i + 48)))) == 0) {
        i += 64;
    }
    return i;
}

/**
 * The 16 mask elements at `m` as one bit each, at bit 4k + 3 for element k: the high bit of the
 * nibble that narrowing the byte comparison by four bits gives.
 */
inline std::uint64_t mask_bits16(const unsigned char* m) {
    const uint8x16_t v = vld1q_u8(m);
    const uint8x8_t nibbles = vshrn_n_u16(vreinterpretq_u16_u8(vtstq_u8(v, v)), 4);
    return vget_lane_u64(vreinterpret_u64_u8(nibbles), 0) & 0x8888888888888888u;
}

} // namespace

std::int64_t count_true(const unsigned char* m, std::int64_t n) {
    std::int64_t i = 0;
    uint64x2_t total = vdupq_n_u64(0);
    // Byte counters take at most 255 rounds of four vectors before they are widened.
    constexpr std::int64_t kRounds = 255 * 64;
    while (i + 64 <= n) {
        const std::int64_t stop = std::min(n, i + kRounds);
        uint8x16_t c[4] = {vdupq_n_u8(0), vdupq_n_u8(0), vdupq_n_u8(0), vdupq_n_u8(0)};
        for (; i + 64 <= stop; i += 64) {
            for (int k = 0; k < 4; ++k) {
                const uint8x16_t v = vld1q_u8(m + i + 16 * k);
                c[k] = vsubq_u8(c[k], vtstq_u8(v, v));
            }
        }
        const uint16x8_t wide = vaddq_u16(vaddq_u16(vpaddlq_u8(c[0]), vpaddlq_u8(c[1])),
                                          vaddq_u16(vpaddlq_u8(c[2]), vpaddlq_u8(c[3])));
        total = vaddq_u64(total, vpaddlq_u32(vpaddlq_u16(wide)));
    }
    std::int64_t count = static_cast<std::int64_t>(vaddvq_u64(total));
    for (; i < n; ++i) {
        count += m[i] != 0;
    }
    return count;
}

namespace {

/**
 * Copy the selected elements of a block to `out` from `pos` on, `end` being the position after
 * the block's last one. Sixteen mask elements at a time: when many are True, every element is
 * stored at `pos`, which advances for True ones only, without a branch on the mask; when few
 * are, as in a sparse mask, the True ones are found from their bits and copied one by one.
 */
template <class T>
void compact_loop(char* out, const char* src, std::int64_t stride, const unsigned char* m,
                  std::int64_t n, std::int64_t pos, std::int64_t end) {
    constexpr auto kItem = static_cast<std::int64_t>(sizeof(T));
    constexpr std::int64_t kGroup = 16;
    // The fewest True elements of a group for which storing every element is cheaper.
    constexpr int kDense = 4;
    std::int64_t i = 0;
    for (; i + kGroup <= n; i += kGroup, src += kGroup * stride) {
        const std::int64_t next = skip_false_runs(m, i, n);
        src += (next - i) * stride;
        i = next;
        if (i + kGroup > n) {
            break;
        }
        std::uint64_t bits = mask_bits16(m + i);
        if (std::popcount(bits) >= kDense && pos + kGroup <= end) {
            for (std::int64_t k = 0; k < kGroup; ++k) {
                store<T>(out + pos * kItem, load<T>(src + k * stride));
                pos += m[i + k] != 0;
            }
            continue;
        }
        while (bits != 0) {
            const int k = std::countr_zero(bits) >> 2;
            store<T>(out + pos * kItem, load<T>(src + k * stride));
            ++pos;
            bits &= bits - 1;
        }
    }
    for (; i < n && pos < end; ++i, src += stride) {
        if (m[i] != 0) {
            store<T>(out + pos * kItem, load<T>(src));
            ++pos;
        }
    }
}

/** Rewrite the elements of groups with a True element, selected ones with `s`. */
template <class T>
void fill_loop(char* dst, std::int64_t stride, const unsigned char* m, std::int64_t n, T s) {
    std::int64_t i = 0;
    for (; i + kMaskGroup <= n; i += kMaskGroup, dst += kMaskGroup * stride) {
        const std::int64_t next = skip_false_runs(m, i, n);
        dst += (next - i) * stride;
        i = next;
        if (i + kMaskGroup > n) {
            break;
        }
        if (group_empty(m + i)) {
            continue;
        }
        for (std::int64_t k = 0; k < kMaskGroup; ++k) {
            char* d = dst + k * stride;
            store<T>(d, pick(m[i + k] != 0, s, load<T>(d)));
        }
    }
    for (; i < n; ++i, dst += stride) {
        store<T>(dst, pick(m[i] != 0, s, load<T>(dst)));
    }
}

template <class T>
void assign_loop(char* dst, std::int64_t stride, const unsigned char* m, std::int64_t n,
                 const char* value, std::int64_t pos, std::int64_t end) {
    constexpr auto kItem = static_cast<std::int64_t>(sizeof(T));
    std::int64_t i = 0;
    for (; i + kMaskGroup <= n && pos + kMaskGroup <= end;
         i += kMaskGroup, dst += kMaskGroup * stride) {
        const std::int64_t next = skip_false_runs(m, i, n);
        dst += (next - i) * stride;
        i = next;
        if (i + kMaskGroup > n) {
            break;
        }
        if (group_empty(m + i)) {
            continue;
        }
        for (std::int64_t k = 0; k < kMaskGroup; ++k) {
            char* d = dst + k * stride;
            const bool take = m[i + k] != 0;
            store<T>(d, pick(take, load<T>(value + pos * kItem), load<T>(d)));
            pos += take;
        }
    }
    for (; i < n && pos < end; ++i, dst += stride) {
        bool take = m[i] != 0;
        store<T>(dst, pick(take, load<T>(value + pos * kItem), load<T>(dst)));
        pos += take;
    }
}

/**
 * Blocks of a mask with `n` elements, each position holding `inner` elements: one below
 * kMaskSerial elements in all, since the mask loops pass over 16 to 64 elements per step and
 * waking the pool pays off later than for other cheap loops.
 */
std::int64_t mask_block_size(std::int64_t n, std::int64_t inner, std::int64_t parallel_size) {
    return n * inner < kMaskSerial ? std::max<std::int64_t>(n, 1) : parallel_size;
}

} // namespace

bool gather_points(char* out, const char* base, const std::int64_t* strides,
                   const std::int64_t* extents, const std::int64_t* const* index, int axes,
                   std::int64_t count, std::int64_t itemsize) {
    // Every index in range first, so that nothing is written otherwise.
    for (int d = 0; d < axes; ++d) {
        const std::int64_t* x = index[d];
        const std::int64_t extent = extents[d];
        bool bad = false;
        for (std::int64_t t = 0; t < count; ++t) {
            bad |= x[t] < -extent || x[t] >= extent;
        }
        if (bad) {
            return false;
        }
    }
    with_item_word(itemsize, [&]<class T>() {
        parallel_blocks(count, kBlockElements,
                        [&](std::int64_t, std::int64_t first, std::int64_t last) {
                            T* dst = reinterpret_cast<T*>(out);
                            for (std::int64_t t = first; t < last; ++t) {
                                std::int64_t offset = 0;
                                for (int d = 0; d < axes; ++d) {
                                    const std::int64_t i = index[d][t];
                                    offset += (i < 0 ? i + extents[d] : i) * strides[d];
                                }
                                dst[t] = load<T>(base + offset);
                            }
                        });
    });
    return true;
}

void select_masked(char* out, const char* src, std::int64_t stride, const unsigned char* mask,
                   std::int64_t n, std::int64_t count, std::int64_t itemsize) {
    with_item_word(itemsize,
                   [&]<class T>() { compact_loop<T>(out, src, stride, mask, n, 0, count); });
}

void Selection::prepare() {
    if (prepared_) {
        return;
    }
    prepared_ = true;
    inner_count_ = product(inner_shape);
    outer_count_ = product(outer_shape);
    merge_axes(inner_shape, inner_strides, inner_g_shape_, inner_g_strides_);
    merge_axes(outer_shape, outer_strides, outer_g_shape_, outer_g_strides_);
    mask_block_ =
        std::max<std::int64_t>(1, kBlockElements / std::max<std::int64_t>(inner_count_, 1));
}

const Shape& Selection::index_shape() {
    prepare();
    if (shaped_) {
        return index_shape_;
    }
    // Only masks have running counts; integer indices leave the list empty.
    for (std::size_t k = 0; k < indices.size(); ++k) {
        if (indices[k].mask) {
            mask_starts_.assign(indices.size(), {});
            break;
        }
    }
    Shape joint;
    for (std::size_t k = 0; k < indices.size(); ++k) {
        const SelectionIndex& ix = indices[k];
        if (!ix.mask) {
            joint = broadcast_shapes(joint, ix.values.shape(), "index");
            continue;
        }
        // True elements per fixed block, then their running sum in block order.
        const auto* m = reinterpret_cast<const unsigned char*>(ix.values.data());
        std::int64_t n = ix.values.size();
        std::int64_t size = mask_block_size(n, inner_count_, mask_block_);
        std::int64_t blocks = (n + size - 1) / size;
        std::vector<std::int64_t>& starts = mask_starts_[k];
        starts.assign(static_cast<std::size_t>(blocks + 1), 0);
        parallel_for(blocks, [&](std::int64_t b) {
            std::int64_t first = b * size;
            std::int64_t last = std::min(n, first + size);
            starts[static_cast<std::size_t>(b + 1)] = count_true(m + first, last - first);
        });
        std::partial_sum(starts.begin(), starts.end(), starts.begin());
        joint = broadcast_shapes(joint, {starts.back()}, "index");
    }
    index_shape_ = joint;
    index_count_ = product(joint);
    shaped_ = true;
    return index_shape_;
}

IndexFault take_along_axis(const NDArray& a, const NDArray& indices, int axis, const NDArray& out) {
    const Shape& shape = out.shape();
    const auto ax = static_cast<std::size_t>(axis);
    // The source of each result element: a's own position on the other axes (a broadcast
    // extent of 1 stays at 0), plus the index times the axis stride.
    Shape source = broadcast_strides(a, shape);
    source[ax] = 0;
    const std::int64_t extent = a.shape()[ax], stride = a.strides()[ax];
    constexpr std::int64_t kCost = 2;
    std::vector<IndexFault> faults(static_cast<std::size_t>(loop_blocks_upper_bound(shape, kCost)));
    with_item_word(a.itemsize(), [&]<class T>() {
        strided_loop<3>(
            shape, {out.data(), indices.data(), a.data()},
            {out.strides(), broadcast_strides(indices, shape), source},
            [&](std::int64_t block, const std::array<char*, 3>& p,
                const std::array<std::int64_t, 3>& s, std::int64_t n) {
                IndexFault& fault = faults[static_cast<std::size_t>(block)];
                if (fault.found) {
                    return;
                }
                for (std::int64_t i = 0; i < n; ++i) {
                    std::int64_t j = load<std::int64_t>(p[1] + i * s[1]);
                    const std::int64_t given = j;
                    if (!normalize(j, extent)) {
                        fault = {true, given, extent};
                        return;
                    }
                    store(p[0] + i * s[0], load<T>(p[2] + i * s[2] + j * stride));
                }
            },
            kCost);
    });
    for (const IndexFault& f : faults) {
        if (f.found) {
            return f;
        }
    }
    return {};
}

Shape Selection::result_shape() {
    Shape r = outer_shape;
    const Shape& joint = index_shape();
    r.insert(r.end(), joint.begin(), joint.end());
    r.insert(r.end(), inner_shape.begin(), inner_shape.end());
    return r;
}

namespace {

/** Per index of a general selection: where its values come from over the index shape. */
struct Source {
    const std::int64_t* values;
    Shape strides; ///< Element strides over the index shape.
    std::int64_t extent;
    std::int64_t stride;
    bool offsets; ///< Mask positions, which are byte offsets already.
};

/** Byte offsets of the True elements of a mask, in C order. */
std::vector<std::int64_t> mask_offsets(const SelectionIndex& ix,
                                       const std::vector<std::int64_t>& starts, std::int64_t size) {
    Shape shape, strides;
    merge_axes(ix.values.shape(), ix.mask_strides, shape, strides);
    const auto* m = reinterpret_cast<const unsigned char*>(ix.values.data());
    std::int64_t n = ix.values.size();
    std::vector<std::int64_t> out(static_cast<std::size_t>(starts.back()));
    parallel_for(static_cast<std::int64_t>(starts.size()) - 1, [&](std::int64_t b) {
        std::int64_t first = b * size;
        std::int64_t last = std::min(n, first + size);
        std::int64_t pos = starts[static_cast<std::size_t>(b)];
        Walk w(shape, strides);
        w.seek(first);
        for (std::int64_t i = first; i < last; ++i, w.next()) {
            if (m[i] != 0) {
                out[static_cast<std::size_t>(pos++)] = w.offset;
            }
        }
    });
    return out;
}

/** Offsets added by the indices at every position of the index shape, checked against bounds. */
struct IndexOffsets {
    std::vector<std::int64_t> offsets;
    std::int64_t low = 0;
    std::int64_t high = 0;
    std::int64_t step = 0; ///< Greatest common divisor of the indexed strides.
    bool any_integer = false;
    IndexFault fault;
};

IndexOffsets index_offsets(const SelectionIndices& indices,
                           const std::vector<std::vector<std::int64_t>>& mask_starts,
                           const Shape& joint, std::int64_t count, std::int64_t inner,
                           std::int64_t mask_block) {
    IndexOffsets r;
    std::vector<std::vector<std::int64_t>> positions(indices.size());
    std::vector<Source> sources;
    for (std::size_t k = 0; k < indices.size(); ++k) {
        const SelectionIndex& ix = indices[k];
        if (ix.mask) {
            positions[k] = mask_offsets(ix, mask_starts[k],
                                        mask_block_size(ix.values.size(), inner, mask_block));
            sources.push_back(
                {positions[k].data(), element_strides({mask_starts[k].back()}, joint), 0, 0, true});
            for (std::size_t d = 0; d < ix.mask_strides.size(); ++d) {
                if (ix.values.shape()[d] > 1) {
                    r.step = std::gcd(r.step, ix.mask_strides[d]);
                }
            }
        } else {
            sources.push_back({reinterpret_cast<const std::int64_t*>(ix.values.data()),
                               element_strides(ix.values.shape(), joint), ix.extent, ix.stride,
                               false});
            r.step = std::gcd(r.step, ix.stride);
            r.any_integer = true;
        }
    }
    r.offsets.resize(static_cast<std::size_t>(count));
    Blocks blocks(count, 1, false);
    std::vector<IndexFault> faults(static_cast<std::size_t>(blocks.count));
    std::vector<std::int64_t> lows(faults.size()), highs(faults.size());
    blocks.run(
        [&](std::int64_t block, std::int64_t first, std::int64_t last, std::int64_t, std::int64_t) {
            IndexFault& f = faults[static_cast<std::size_t>(block)];
            std::vector<Walk> walks;
            walks.reserve(sources.size());
            for (const Source& s : sources) {
                walks.emplace_back(joint, s.strides);
                walks.back().seek(first);
            }
            std::int64_t low = 0, high = 0;
            for (std::int64_t b = first; b < last; ++b) {
                std::int64_t offset = 0;
                for (std::size_t k = 0; k < sources.size(); ++k) {
                    std::int64_t v = sources[k].values[walks[k].offset];
                    walks[k].next();
                    if (sources[k].offsets) {
                        offset += v;
                        continue;
                    }
                    std::int64_t i = v;
                    if (!normalize(i, sources[k].extent)) {
                        note(f, v, sources[k].extent);
                        i = 0;
                    }
                    offset += i * sources[k].stride;
                }
                r.offsets[static_cast<std::size_t>(b)] = offset;
                low = b == first ? offset : std::min(low, offset);
                high = b == first ? offset : std::max(high, offset);
            }
            lows[static_cast<std::size_t>(block)] = low;
            highs[static_cast<std::size_t>(block)] = high;
        });
    r.fault = first_fault(faults);
    if (!lows.empty()) {
        r.low = *std::min_element(lows.begin(), lows.end());
        r.high = *std::max_element(highs.begin(), highs.end());
    }
    r.step = std::abs(r.step);
    return r;
}

} // namespace

IndexFault Selection::gather(const char* base, char* out, std::int64_t item) {
    index_shape();
    if (outer_count_ * index_count_ * inner_count_ == 0) {
        return {};
    }
    const char* origin = base + offset;
    Inner in{inner_g_shape_, inner_g_strides_, item};
    const std::int64_t inner = inner_count_;
    const bool alone = indices.size() == 1 && outer_count_ == 1;

    if (alone && indices[0].mask) {
        // Compaction: each block writes from its running count of True elements.
        const SelectionIndex& ix = indices[0];
        const std::vector<std::int64_t>& starts = mask_starts_[0];
        Shape shape, strides;
        merge_axes(ix.values.shape(), ix.mask_strides, shape, strides);
        const auto* m = reinterpret_cast<const unsigned char*>(ix.values.data());
        std::int64_t n = ix.values.size();
        std::int64_t size = mask_block_size(n, inner, mask_block_);
        with_item_word(item, [&]<class T>() {
            parallel_for(static_cast<std::int64_t>(starts.size()) - 1, [&](std::int64_t b) {
                std::int64_t first = b * size;
                std::int64_t last = std::min(n, first + size);
                std::int64_t pos = starts[static_cast<std::size_t>(b)];
                std::int64_t end = starts[static_cast<std::size_t>(b + 1)];
                if (inner == 1 && shape.size() == 1) {
                    compact_loop<T>(out, origin + first * strides[0], strides[0], m + first,
                                    last - first, pos, end);
                    return;
                }
                Walk w(shape, strides);
                w.seek(first);
                for (std::int64_t i = first; i < last && pos < end; ++i, w.next()) {
                    if (m[i] != 0) {
                        in.gather(out + pos * inner * item, origin + w.offset, 0, inner);
                        ++pos;
                    }
                }
            });
        });
        return {};
    }

    if (alone) {
        // One integer index: offsets are computed while copying.
        const SelectionIndex& ix = indices[0];
        const auto* idx = reinterpret_cast<const std::int64_t*>(ix.values.data());
        const std::int64_t extent = ix.extent;
        const std::int64_t stride = ix.stride;
        Blocks blocks(index_count_, inner, in.splittable());
        SmallVector<IndexFault, 16> faults(static_cast<std::size_t>(blocks.count));
        with_item_word(item, [&]<class T>() {
            blocks.run([&](std::int64_t block, std::int64_t first, std::int64_t last,
                           std::int64_t j0, std::int64_t j1) {
                IndexFault& f = faults[static_cast<std::size_t>(block)];
                if (inner == 1) {
                    take_loop<T>(out, origin, idx, first, last, extent, stride, f);
                    return;
                }
                for (std::int64_t b = first; b < last; ++b) {
                    std::int64_t i = idx[b];
                    if (!normalize(i, extent)) {
                        note(f, idx[b], extent);
                        continue;
                    }
                    in.gather(out + (b * inner + j0) * item, origin + i * stride, j0, j1);
                }
            });
        });
        return first_fault(faults);
    }

    IndexOffsets io =
        index_offsets(indices, mask_starts_, index_shape_, index_count_, inner, mask_block_);
    if (io.fault.found) {
        return io.fault;
    }
    const std::int64_t count = index_count_;
    const std::int64_t* where = io.offsets.data();
    Blocks blocks(outer_count_ * count, inner, in.splittable());
    with_item_word(item, [&]<class T>() {
        blocks.run([&](std::int64_t, std::int64_t first, std::int64_t last, std::int64_t j0,
                       std::int64_t j1) {
            Walk ow(outer_g_shape_, outer_g_strides_);
            ow.seek(first / count);
            std::int64_t b = first % count;
            for (std::int64_t t = first; t < last;) {
                // A run of positions that share one outer offset.
                std::int64_t run = std::min(last - t, count - b);
                if (inner == 1) {
                    offset_take_loop<T>(out + t * item, origin + ow.offset, where + b, run);
                } else {
                    for (std::int64_t k = 0; k < run; ++k) {
                        in.gather(out + ((t + k) * inner + j0) * item,
                                  origin + ow.offset + where[b + k], j0, j1);
                    }
                }
                t += run;
                b += run;
                if (b == count) {
                    b = 0;
                    ow.next();
                }
            }
        });
    });
    return {};
}

IndexFault Selection::scatter(char* base, const char* value, bool scalar, std::int64_t item) {
    prepare();
    char* origin = base + offset;
    Inner in{inner_g_shape_, inner_g_strides_, item};
    const std::int64_t inner = inner_count_;
    const std::int64_t step = scalar ? 0 : item;
    const bool alone = indices.size() == 1 && outer_count_ == 1;
    if (inner == 0 || outer_count_ == 0) {
        index_shape();
        return {};
    }

    if (alone && indices[0].mask) {
        // A mask selects every element at most once. A scalar needs no running count.
        const SelectionIndex& ix = indices[0];
        Shape shape, strides;
        merge_axes(ix.values.shape(), ix.mask_strides, shape, strides);
        const auto* m = reinterpret_cast<const unsigned char*>(ix.values.data());
        std::int64_t n = ix.values.size();
        std::int64_t size = mask_block_size(n, inner, mask_block_);
        std::int64_t n_blocks = (n + size - 1) / size;
        const std::vector<std::int64_t>* starts = nullptr;
        if (!scalar) {
            index_shape();
            starts = &mask_starts_[0];
        }
        with_item_word(item, [&]<class T>() {
            parallel_for(n_blocks, [&](std::int64_t b) {
                std::int64_t first = b * size;
                std::int64_t last = std::min(n, first + size);
                std::int64_t pos = scalar ? 0 : (*starts)[static_cast<std::size_t>(b)];
                if (inner == 1 && shape.size() == 1) {
                    char* dst = origin + first * strides[0];
                    if (scalar) {
                        fill_loop<T>(dst, strides[0], m + first, last - first, load<T>(value));
                    } else {
                        assign_loop<T>(dst, strides[0], m + first, last - first, value, pos,
                                       (*starts)[static_cast<std::size_t>(b + 1)]);
                    }
                    return;
                }
                Walk w(shape, strides);
                w.seek(first);
                for (std::int64_t i = first; i < last; ++i, w.next()) {
                    if (m[i] != 0) {
                        in.scatter(origin + w.offset, value + pos * inner * step, scalar, 0, inner);
                        ++pos;
                    }
                }
            });
        });
        return {};
    }

    index_shape();
    if (index_count_ == 0) {
        return {};
    }
    const std::int64_t count = index_count_;

    if (alone) {
        // One integer index: check bounds and repeats first, then write.
        const SelectionIndex& ix = indices[0];
        const auto* idx = reinterpret_cast<const std::int64_t*>(ix.values.data());
        const std::int64_t extent = ix.extent;
        const std::int64_t stride = ix.stride;
        // Bounds first, so that nothing is written when an index is outside its axis.
        Blocks check(count, 1, false);
        SmallVector<char, 64> bad(static_cast<std::size_t>(check.count), 0);
        check.run([&](std::int64_t block, std::int64_t first, std::int64_t last, std::int64_t,
                      std::int64_t) {
            bad[static_cast<std::size_t>(block)] = !in_bounds(idx + first, last - first, extent);
        });
        for (std::size_t k = 0; k < bad.size(); ++k) {
            if (bad[k] != 0) {
                IndexFault f;
                for (std::int64_t b = static_cast<std::int64_t>(k) * check.per;; ++b) {
                    std::int64_t i = idx[b];
                    if (!normalize(i, extent)) {
                        note(f, idx[b], extent);
                        return f;
                    }
                }
            }
        }
        if (inner == 1 && (count < kSerialElements || num_threads() == 1)) {
            // On one thread a write in result order is the specified result; no check needed.
            with_item_word(item, [&]<class T>() {
                put_loop<T>(origin, idx, 0, count, extent, stride, value, step);
            });
            return {};
        }
        // Blocks run in order on one thread, which is the specified result; repeats matter
        // only when blocks run concurrently and write different values (a scalar writes the
        // same bits to an element however often and in whatever order it is written).
        RepeatCheck repeats;
        const bool check_repeats = !scalar && count > 1 && num_threads() > 1;
        bool exact = !check_repeats || repeats.start(0, 1, extent, count);
        if (exact && check_repeats) {
            std::int64_t lanes = repeats.lanes();
            parallel_for(lanes, [&](std::int64_t lane) {
                auto [first, last] = lane_range(lane, lanes, count);
                repeats.note(lane, mark_loop(idx, first, last, extent, repeats.bits(lane)));
            });
        }
        Blocks blocks(count, inner, in.splittable());
        auto body = [&](std::int64_t, std::int64_t first, std::int64_t last, std::int64_t j0,
                        std::int64_t j1) {
            with_item_word(item, [&]<class T>() {
                if (inner == 1) {
                    put_loop<T>(origin, idx, first, last, extent, stride, value, step);
                    return;
                }
                for (std::int64_t b = first; b < last; ++b) {
                    std::int64_t i = idx[b];
                    normalize(i, extent);
                    in.scatter(origin + i * stride, value + (b * inner + j0) * step, scalar, j0,
                               j1);
                }
            });
        };
        if (!exact || repeats.repeated()) {
            blocks.run_in_order(body);
        } else {
            blocks.run(body);
        }
        return {};
    }

    IndexOffsets io = index_offsets(indices, mask_starts_, index_shape_, count, inner, mask_block_);
    if (io.fault.found) {
        return io.fault;
    }
    const std::int64_t* where = io.offsets.data();
    bool in_order = false;
    if (io.any_integer && !scalar && count > 1 && num_threads() > 1) {
        // Equal offsets are the only way two positions reach the same elements; a scalar writes
        // the same bits whatever the order.
        RepeatCheck repeats;
        if (io.step == 0 ||
            !repeats.start(io.low, io.step, (io.high - io.low) / io.step + 1, count)) {
            in_order = true;
        } else {
            std::int64_t lanes = repeats.lanes();
            parallel_for(lanes, [&](std::int64_t lane) {
                auto [first, last] = lane_range(lane, lanes, count);
                for (std::int64_t b = first; b < last; ++b) {
                    repeats.mark(lane, where[b]);
                }
            });
            in_order = repeats.repeated();
        }
    }
    Blocks blocks(outer_count_ * count, inner, in.splittable());
    auto body = [&](std::int64_t, std::int64_t first, std::int64_t last, std::int64_t j0,
                    std::int64_t j1) {
        with_item_word(item, [&]<class T>() {
            Walk ow(outer_g_shape_, outer_g_strides_);
            ow.seek(first / count);
            std::int64_t b = first % count;
            for (std::int64_t t = first; t < last;) {
                std::int64_t run = std::min(last - t, count - b);
                if (inner == 1) {
                    offset_put_loop<T>(origin + ow.offset, where + b, run, value + t * step, step);
                } else {
                    for (std::int64_t k = 0; k < run; ++k) {
                        in.scatter(origin + ow.offset + where[b + k],
                                   value + ((t + k) * inner + j0) * step, scalar, j0, j1);
                    }
                }
                t += run;
                b += run;
                if (b == count) {
                    b = 0;
                    ow.next();
                }
            }
        });
    };
    if (in_order) {
        blocks.run_in_order(body);
    } else {
        blocks.run(body);
    }
    return {};
}

/** For each pattern of eight flags, the positions of its set flags, in order. */
constexpr std::array<std::array<std::uint8_t, 8>, 256> kSetBits = [] {
    std::array<std::array<std::uint8_t, 8>, 256> t{};
    for (unsigned m = 0; m < 256; ++m) {
        unsigned c = 0;
        for (unsigned b = 0; b < 8; ++b) {
            if (m & (1U << b)) {
                t[m][c++] = static_cast<std::uint8_t>(b);
            }
        }
    }
    return t;
}();

std::vector<NDArray> nonzero(const NDArray& x) {
    NDArray flags = x;
    if (x.dtype() != DType::Bool || !x.c_contiguous()) {
        WarningFlags ignored;
        flags = cast(x, DType::Bool, ignored);
    }
    const auto* p = reinterpret_cast<const std::uint8_t*>(flags.data());
    const std::int64_t n = flags.size();
    const auto nd = static_cast<std::size_t>(std::max(1, x.ndim()));
    const Shape shape = x.ndim() == 0 ? Shape{1} : x.shape();
    const std::int64_t row = shape[nd - 1];
    const std::int64_t blocks = (n + kBlockElements - 1) / kBlockElements;
    std::vector<std::int64_t> starts(static_cast<std::size_t>(blocks) + 1, 0);
    const bool parallel = n >= kSerialElements;
    auto count = [&](std::int64_t b) {
        const std::int64_t first = b * kBlockElements, last = std::min(n, first + kBlockElements);
        std::int64_t c = 0;
        for (std::int64_t k = first; k < last; ++k) {
            c += p[k];
        }
        starts[static_cast<std::size_t>(b) + 1] = c;
    };
    if (parallel) {
        parallel_for(blocks, count);
    } else {
        for (std::int64_t b = 0; b < blocks; ++b) {
            count(b);
        }
    }
    std::partial_sum(starts.begin(), starts.end(), starts.begin());
    const std::int64_t total = starts.back();
    std::vector<NDArray> out;
    std::vector<std::int64_t*> dst;
    for (std::size_t d = 0; d < nd; ++d) {
        out.push_back(NDArray::allocate(DType::Int64, {total}));
        dst.push_back(reinterpret_cast<std::int64_t*>(out.back().data()));
    }
    auto place = [&](std::int64_t b) {
        const std::int64_t first = b * kBlockElements;
        std::int64_t pos = starts[static_cast<std::size_t>(b)];
        const std::int64_t end = starts[static_cast<std::size_t>(b) + 1];
        if (pos == end) {
            return;
        }
        // Past the block's last nonzero element every write would land on the next block's first
        // position, so the walk stops there.
        std::int64_t last = std::min(n, first + kBlockElements);
        while (p[last - 1] == 0) {
            --last;
        }
        if (nd == 1) {
            std::int64_t* o = dst[0];
            std::int64_t k = first;
            // Eight flags at a time: their bit pattern selects the offsets of the set flags from
            // a table, and eight indices are stored while that cannot reach past the block.
            const int8x8_t shifts = {0, 1, 2, 3, 4, 5, 6, 7};
            for (; k + 8 <= last && pos + 8 <= end; k += 8) {
                uint8x8_t v = vshl_u8(vld1_u8(p + k), shifts);
                const unsigned bits = vaddv_u8(v);
                const std::uint8_t* t = kSetBits[bits].data();
                const int64x2_t base = vdupq_n_s64(k);
                uint16x8_t wide = vmovl_u8(vld1_u8(t));
                uint32x4_t low = vmovl_u16(vget_low_u16(wide)),
                           high = vmovl_u16(vget_high_u16(wide));
                std::int64_t* q = o + pos;
                vst1q_s64(q, vaddq_s64(base, vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(low)))));
                vst1q_s64(q + 2,
                          vaddq_s64(base, vreinterpretq_s64_u64(vmovl_u32(vget_high_u32(low)))));
                vst1q_s64(q + 4,
                          vaddq_s64(base, vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(high)))));
                vst1q_s64(q + 6,
                          vaddq_s64(base, vreinterpretq_s64_u64(vmovl_u32(vget_high_u32(high)))));
                pos += std::popcount(bits);
            }
            for (; k < last; ++k) {
                o[pos] = k;
                pos += p[k];
            }
            return;
        }
        // Runs along the last axis: the outer coordinates are constant within a run.
        Shape index(nd, 0);
        std::int64_t rest = first;
        for (std::size_t d = nd; d-- > 0;) {
            index[d] = rest % shape[d];
            rest /= shape[d];
        }
        std::int64_t k = first;
        while (k < last) {
            const std::int64_t j0 = index[nd - 1];
            const std::int64_t run = std::min(row - j0, last - k);
            std::int64_t* o = dst[nd - 1];
            for (std::int64_t j = 0; j < run; ++j) {
                for (std::size_t d = 0; d + 1 < nd; ++d) {
                    dst[d][pos] = index[d];
                }
                o[pos] = j0 + j;
                pos += p[k + j];
            }
            k += run;
            index[nd - 1] = 0;
            for (std::size_t d = nd - 1; d-- > 0;) {
                if (++index[d] < shape[d]) {
                    break;
                }
                index[d] = 0;
            }
        }
    };
    if (parallel) {
        parallel_for(blocks, place);
    } else {
        for (std::int64_t b = 0; b < blocks; ++b) {
            place(b);
        }
    }
    return out;
}

namespace {

/** Each of the `n` elements at `s` written C times in a row from `d`. */
template <int C, class W>
void repeat_each(const W* s, W* d, std::int64_t n) {
    for (std::int64_t i = 0; i < n; ++i) {
        const W v = s[i];
        for (int k = 0; k < C; ++k) {
            d[i * C + k] = v;
        }
    }
}

/** Words a run of the counted repeat stores whatever its count, so short runs do not branch. */
inline constexpr std::int64_t kRepeatSpan = 4;

} // namespace

NDArray repeat(const NDArray& x, int axis, const std::int64_t* counts, std::int64_t uniform,
               std::int64_t total) {
    Shape shape = x.shape();
    const auto ax = static_cast<std::size_t>(axis);
    const std::int64_t n = shape[ax];
    shape[ax] = total;
    NDArray out = NDArray::allocate(x.dtype(), shape);
    const std::int64_t size = out.size();
    if (size == 0) {
        return out;
    }
    const NDArray src = x.c_contiguous() ? x : x.copy();
    std::int64_t outer = 1, inner = 1;
    for (std::size_t d = 0; d < shape.size(); ++d) {
        if (d < ax) {
            outer *= shape[d];
        } else if (d > ax) {
            inner *= shape[d];
        }
    }
    // Lines are the source elements, or rows of `inner` elements, along the axis; their outputs
    // follow each other without gaps, so a block of lines writes one range of the result.
    const std::int64_t lines = outer * n;
    with_item_word(out.itemsize(), [&]<class W>() {
        const W* s = reinterpret_cast<const W*>(src.data());
        W* o = reinterpret_cast<W*>(out.data());
        // Lines [begin, end), written from d.
        auto run = [&](std::int64_t begin, std::int64_t end, W* d) {
            const W* from = s + begin * inner;
            const std::int64_t m = end - begin;
            if (counts == nullptr && inner == 1) {
                switch (uniform) {
                case 1:
                    std::memcpy(d, from, static_cast<std::size_t>(m) * sizeof(W));
                    return;
                case 2:
                    repeat_each<2>(from, d, m);
                    return;
                case 3:
                    repeat_each<3>(from, d, m);
                    return;
                case 4:
                    repeat_each<4>(from, d, m);
                    return;
                default:
                    for (std::int64_t l = 0; l < m; ++l) {
                        std::fill_n(d + l * uniform, uniform, from[l]);
                    }
                    return;
                }
            }
            std::int64_t i = begin % n;
            if (inner == 1) {
                // A run of at most kRepeatSpan words stores that many and advances by its count.
                // The last lines, whose stores could pass the range of these lines, are written
                // exactly.
                std::int64_t safe = m, room = 0;
                while (safe > 0 && room < kRepeatSpan) {
                    --safe;
                    room += counts[(i + safe) % n];
                }
                std::int64_t l = 0;
                while (l < safe) {
                    const std::int64_t stop = std::min(safe, l + n - i);
                    const std::int64_t* c = counts + i;
                    const W* v = from + l;
                    for (std::int64_t j = 0; j < stop - l; ++j) {
                        if (c[j] <= kRepeatSpan) {
                            for (std::int64_t k = 0; k < kRepeatSpan; ++k) {
                                d[k] = v[j];
                            }
                        } else {
                            std::fill_n(d, c[j], v[j]);
                        }
                        d += c[j];
                    }
                    l = stop;
                    i = (begin + l) % n;
                }
                for (; l < m; ++l) {
                    const std::int64_t c = counts[(begin + l) % n];
                    std::fill_n(d, c, from[l]);
                    d += c;
                }
                return;
            }
            const auto bytes = static_cast<std::size_t>(inner) * sizeof(W);
            for (std::int64_t l = 0; l < m; ++l) {
                const std::int64_t c = counts != nullptr ? counts[i] : uniform;
                for (std::int64_t k = 0; k < c; ++k) {
                    std::memcpy(d, from, bytes);
                    d += inner;
                }
                from += inner;
                i = i + 1 == n ? 0 : i + 1;
            }
        };
        if (size < kSerialElements) {
            run(0, lines, o);
            return;
        }
        std::vector<std::int64_t> starts;
        if (counts != nullptr) {
            starts.resize(static_cast<std::size_t>(n) + 1);
            for (std::int64_t i = 0; i < n; ++i) {
                starts[static_cast<std::size_t>(i) + 1] =
                    starts[static_cast<std::size_t>(i)] + counts[i];
            }
        }
        auto position = [&](std::int64_t l) {
            const std::int64_t q = l / n, i = l - q * n;
            const std::int64_t first =
                counts != nullptr ? starts[static_cast<std::size_t>(i)] : i * uniform;
            return (q * total + first) * inner;
        };
        const std::int64_t per = std::max<std::int64_t>(1, kBlockElements * lines / size);
        parallel_for((lines + per - 1) / per, [&](std::int64_t b) {
            const std::int64_t begin = b * per, end = std::min(lines, begin + per);
            run(begin, end, o + position(begin));
        });
    });
    return out;
}

namespace {

/**
 * c[k] = v % e and q[k] = v / e for v = from[k], k < n, with 0 <= v < 2^50: a vector form where
 * integer division has none. v and e convert to float64 exactly. The quotient is the floor of
 * (v + 1/2) / e, whose fraction lies in [1/(2e), 1 - 1/(2e)]; computed as one fused v (1/e) +
 * 1/(2e) from the rounded constants, its relative error is below 2^-51, an absolute error below
 * 2^50 / e 2^-51 = 1/(2e), so the floor is exact. The remainder v - q e is exact in one fused
 * operation. `from` and `q` are the same array or do not overlap; each pair is read before its
 * results are stored.
 */
void divide_exact(const std::int64_t* from, std::int64_t* c, std::int64_t* q, std::int64_t n,
                  std::int64_t e) {
    const auto ed = static_cast<double>(e);
    const double inverse = 1.0 / ed, half = 0.5 / ed;
    const float64x2_t ev = vdupq_n_f64(ed), iv = vdupq_n_f64(inverse), hv = vdupq_n_f64(half);
    std::int64_t k = 0;
    for (; k + 2 <= n; k += 2) {
        const float64x2_t v = vcvtq_f64_s64(vld1q_s64(from + k));
        const float64x2_t qd = vrndmq_f64(vfmaq_f64(hv, v, iv));
        vst1q_s64(c + k, vcvtq_s64_f64(vfmsq_f64(v, qd, ev)));
        vst1q_s64(q + k, vcvtq_s64_f64(qd));
    }
    for (; k < n; ++k) {
        const auto v = static_cast<double>(from[k]);
        const double qd = std::floor(std::fma(v, inverse, half));
        c[k] = static_cast<std::int64_t>(std::fma(-qd, ed, v));
        q[k] = static_cast<std::int64_t>(qd);
    }
}

} // namespace

std::int64_t unravel(const std::int64_t* flat, std::int64_t n, const Shape& shape,
                     std::int64_t* const* coords) {
    const std::size_t dims = shape.size();
    std::int64_t total = 1;
    for (std::int64_t e : shape) {
        total *= e;
    }
    const bool exact = total <= (std::int64_t{1} << 50);
    const std::int64_t blocks = (n + kBlockElements - 1) / kBlockElements;
    std::vector<std::int64_t> first_bad(static_cast<std::size_t>(blocks), -1);
    parallel_blocks(n, kBlockElements, [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
        // One unsigned comparison finds negative indices too.
        const auto limit = static_cast<std::uint64_t>(total);
        bool bad = false;
        for (std::int64_t k = begin; k < end; ++k) {
            bad |= static_cast<std::uint64_t>(flat[k]) >= limit;
        }
        if (bad) {
            for (std::int64_t k = begin; k < end; ++k) {
                if (flat[k] < 0 || flat[k] >= total) {
                    first_bad[static_cast<std::size_t>(b)] = k;
                    return;
                }
            }
        }
        if (dims == 1) {
            std::copy(flat + begin, flat + end, coords[0] + begin);
            return;
        }
        // From the last axis to the second; the quotients go to coords[0], the first axis.
        std::int64_t* rest = coords[0] + begin;
        const std::int64_t count = end - begin;
        for (std::size_t d = dims; d-- > 1;) {
            std::int64_t* c = coords[d] + begin;
            const std::int64_t e = shape[d];
            const bool first = d == dims - 1;
            if (exact) {
                if (first) {
                    divide_exact(flat + begin, c, rest, count, e);
                } else {
                    divide_exact(rest, c, rest, count, e);
                }
            } else {
                const std::int64_t* from = first ? flat + begin : rest;
                for (std::int64_t k = 0; k < count; ++k) {
                    const std::int64_t v = from[k];
                    c[k] = v % e;
                    rest[k] = v / e;
                }
            }
        }
    });
    for (std::int64_t b : first_bad) {
        if (b >= 0) {
            return b;
        }
    }
    return -1;
}

} // namespace pyst
