// SPDX-License-Identifier: MIT
/**
 * @file
 * Construction, views and copies of arrays.
 */

#include "array/ndarray.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

#include <arm_neon.h>

#include "array/cast.hpp"
#include "array/iterate.hpp"
#include "array/string_heap.hpp"
#include "array/string_kernels.hpp"
#include "base/assert.hpp"
#include "base/error.hpp"
#include "base/thread_pool.hpp"

namespace pyst {

std::int64_t shape_size(const Shape& shape, const char* function) {
    if (shape.size() > static_cast<std::size_t>(kMaxDims)) {
        throw ValueError(std::string(function) + ": at most " + std::to_string(kMaxDims) +
                         " dimensions are supported, got " + std::to_string(shape.size()) +
                         "; merge axes with reshape");
    }
    bool empty = false;
    for (std::int64_t e : shape) {
        if (e < 0) {
            throw ValueError(std::string(function) + ": shape extents must be non-negative, got " +
                             std::to_string(e) + "; give each extent as a count");
        }
        empty = empty || e == 0;
    }
    // A zero extent anywhere makes the size 0, whatever order the extents come in.
    if (empty) {
        return 0;
    }
    std::int64_t n = 1;
    for (std::int64_t e : shape) {
        if (n > std::numeric_limits<std::int64_t>::max() / e) {
            throw ValueError(std::string(function) +
                             ": the shape has too many elements (more than 2^63 - 1); use "
                             "smaller extents");
        }
        n *= e;
    }
    return n;
}

std::pair<const char*, const char*> byte_range(const NDArray& a) {
    const char* lo = a.data();
    const char* hi = a.data() + a.itemsize();
    for (std::size_t d = 0; d < a.shape().size(); ++d) {
        if (a.shape()[d] == 0) {
            return {a.data(), a.data()};
        }
        std::int64_t span = a.strides()[d] * (a.shape()[d] - 1);
        (span < 0 ? lo : hi) += span;
    }
    return {lo, hi};
}

bool may_share_memory(const NDArray& a, const NDArray& b) {
    auto [alo, ahi] = byte_range(a);
    auto [blo, bhi] = byte_range(b);
    return alo != ahi && blo != bhi && alo < bhi && blo < ahi;
}

void require_writeable(const NDArray& a, const char* function, bool out) {
    if (!a.writeable()) {
        throw ValueError(std::string(function) +
                         (out ? ": out is read-only; pass a writeable array"
                              : ": the array is read-only; write into a writeable copy made with "
                                "x.copy()"));
    }
}

namespace {

/** `shape` as Python writes the tuple: "()", "(3,)", "(2, 3)". */
std::string shape_text(const Shape& shape) {
    std::string text = "(";
    for (std::size_t d = 0; d < shape.size(); ++d) {
        text += (d > 0 ? ", " : "") + std::to_string(shape[d]);
    }
    return text + (shape.size() == 1 ? ",)" : ")");
}

} // namespace

NDArray prepare_out(const Shape& shape, DType dtype, const NDArray* out, const char* function) {
    if (out == nullptr) {
        return NDArray::allocate(dtype, shape);
    }
    if (out->shape() != shape || out->dtype() != dtype) {
        throw ValueError(std::string(function) + ": out must have the result's shape and dtype " +
                         std::string(info(dtype).name) + " (shape " + shape_text(shape) +
                         "), got shape " + shape_text(out->shape()) + " and dtype " +
                         std::string(info(out->dtype()).name) +
                         "; pass an array of exactly that shape and dtype, or out=None");
    }
    require_writeable(*out, function, true);
    return *out;
}

NDArray contiguous_out(const Shape& shape, DType dtype, const NDArray* out, const char* function) {
    if (out == nullptr) {
        return NDArray::allocate(dtype, shape);
    }
    NDArray target = prepare_out(shape, dtype, out, function);
    if (target.c_contiguous()) {
        return target;
    }
    return NDArray::allocate(dtype, shape);
}

NDArray deliver(const NDArray& result, NDArray target) {
    if (target.buffer() != result.buffer()) {
        copy_into(result, target);
    }
    return target;
}

Shape contiguous_strides(const Shape& shape, std::int64_t itemsize) {
    Shape strides(shape.size());
    // An empty array addresses no element, so its strides need not reach past the first one;
    // they stay itemsize there, which keeps the products of huge extents from overflowing.
    bool empty = std::find(shape.begin(), shape.end(), std::int64_t{0}) != shape.end();
    std::int64_t step = itemsize;
    for (std::size_t d = shape.size(); d-- > 0;) {
        strides[d] = step;
        if (!empty) {
            step *= std::max<std::int64_t>(shape[d], 1);
        }
    }
    return strides;
}

NDArray NDArray::allocate(DType dtype, const Shape& shape, bool zeroed, bool written,
                          const char* function) {
    std::int64_t n = shape_size(shape, function);
    std::int64_t itemsize = info(dtype).itemsize;
    if (n > std::numeric_limits<std::int64_t>::max() / itemsize) {
        throw ValueError(std::string(function) +
                         ": the shape has too many elements to fit in memory; use a smaller "
                         "shape");
    }
    NDArray a;
    a.buffer_ = Buffer::allocate(static_cast<std::size_t>(n * itemsize), zeroed, written);
    a.base_ = static_cast<char*>(a.buffer_->data());
    a.dtype_ = dtype;
    a.shape_ = shape;
    a.strides_ = contiguous_strides(shape, itemsize);
    if (dtype == DType::String) {
        // Zeroed memory reads as empty strings; other contents are written before use.
        std::memset(a.buffer_->data(), 0, a.buffer_->size());
        a.strings_ = std::make_shared<StringHeap>();
    }
    return a;
}

NDArray copy_unaligned(const char* data, DType dtype, const Shape& shape, const Shape& strides) {
    NDArray out = NDArray::allocate(dtype, shape);
    const auto item = static_cast<std::size_t>(out.itemsize());
    std::array<char*, 2> base{out.data(), const_cast<char*>(data)};
    std::array<Shape, 2> steps{out.strides(), strides};
    strided_loop<2>(
        shape, base, steps,
        [item](std::int64_t, const std::array<char*, 2>& p, const std::array<std::int64_t, 2>& s,
               std::int64_t n) {
            for (std::int64_t i = 0; i < n; ++i) {
                std::memcpy(p[0] + i * s[0], p[1] + i * s[1], item);
            }
        },
        1);
    return out;
}

NDArray NDArray::view_of(BufferRef buffer, std::int64_t offset, DType dtype, Shape shape,
                         Shape strides, bool writeable) {
    PYST_ASSERT(item_aligned(static_cast<const char*>(buffer->data()) + offset, shape, strides,
                             info(dtype).itemsize));
    NDArray a;
    a.writeable_ = writeable && buffer->writeable();
    a.base_ = static_cast<char*>(buffer->data());
    a.buffer_ = std::move(buffer);
    a.offset_ = offset;
    a.dtype_ = dtype;
    a.shape_ = std::move(shape);
    a.strides_ = std::move(strides);
    return a;
}

NDArray NDArray::borrowed_scalar(void* data, DType dtype) {
    NDArray a;
    a.base_ = static_cast<char*>(data);
    a.dtype_ = dtype;
    a.writeable_ = false;
    return a;
}

std::int64_t NDArray::size() const {
    std::int64_t n = 1;
    for (std::int64_t e : shape_) {
        n *= e;
    }
    return n;
}

bool NDArray::c_contiguous() const {
    std::int64_t step = itemsize();
    for (std::size_t d = shape_.size(); d-- > 0;) {
        if (shape_[d] != 1 && strides_[d] != step) {
            return false;
        }
        step *= shape_[d];
    }
    return true;
}

NDArray NDArray::with_geometry(std::int64_t offset, Shape shape, Shape strides) const {
    NDArray a;
    a.buffer_ = buffer_;
    a.base_ = base_;
    a.offset_ = offset;
    a.dtype_ = dtype_;
    a.shape_ = std::move(shape);
    a.strides_ = std::move(strides);
    a.writeable_ = writeable_;
    a.strings_ = strings_;
    return a;
}

NDArray NDArray::with_first_axis(std::int64_t offset, std::int64_t extent,
                                 std::int64_t stride) const {
    NDArray a = *this;
    a.offset_ = offset;
    a.shape_[0] = extent;
    a.strides_[0] = stride;
    return a;
}

NDArray NDArray::transposed(const std::vector<int>& axes) const {
    if (axes.size() != shape_.size()) {
        throw ValueError("transpose: 'order' must list each of the " + std::to_string(ndim()) +
                         " axes once; give each axis from 0 to " + std::to_string(ndim() - 1) +
                         " exactly once");
    }
    // One bit per axis: an array has at most kMaxDims axes.
    static_assert(kMaxDims <= 64);
    std::uint64_t seen = 0;
    Shape shape, strides;
    for (int axis : axes) {
        int a = axis < 0 ? axis + ndim() : axis;
        if (a < 0 || a >= ndim() || (seen >> a & 1) != 0) {
            throw ValueError("transpose: 'order' must list each of the " + std::to_string(ndim()) +
                             " axes once; give each axis from 0 to " + std::to_string(ndim() - 1) +
                             " exactly once");
        }
        seen |= std::uint64_t{1} << a;
        shape.push_back(shape_[static_cast<std::size_t>(a)]);
        strides.push_back(strides_[static_cast<std::size_t>(a)]);
    }
    return with_geometry(offset_, std::move(shape), std::move(strides));
}

NDArray NDArray::reversed_axes() const {
    Shape shape(shape_.rbegin(), shape_.rend());
    Shape strides(strides_.rbegin(), strides_.rend());
    return with_geometry(offset_, std::move(shape), std::move(strides));
}

NDArray NDArray::reshaped(const Shape& requested) const {
    Shape shape = requested;
    std::int64_t known = 1;
    int unknown = -1;
    for (std::size_t d = 0; d < shape.size(); ++d) {
        if (shape[d] == -1) {
            if (unknown >= 0) {
                throw ValueError("reshape: at most one extent may be -1; give the other extents "
                                 "explicitly");
            }
            unknown = static_cast<int>(d);
        } else if (shape[d] < 0) {
            throw ValueError("reshape: extents must be non-negative or -1, got " +
                             std::to_string(shape[d]) + "; use -1 for the extent to infer");
        } else {
            known *= shape[d];
        }
    }
    std::int64_t n = size();
    if (unknown >= 0) {
        if (known == 0 || n % known != 0) {
            throw ValueError("reshape: cannot infer the extent -1 for " + std::to_string(n) +
                             " elements; the other extents must have a nonzero product that "
                             "divides " +
                             std::to_string(n));
        }
        shape[static_cast<std::size_t>(unknown)] = n / known;
    }
    if (shape_size(shape, "reshape") != n) {
        throw ValueError("reshape: cannot reshape " + std::to_string(n) + " elements into " +
                         std::to_string(shape_size(shape, "reshape")) +
                         "; the extents must multiply to " + std::to_string(n));
    }
    if (c_contiguous()) {
        return with_geometry(offset_, shape, contiguous_strides(shape, itemsize()));
    }
    NDArray c = copy();
    return c.with_geometry(c.offset_, shape, contiguous_strides(shape, itemsize()));
}

NDArray NDArray::copy() const {
    NDArray out = allocate(dtype_, shape_);
    out.strings_ = strings_;
    copy_into(*this, out);
    out.writeable_ = true;
    return out;
}

NDArray NDArray::read_only() const {
    NDArray a = *this;
    a.writeable_ = false;
    return a;
}

Shape broadcast_shapes(const Shape& a, const Shape& b, const char* function) {
    if (a == b) {
        return a;
    }
    std::size_t nd = std::max(a.size(), b.size());
    Shape out(nd);
    for (std::size_t i = 0; i < nd; ++i) {
        std::int64_t x = i < nd - a.size() ? 1 : a[i - (nd - a.size())];
        std::int64_t y = i < nd - b.size() ? 1 : b[i - (nd - b.size())];
        if (x != y && x != 1 && y != 1) {
            auto text = [](const Shape& s) {
                std::string t = "(";
                for (std::size_t k = 0; k < s.size(); ++k) {
                    t += (k ? ", " : "") + std::to_string(s[k]);
                }
                return t + (s.size() == 1 ? ",)" : ")");
            };
            throw ValueError(std::string(function) + ": shapes " + text(a) + " and " + text(b) +
                             " do not broadcast; aligned from the last axis, each pair of "
                             "extents must be equal or one of them 1");
        }
        out[i] = x == 1 ? y : x;
    }
    return out;
}

Shape broadcast_strides(const NDArray& array, const Shape& target) {
    Shape strides(target.size(), 0);
    std::size_t lead = target.size() - array.shape().size();
    for (std::size_t d = 0; d < array.shape().size(); ++d) {
        strides[lead + d] = array.shape()[d] == 1 ? 0 : array.strides()[d];
    }
    return strides;
}

namespace {

/**
 * Copy n items of type W from steps of ss bytes to steps of sd bytes. A fixed item size lets each
 * item move as one load and one store instead of a call to memcpy.
 */
template <class W>
void copy_run(char* d, std::int64_t sd, const char* s, std::int64_t ss, std::int64_t n) {
    constexpr auto w = static_cast<std::int64_t>(sizeof(W));
    if (sd == w && ss == w) {
        std::memmove(d, s, static_cast<std::size_t>(n * w));
        return;
    }
    if (ss == 0) {
        W v;
        std::memcpy(&v, s, sizeof(W));
        if (sd == w) {
            for (std::int64_t i = 0; i < n; ++i) {
                std::memcpy(d + i * w, &v, sizeof(W));
            }
            return;
        }
        for (std::int64_t i = 0; i < n; ++i) {
            std::memcpy(d + i * sd, &v, sizeof(W));
        }
        return;
    }
    if (sd == w) {
        for (std::int64_t i = 0; i < n; ++i) {
            std::memcpy(d + i * w, s + i * ss, sizeof(W));
        }
        return;
    }
    for (std::int64_t i = 0; i < n; ++i) {
        std::memcpy(d + i * sd, s + i * ss, sizeof(W));
    }
}

/** Side of the square tiles of a transposing copy: 256 bytes of a source line per tile row. */
template <class W>
constexpr std::int64_t kTileSide = std::clamp<std::int64_t>(256 / sizeof(W), 16, 64);

/**
 * One tile of a transposing copy: rows [i0, i1) along the source's contiguous axis and columns
 * [j0, j1) along the target's contiguous axis. Within a tile both the source lines and the target
 * lines stay in the first-level cache.
 */
template <class W>
void copy_tile(char* d, std::int64_t dp, const char* s, std::int64_t sl, std::int64_t i0,
               std::int64_t i1, std::int64_t j0, std::int64_t j1) {
    constexpr auto w = static_cast<std::int64_t>(sizeof(W));
    std::int64_t i = i0;
    if constexpr (sizeof(W) == 8) {
        // Pairs of rows and columns as 2 x 2 blocks: two contiguous source loads, a zip, and two
        // contiguous target stores.
        for (; i + 2 <= i1; i += 2) {
            std::int64_t j = j0;
            for (; j + 2 <= j1; j += 2) {
                uint64x2_t a =
                    vld1q_u64(reinterpret_cast<const std::uint64_t*>(s + i * w + j * sl));
                uint64x2_t b =
                    vld1q_u64(reinterpret_cast<const std::uint64_t*>(s + i * w + (j + 1) * sl));
                vst1q_u64(reinterpret_cast<std::uint64_t*>(d + i * dp + j * w), vzip1q_u64(a, b));
                vst1q_u64(reinterpret_cast<std::uint64_t*>(d + (i + 1) * dp + j * w),
                          vzip2q_u64(a, b));
            }
            for (; j < j1; ++j) {
                std::memcpy(d + i * dp + j * w, s + i * w + j * sl, sizeof(W));
                std::memcpy(d + (i + 1) * dp + j * w, s + (i + 1) * w + j * sl, sizeof(W));
            }
        }
    } else if constexpr (sizeof(W) == 4) {
        // 4 x 4 blocks: four contiguous source loads, two rounds of zips, four target stores.
        for (; i + 4 <= i1; i += 4) {
            std::int64_t j = j0;
            for (; j + 4 <= j1; j += 4) {
                const char* q = s + i * w + j * sl;
                uint32x4_t r0 = vld1q_u32(reinterpret_cast<const std::uint32_t*>(q));
                uint32x4_t r1 = vld1q_u32(reinterpret_cast<const std::uint32_t*>(q + sl));
                uint32x4_t r2 = vld1q_u32(reinterpret_cast<const std::uint32_t*>(q + 2 * sl));
                uint32x4_t r3 = vld1q_u32(reinterpret_cast<const std::uint32_t*>(q + 3 * sl));
                uint32x4_t t0 = vtrn1q_u32(r0, r1), t1 = vtrn2q_u32(r0, r1);
                uint32x4_t t2 = vtrn1q_u32(r2, r3), t3 = vtrn2q_u32(r2, r3);
                auto c0 = vreinterpretq_u32_u64(
                    vzip1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
                auto c1 = vreinterpretq_u32_u64(
                    vzip1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
                auto c2 = vreinterpretq_u32_u64(
                    vzip2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
                auto c3 = vreinterpretq_u32_u64(
                    vzip2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
                char* o = d + i * dp + j * w;
                vst1q_u32(reinterpret_cast<std::uint32_t*>(o), c0);
                vst1q_u32(reinterpret_cast<std::uint32_t*>(o + dp), c1);
                vst1q_u32(reinterpret_cast<std::uint32_t*>(o + 2 * dp), c2);
                vst1q_u32(reinterpret_cast<std::uint32_t*>(o + 3 * dp), c3);
            }
            for (std::int64_t r = i; r < i + 4; ++r) {
                for (std::int64_t c = j; c < j1; ++c) {
                    // The columns past the last whole block of four.
                    std::memcpy(d + r * dp + c * w, s + r * w + c * sl, sizeof(W));
                }
            }
        }
    }
    for (; i < i1; ++i) {
        for (std::int64_t j = j0; j < j1; ++j) {
            std::memcpy(d + i * dp + j * w, s + i * w + j * sl, sizeof(W));
        }
    }
}

/**
 * Copy a geometry whose target runs along memory while the source runs along another axis p in
 * tiles over (p, last axis). Returns false when the geometry is not of that kind.
 */
template <class W>
bool copy_transposed(const LoopGeometry<2>& g, char* dst, const char* src) {
    constexpr auto w = static_cast<std::int64_t>(sizeof(W));
    const int nd = g.nd;
    if (nd < 2) {
        return false;
    }
    const auto last = static_cast<std::size_t>(nd - 1);
    const std::int64_t sl = g.strides[1][last];
    if (g.strides[0][last] != w || sl == w || sl == 0) {
        return false;
    }
    int p = -1;
    for (int d = 0; d < nd - 1; ++d) {
        if (g.strides[1][static_cast<std::size_t>(d)] == w) {
            p = d;
        }
    }
    if (p < 0) {
        return false;
    }
    const auto pp = static_cast<std::size_t>(p);
    const std::int64_t np = g.shape[pp], nl = g.shape[last], dp = g.strides[0][pp];
    std::int64_t outer = 1;
    for (int d = 0; d < nd - 1; ++d) {
        if (d != p) {
            outer *= g.shape[static_cast<std::size_t>(d)];
        }
    }
    constexpr std::int64_t tile = kTileSide<W>;
    // A task covers one row of tiles over a chunk of columns: some 16 K items.
    const std::int64_t chunk = std::max<std::int64_t>(tile, (std::int64_t{1} << 14) / tile);
    const std::int64_t row_tiles = (np + tile - 1) / tile;
    const std::int64_t column_chunks = (nl + chunk - 1) / chunk;
    const std::int64_t tasks = outer * row_tiles * column_chunks;
    auto run = [&](std::int64_t task) {
        std::int64_t c = task % column_chunks;
        std::int64_t rest = task / column_chunks;
        std::int64_t r = rest % row_tiles;
        std::int64_t o = rest / row_tiles;
        char* d = dst;
        const char* s = src;
        for (int k = nd - 2; k >= 0; --k) {
            if (k == p) {
                continue;
            }
            const auto kk = static_cast<std::size_t>(k);
            std::int64_t index = o % g.shape[kk];
            o /= g.shape[kk];
            d += index * g.strides[0][kk];
            s += index * g.strides[1][kk];
        }
        const std::int64_t i0 = r * tile, i1 = std::min(np, i0 + tile);
        const std::int64_t c1 = std::min(nl, (c + 1) * chunk);
        for (std::int64_t j0 = c * chunk; j0 < c1; j0 += tile) {
            copy_tile<W>(d, dp, s, sl, i0, i1, j0, std::min(c1, j0 + tile));
        }
    };
    if (outer * np * nl < kSerialWork) {
        for (std::int64_t t = 0; t < tasks; ++t) {
            run(t);
        }
    } else {
        parallel_for(tasks, run);
    }
    return true;
}

template <class W>
void copy_items(const NDArray& source, const NDArray& target) {
    std::array<char*, 2> base{target.data(), source.data()};
    std::array<Shape, 2> strides{target.strides(), broadcast_strides(source, target.shape())};
    if (copy_transposed<W>(coalesce<2>(target.shape(), strides), base[0], base[1])) {
        return;
    }
    // A cost of one addition per element: copies too short to repay waking the pool stay on
    // the calling thread.
    strided_loop<2>(
        target.shape(), base, strides,
        [](std::int64_t, std::array<char*, 2> p, std::array<std::int64_t, 2> s, std::int64_t n) {
            copy_run<W>(p[0], s[0], p[1], s[1], n);
        },
        1);
}

} // namespace

void copy_into(const NDArray& source, const NDArray& target) {
    if (target.dtype() != DType::String && source.shape() == target.shape() &&
        target.size() <= kBlockElements) {
        // Copies that strided_loop would run on this thread as one run, or as one run per row of
        // a matrix with contiguous rows: moves of the bytes, without building the iteration.
        const std::int64_t w = target.itemsize();
        if (source.c_contiguous() && target.c_contiguous()) {
            std::memmove(target.data(), source.data(), static_cast<std::size_t>(target.size() * w));
            return;
        }
        if (target.ndim() == 2 && source.strides()[1] == w && target.strides()[1] == w) {
            const std::int64_t rows = target.shape()[0];
            const auto bytes = static_cast<std::size_t>(target.shape()[1] * w);
            for (std::int64_t i = 0; i < rows; ++i) {
                std::memmove(target.data() + i * target.strides()[0],
                             source.data() + i * source.strides()[0], bytes);
            }
            return;
        }
    }
    if (target.dtype() == DType::String && source.strings() != target.strings()) {
        // Elements of another heap are rebuilt in the target's heap. Inline strings are copied
        // as they are; long ones are appended per block, so the layout of the target's heap does
        // not depend on the thread count.
        StringHeap* heap = target.strings().get();
        const StringHeap* from = source.strings().get();
        std::array<char*, 2> base{target.data(), source.data()};
        std::array<Shape, 2> strides{target.strides(), broadcast_strides(source, target.shape())};
        if (target.size() < kSerialElements) {
            // One block on the calling thread: appending directly keeps small assignments from
            // creating a heap block each.
            strided_loop<2>(target.shape(), base, strides,
                            [&](std::int64_t, std::array<char*, 2> p, std::array<std::int64_t, 2> s,
                                std::int64_t n) {
                                for (std::int64_t i = 0; i < n; ++i) {
                                    StringElement e;
                                    std::memcpy(&e, p[1] + i * s[1], sizeof(e));
                                    if (e.length > kInlineBytes) {
                                        e = heap->make(from->view(e));
                                    }
                                    std::memcpy(p[0] + i * s[0], &e, sizeof(e));
                                }
                            });
            return;
        }
        StringAppender out(*heap, loop_blocks_upper_bound(target.shape()));
        strided_loop<2>(target.shape(), base, strides,
                        [&](std::int64_t block, std::array<char*, 2> p,
                            std::array<std::int64_t, 2> s, std::int64_t n) {
                            if (s[1] == 0) {
                                // A broadcast source element is stored once per run.
                                StringElement e;
                                std::memcpy(&e, p[1], sizeof(e));
                                if (e.length > kInlineBytes) {
                                    e = out.make(block, from->view(e));
                                }
                                for (std::int64_t i = 0; i < n; ++i) {
                                    std::memcpy(p[0] + i * s[0], &e, sizeof(e));
                                }
                                return;
                            }
                            std::size_t bytes = 0;
                            for (std::int64_t i = 0; i < n; ++i) {
                                std::uint32_t length;
                                std::memcpy(&length, p[1] + i * s[1], sizeof(length));
                                bytes += length > kInlineBytes ? length : 0;
                            }
                            out.reserve(block, bytes);
                            for (std::int64_t i = 0; i < n; ++i) {
                                StringElement e;
                                std::memcpy(&e, p[1] + i * s[1], sizeof(e));
                                if (e.length > kInlineBytes) {
                                    e = out.make(block, from->view(e));
                                }
                                std::memcpy(p[0] + i * s[0], &e, sizeof(e));
                            }
                        });
        out.publish();
        return;
    }
    with_item_word(target.itemsize(), [&]<class W>() { copy_items<W>(source, target); });
}

NDArray concat(std::span<const NDArray> arrays, std::int64_t axis, const char* name) {
    if (arrays.empty()) {
        throw ValueError(std::string(name) + ": needs at least one array; pass a non-empty list");
    }
    const NDArray& first = arrays.front();
    int ndim = first.ndim();
    std::int64_t ax = axis < 0 ? axis + ndim : axis;
    if (ax < 0 || ax >= ndim) {
        throw ValueError(std::string(name) + ": axis " + std::to_string(axis) +
                         " is out of range for " + std::to_string(ndim) +
                         " dimensions; pass an axis from " + std::to_string(-ndim) + " to " +
                         std::to_string(ndim - 1));
    }
    DType dtype = first.dtype();
    Shape shape = first.shape();
    shape[static_cast<std::size_t>(ax)] = 0;
    for (const NDArray& a : arrays) {
        if (a.ndim() != ndim) {
            throw ValueError(std::string(name) + ": every array needs " + std::to_string(ndim) +
                             " dimensions; reshape the arrays to the same number of dimensions");
        }
        for (int d = 0; d < ndim; ++d) {
            if (d != ax && a.shape()[static_cast<std::size_t>(d)] !=
                               first.shape()[static_cast<std::size_t>(d)]) {
                throw ValueError(std::string(name) + ": extents differ on axis " +
                                 std::to_string(d) +
                                 "; the arrays may differ only along the joined axis");
            }
        }
        auto joint = promote(dtype, a.dtype());
        if (!joint) {
            throw TypeError(std::string(name) +
                            ": strings and numbers cannot be joined; convert the "
                            "arrays to one kind with astype first");
        }
        dtype = *joint;
        shape[static_cast<std::size_t>(ax)] += a.shape()[static_cast<std::size_t>(ax)];
    }
    if (dtype == DType::String) {
        return string_kernels().concat(std::vector<NDArray>(arrays.begin(), arrays.end()), ax,
                                       shape);
    }
    NDArray out = NDArray::allocate(dtype, shape);
    std::int64_t position = 0;
    for (const NDArray& a : arrays) {
        Shape part = shape;
        part[static_cast<std::size_t>(ax)] = a.shape()[static_cast<std::size_t>(ax)];
        NDArray target =
            out.with_geometry(out.offset() + position * out.strides()[static_cast<std::size_t>(ax)],
                              part, out.strides());
        if (a.dtype() == dtype) {
            copy_into(a, target);
        } else {
            WarningFlags ignored;
            cast_into(a, target, ignored);
        }
        position += part[static_cast<std::size_t>(ax)];
    }
    return out;
}

} // namespace pyst
