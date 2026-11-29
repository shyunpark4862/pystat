// SPDX-License-Identifier: MIT
/**
 * @file
 * String-dtype kernels of the array core.
 */

#include "strings/arrays.hpp"

#include <algorithm>
#include <array>
#include <cstring>

#include <arm_neon.h>

#include "array/iterate.hpp"
#include "array/string_heap.hpp"
#include "strings/column.hpp"

namespace pyst::strings {

namespace {

/** Copy the elements of `source` to `target`, adding `base` to the block of long strings. */
void copy_elements(const NDArray& source, const NDArray& target, std::uint32_t base) {
    std::array<char*, 2> ptr{target.data(), source.data()};
    std::array<Shape, 2> strides{target.strides(), broadcast_strides(source, target.shape())};
    strided_loop<2>(
        target.shape(), ptr, strides,
        [base](std::int64_t, std::array<char*, 2> p, std::array<std::int64_t, 2> s,
               std::int64_t n) {
            constexpr auto kItem = static_cast<std::int64_t>(sizeof(StringElement));
            if (base == 0 && s[0] == kItem && s[1] == kItem) {
                std::memcpy(p[0], p[1], static_cast<std::size_t>(n) * sizeof(StringElement));
                return;
            }
            std::int64_t i = 0;
            if (s[0] == kItem && s[1] == kItem) {
                // Four elements at a time, split into their four fields.
                uint32x4_t add = vdupq_n_u32(base), inline_max = vdupq_n_u32(kInlineBytes);
                for (; i + 4 <= n; i += 4) {
                    uint32x4x4_t v =
                        vld4q_u32(reinterpret_cast<const std::uint32_t*>(p[1]) + 4 * i);
                    v.val[2] = vaddq_u32(v.val[2], vandq_u32(vcgtq_u32(v.val[0], inline_max), add));
                    vst4q_u32(reinterpret_cast<std::uint32_t*>(p[0]) + 4 * i, v);
                }
            }
            for (; i < n; ++i) {
                StringElement e;
                std::memcpy(&e, p[1] + i * s[1], sizeof(e));
                e.buffer += e.length > kInlineBytes ? base : 0;
                std::memcpy(p[0] + i * s[0], &e, sizeof(e));
            }
        });
}

} // namespace

NDArray concat_arrays(const std::vector<NDArray>& arrays, std::int64_t axis, const Shape& shape) {
    NDArray out = new_strings(shape);
    const NDArray& first = arrays.front();
    bool shared = true;
    for (const NDArray& a : arrays) {
        shared = shared && a.strings() == first.strings();
    }
    // The block index that each input heap starts at in the result's heap, or -1 when its bytes
    // are copied.
    std::vector<const StringHeap*> heaps;
    std::vector<std::int64_t> bases;
    if (shared) {
        out.share_strings(first);
        heaps.push_back(first.strings().get());
        bases.push_back(0);
    } else {
        StringHeap& heap = *out.strings();
        for (const NDArray& a : arrays) {
            const StringHeap* h = a.strings().get();
            if (std::find(heaps.begin(), heaps.end(), h) != heaps.end()) {
                continue;
            }
            heaps.push_back(h);
            bases.push_back(may_adopt(*h, out.size()) ? std::int64_t{heap.adopt(*h)} : -1);
        }
    }
    auto ax = static_cast<std::size_t>(axis);
    std::int64_t position = 0;
    for (const NDArray& a : arrays) {
        Shape part = shape;
        part[ax] = a.shape()[ax];
        NDArray target =
            out.with_geometry(out.offset() + position * out.strides()[ax], part, out.strides());
        std::int64_t base = bases[static_cast<std::size_t>(
            std::find(heaps.begin(), heaps.end(), a.strings().get()) - heaps.begin())];
        if (base >= 0) {
            copy_elements(a, target, static_cast<std::uint32_t>(base));
        } else {
            copy_into(a, target);
        }
        position += part[ax];
    }
    return out;
}

} // namespace pyst::strings
