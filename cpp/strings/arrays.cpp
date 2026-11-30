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
#include "array/string_kernels.hpp"
#include "strings/column.hpp"
#include "strings/hash.hpp"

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

namespace {

/** The relation `op` holds for a three-way comparison result `c`. */
inline bool holds(Binary op, int c) {
    switch (op) {
    case Binary::Equal:
        return c == 0;
    case Binary::NotEqual:
        return c != 0;
    case Binary::Less:
        return c < 0;
    case Binary::LessEqual:
        return c <= 0;
    case Binary::Greater:
        return c > 0;
    default:
        return c >= 0;
    }
}

/** `op` with its operands exchanged: a op b is b mirrored(op) a. */
Binary mirrored(Binary op) {
    switch (op) {
    case Binary::Less:
        return Binary::Greater;
    case Binary::LessEqual:
        return Binary::GreaterEqual;
    case Binary::Greater:
        return Binary::Less;
    case Binary::GreaterEqual:
        return Binary::LessEqual;
    default:
        return op;
    }
}

/** The first four bytes of a string as a big-endian word (zero after the end). */
inline std::uint32_t prefix_key(const StringElement& e) {
    std::uint32_t p;
    std::memcpy(&p, e.prefix, 4);
    return __builtin_bswap32(p);
}

/** Three-way comparison of two strings in byte order. */
inline int three_way(const StringElement& a, const StringHeap* ha, const StringElement& b,
                     const StringHeap* hb) {
    std::uint32_t pa = prefix_key(a), pb = prefix_key(b);
    if (pa != pb) [[likely]] {
        // Without a branch on the order, which the data decides at random.
        return static_cast<int>(pa > pb) - static_cast<int>(pa < pb);
    }
    int c = string_of(a, ha).compare(string_of(b, hb));
    return static_cast<int>(c > 0) - static_cast<int>(c < 0);
}

/** o[i] = a[i] op b[i] for i in [begin, end) of columns whose step may be zero. */
template <Binary Op>
void ordered(const Column& a, const Column& b, bool* o, std::int64_t begin, std::int64_t end) {
    for (std::int64_t i = begin; i < end; ++i) {
        o[i] = holds(Op, three_way(a[i], a.heap(), b[i], b.heap()));
    }
}

/** o[i] = a[i] op b[i] over blocks of the columns, for an ordering `op`. */
void ordered_blocks(Binary op, const Column& a, const Column& b, bool* o, std::int64_t n) {
    parallel_blocks(
        n, kValueBlock,
        [&](std::int64_t, std::int64_t begin, std::int64_t end) {
            switch (op) {
            case Binary::Less:
                ordered<Binary::Less>(a, b, o, begin, end);
                break;
            case Binary::LessEqual:
                ordered<Binary::LessEqual>(a, b, o, begin, end);
                break;
            case Binary::Greater:
                ordered<Binary::Greater>(a, b, o, begin, end);
                break;
            default:
                ordered<Binary::GreaterEqual>(a, b, o, begin, end);
                break;
            }
        },
        kSerialCheap);
}

/** Equality of every element of `x` with the string of `s`, written to `o` (inverted when set). */
void equal_to_scalar(const Column& x, const StringElement& s, const StringHeap* hs, bool invert,
                     bool* o) {
    const StringElement* e = x.elements();
    const StringHeap* hx = x.heap();
    std::uint64_t sh = head_of(s), st = tail_of(s);
    bool inline_scalar = s.length <= kInlineBytes;
    std::string_view sv = string_of(s, hs);
    parallel_blocks(
        x.size(), kValueBlock,
        [&](std::int64_t, std::int64_t begin, std::int64_t end) {
            std::int64_t i = begin;
            if (inline_scalar) {
                // Equal strings of at most 12 bytes have equal elements: compare both halves of
                // eight elements at a time.
                uint64x2_t vh = vdupq_n_u64(sh), vt = vdupq_n_u64(st);
                uint8x8_t flip = vdup_n_u8(invert ? 1 : 0);
                for (; i + 8 <= end; i += 8) {
                    const auto* q = reinterpret_cast<const std::uint64_t*>(e + i);
                    uint64x2_t m[4];
                    for (int k = 0; k < 4; ++k) {
                        uint64x2x2_t v = vld2q_u64(q + 4 * k);
                        m[k] = vandq_u64(vceqq_u64(v.val[0], vh), vceqq_u64(v.val[1], vt));
                    }
                    uint32x4_t lo = vcombine_u32(vmovn_u64(m[0]), vmovn_u64(m[1]));
                    uint32x4_t hi = vcombine_u32(vmovn_u64(m[2]), vmovn_u64(m[3]));
                    uint8x8_t bytes = vmovn_u16(vcombine_u16(vmovn_u32(lo), vmovn_u32(hi)));
                    vst1_u8(reinterpret_cast<std::uint8_t*>(o + i),
                            veor_u8(vand_u8(bytes, vdup_n_u8(1)), flip));
                }
                for (; i < end; ++i) {
                    o[i] = (head_of(e[i]) == sh && tail_of(e[i]) == st) != invert;
                }
                return;
            }
            for (; i < end; ++i) {
                bool eq = head_of(e[i]) == sh &&
                          std::memcmp(hx->view(e[i]).data() + 4, sv.data() + 4, sv.size() - 4) == 0;
                o[i] = eq != invert;
            }
        },
        kSerialCheap);
}

} // namespace

void compare(Binary op, const NDArray& a, const NDArray& b, const NDArray& r) {
    NDArray target = r.c_contiguous() ? r : NDArray::allocate(DType::Bool, r.shape());
    std::int64_t n = r.size();
    Column ca = broadcast_column(a, r.shape(), n), cb = broadcast_column(b, r.shape(), n);
    if (ca.broadcast() && !cb.broadcast()) {
        std::swap(ca, cb);
        op = mirrored(op);
    }
    bool* o = reinterpret_cast<bool*>(target.data());
    if (cb.broadcast() && n > 0) {
        const StringElement& s = cb[0];
        if (op == Binary::Equal || op == Binary::NotEqual) {
            if (ca.broadcast()) {
                bool eq = same_string(ca[0], ca.heap(), s, cb.heap());
                std::memset(o, eq != (op == Binary::NotEqual) ? 1 : 0, static_cast<std::size_t>(n));
            } else {
                equal_to_scalar(ca, s, cb.heap(), op == Binary::NotEqual, o);
            }
        } else {
            ordered_blocks(op, ca, cb, o, n);
        }
    } else if (op == Binary::Equal || op == Binary::NotEqual) {
        bool invert = op == Binary::NotEqual;
        const StringElement* ea = ca.elements();
        const StringElement* eb = cb.elements();
        parallel_blocks(
            n, kValueBlock,
            [&](std::int64_t, std::int64_t begin, std::int64_t end) {
                std::int64_t i = begin;
                // Eight pairs at a time: equal heads (length and first four bytes) and equal
                // tails decide inline strings; a pair of long strings with equal heads, which is
                // rare, is compared on its own.
                uint8x8_t flip = vdup_n_u8(invert ? 1 : 0);
                uint64x2_t short_length = vdupq_n_u64(kInlineBytes);
                uint64x2_t length_mask = vdupq_n_u64(0xffffffffULL);
                for (; i + 8 <= end; i += 8) {
                    const auto* qa = reinterpret_cast<const std::uint64_t*>(ea + i);
                    const auto* qb = reinterpret_cast<const std::uint64_t*>(eb + i);
                    uint64x2_t same[4], slow = vdupq_n_u64(0);
                    for (int k = 0; k < 4; ++k) {
                        uint64x2x2_t va = vld2q_u64(qa + 4 * k);
                        uint64x2x2_t vb = vld2q_u64(qb + 4 * k);
                        uint64x2_t head = vceqq_u64(va.val[0], vb.val[0]);
                        uint64x2_t longer =
                            vcgtq_u64(vandq_u64(va.val[0], length_mask), short_length);
                        same[k] = vandq_u64(head, vceqq_u64(va.val[1], vb.val[1]));
                        slow = vorrq_u64(slow, vandq_u64(head, longer));
                    }
                    if (vmaxvq_u32(vreinterpretq_u32_u64(slow)) != 0) {
                        for (std::int64_t j = i; j < i + 8; ++j) {
                            o[j] = same_string(ea[j], ca.heap(), eb[j], cb.heap()) != invert;
                        }
                        continue;
                    }
                    uint32x4_t lo = vcombine_u32(vmovn_u64(same[0]), vmovn_u64(same[1]));
                    uint32x4_t hi = vcombine_u32(vmovn_u64(same[2]), vmovn_u64(same[3]));
                    uint8x8_t bytes = vmovn_u16(vcombine_u16(vmovn_u32(lo), vmovn_u32(hi)));
                    vst1_u8(reinterpret_cast<std::uint8_t*>(o + i),
                            veor_u8(vand_u8(bytes, vdup_n_u8(1)), flip));
                }
                for (; i < end; ++i) {
                    o[i] = same_string(ea[i], ca.heap(), eb[i], cb.heap()) != invert;
                }
            },
            kSerialCheap);
    } else {
        ordered_blocks(op, ca, cb, o, n);
    }
    if (target.data() != r.data()) {
        copy_into(target, r);
    }
}

namespace {

/** Registers the kernels above in the table of the array core while the library loads. */
[[maybe_unused]] const bool kRegistered = (register_string_kernels({
                                               .concat = &concat_arrays,
                                               .compare = &compare,
                                               .sort_order = &sort_order,
                                               .sorted = &sorted,
                                               .ranks = &ranks,
                                               .sorted_unique = &sorted_unique,
                                               .first_unique = &first_unique,
                                               .isin = &isin,
                                           }),
                                           true);

} // namespace

} // namespace pyst::strings
