// SPDX-License-Identifier: MIT
/**
 * @file
 * The kernels of pyst.strings.
 *
 * Strings that a function leaves unchanged, and results that are substrings of their input
 * (strip, slice, split), are stored as elements that refer to the input's bytes: the output heap
 * adopts the input heap's blocks when may_adopt() allows it. ASCII text takes byte-wise paths
 * (case mapping with NEON, positions without decoding); other text is decoded code point by code
 * point, with utf8proc for the Unicode properties. Both paths give the same results.
 */

#include "strings/functions.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <arm_neon.h>
#include <utf8proc.h>

#include "base/error.hpp"
#include "strings/column.hpp"
#include "strings/search.hpp"
#include "strings/text.hpp"

namespace pyst::strings {

bool is_space(std::int32_t c) {
    if (c < 0x80) {
        return ascii_space(static_cast<std::uint8_t>(c));
    }
    if (c == 0x85) {
        return true;
    }
    utf8proc_category_t cat = utf8proc_category(c);
    return cat == UTF8PROC_CATEGORY_ZS || cat == UTF8PROC_CATEGORY_ZL ||
           cat == UTF8PROC_CATEGORY_ZP;
}

namespace {

/** The joint shape of `args` and one column per argument, broadcast to it. */
std::vector<Column> broadcast_columns(const std::vector<NDArray>& args, Shape& shape,
                                      const char* name) {
    shape = Shape{};
    for (const NDArray& a : args) {
        shape = broadcast_shapes(shape, a.shape(), name);
    }
    std::int64_t n = shape_size(shape, name);
    std::vector<Column> cols;
    cols.reserve(args.size());
    for (const NDArray& a : args) {
        cols.push_back(broadcast_column(a, shape, n));
    }
    return cols;
}

/** The output heap adopts the input heap when allowed; returns the heap to adopt or null. */
const StringHeap* adoptable(const Column& x) {
    return may_adopt(*x.heap(), x.size()) ? x.heap() : nullptr;
}

/** An element of the output for the substring [p, p + length) of element `e` of `x`. */
inline StringElement keep_substring(StringAppender& app, std::int64_t b, const StringElement& e,
                                    const char* bytes, const char* p, std::size_t length,
                                    bool adopted) {
    if (length <= kInlineBytes || adopted) {
        return substring_element(e, bytes, p, length);
    }
    char* w = app.scratch(b, length);
    std::memcpy(w, p, length);
    return app.commit(b, length);
}

/** Fill the C-contiguous `target` (of T) with `f(i)`, in blocks. */
template <class T, class F>
void values_of(const NDArray& target, F&& f, std::int64_t serial = kSerialElements) {
    auto* o = reinterpret_cast<T*>(target.data());
    parallel_blocks(
        target.size(), kValueBlock,
        [&](std::int64_t, std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                o[i] = f(i);
            }
        },
        serial);
}

/** Copy `target`, filled by a kernel, into `out` when out is given and target is not out. */
void deliver_to(const NDArray& target, const NDArray* out) {
    if (out != nullptr) {
        deliver(target, *out);
    }
}

// ---------------------------------------------------------------------------------------------
// Case mapping

/** Byte positions 0 to 15. */
inline uint8x16_t lane_index() {
    static constexpr std::uint8_t kIndex[16] = {0, 1, 2,  3,  4,  5,  6,  7,
                                                8, 9, 10, 11, 12, 13, 14, 15};
    return vld1q_u8(kIndex);
}

/**
 * Map the ASCII letters of 16 bytes: lower case adds 0x20 to 'A' to 'Z', upper case subtracts it
 * from 'a' to 'z'. Sets `changed` when a byte changes.
 */
template <bool Upper>
inline uint8x16_t ascii_case16(uint8x16_t v, uint8x16_t& changed) {
    uint8x16_t from = vdupq_n_u8(Upper ? 'a' : 'A');
    uint8x16_t letter = vcltq_u8(vsubq_u8(v, from), vdupq_n_u8(26));
    uint8x16_t flip = vandq_u8(letter, vdupq_n_u8(0x20));
    changed = vorrq_u8(changed, letter);
    return veorq_u8(v, flip);
}

template <bool Upper>
inline char ascii_case(char c) {
    auto u = static_cast<std::uint8_t>(c);
    if (static_cast<std::uint8_t>(u - (Upper ? 'a' : 'A')) < 26) {
        u ^= 0x20;
    }
    return static_cast<char>(u);
}

/** Map `n` ASCII bytes from `s` to `d`; returns whether any byte changed. */
template <bool Upper>
bool ascii_case_bytes(const char* s, std::size_t n, char* d) {
    uint8x16_t changed = vdupq_n_u8(0);
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        uint8x16_t v = vld1q_u8(reinterpret_cast<const std::uint8_t*>(s + i));
        vst1q_u8(reinterpret_cast<std::uint8_t*>(d + i), ascii_case16<Upper>(v, changed));
    }
    bool any = vmaxvq_u8(changed) != 0;
    if (i < n && n >= 16) {
        // The last 16 bytes overlap those done; mapping them again is harmless.
        uint8x16_t c2 = vdupq_n_u8(0);
        uint8x16_t v = vld1q_u8(reinterpret_cast<const std::uint8_t*>(s + n - 16));
        vst1q_u8(reinterpret_cast<std::uint8_t*>(d + n - 16), ascii_case16<Upper>(v, c2));
        return any || vmaxvq_u8(c2) != 0;
    }
    for (; i < n; ++i) {
        d[i] = ascii_case<Upper>(s[i]);
        any = any || d[i] != s[i];
    }
    return any;
}

/** Per-thread storage of decoded text for utf8proc. */
std::vector<utf8proc_int32_t>& utf32_scratch() {
    thread_local std::vector<utf8proc_int32_t> buffer;
    return buffer;
}

/**
 * utf8proc's decomposition with `options` followed by its re-encoding (what utf8proc_map does),
 * into the per-thread scratch; returns the UTF-8 bytes. Errors name the function `name`.
 */
std::string_view utf8proc_apply(std::string_view s, int options, const char* name) {
    std::vector<utf8proc_int32_t>& buffer = utf32_scratch();
    const auto* p = reinterpret_cast<const utf8proc_uint8_t*>(s.data());
    auto len = static_cast<utf8proc_ssize_t>(s.size());
    if (buffer.size() < s.size() + 1) {
        buffer.resize(s.size() + 1);
    }
    utf8proc_ssize_t n = utf8proc_decompose_custom(
        p, len, buffer.data(), static_cast<utf8proc_ssize_t>(buffer.size() - 1),
        static_cast<unsigned>(options), nullptr, nullptr);
    if (n > static_cast<utf8proc_ssize_t>(buffer.size() - 1)) {
        buffer.resize(static_cast<std::size_t>(n) + 1);
        n = utf8proc_decompose_custom(p, len, buffer.data(), n, static_cast<unsigned>(options),
                                      nullptr, nullptr);
    }
    if (n >= 0) {
        n = utf8proc_reencode(buffer.data(), n, static_cast<unsigned>(options));
    }
    if (n < 0) {
        throw ValueError(std::string(name) + ": Unicode mapping failed (" + utf8proc_errmsg(n) +
                         "); split the text into shorter strings");
    }
    return {reinterpret_cast<const char*>(buffer.data()), static_cast<std::size_t>(n)};
}

/** The element of `text` written to block b, or `e` itself when the text equals e's bytes. */
inline StringElement result_or_same(StringAppender& app, std::int64_t b, const StringElement& e,
                                    std::string_view original, const char* w, std::size_t length,
                                    bool adopted) {
    if (adopted && e.length > kInlineBytes && length == original.size() &&
        std::memcmp(w, original.data(), length) == 0) {
        return e;
    }
    return app.commit(b, length);
}

/**
 * The simple upper (or lower) case mapping of every code point below 0x10000, from utf8proc,
 * made on first use: one load instead of utf8proc's property lookup per code point.
 */
template <bool Upper>
const std::int32_t* case_table() {
    static const std::vector<std::int32_t> table = [] {
        std::vector<std::int32_t> t(0x10000);
        for (std::int32_t c = 0; c < 0x10000; ++c) {
            t[static_cast<std::size_t>(c)] = Upper ? utf8proc_toupper(c) : utf8proc_tolower(c);
        }
        return t;
    }();
    return table.data();
}

/** The options of utf8proc's full case folding, applied code point by code point. */
constexpr unsigned kFoldOptions = UTF8PROC_STABLE | UTF8PROC_CASEFOLD;

/**
 * Full case folding of the code points below 0x10000, from utf8proc, made on first use. An
 * entry of `map` is the folded code point, or ~(offset << 4 | length) for a fold to several code
 * points, whose UTF-8 is `bytes[offset, offset + length)`. Without composition or decomposition,
 * utf8proc folds every code point on its own, so a string folds code point by code point.
 */
struct FoldTable {
    std::vector<std::int32_t> map;
    std::string bytes;
};

const FoldTable& fold_table() {
    static const FoldTable table = [] {
        FoldTable t;
        t.map.resize(0x10000);
        for (std::int32_t c = 0; c < 0x10000; ++c) {
            utf8proc_int32_t folded[4];
            utf8proc_int32_t boundary = 0;
            utf8proc_ssize_t k =
                c >= 0xD800 && c < 0xE000
                    ? 0
                    : utf8proc_decompose_char(c, folded, 4, kFoldOptions, &boundary);
            if (k <= 1) {
                t.map[static_cast<std::size_t>(c)] = k == 1 ? folded[0] : c;
                continue;
            }
            std::size_t offset = t.bytes.size();
            char utf8[16];
            int length = 0;
            for (utf8proc_ssize_t j = 0; j < k; ++j) {
                length += encode(folded[j], utf8 + length);
            }
            t.bytes.append(utf8, static_cast<std::size_t>(length));
            t.map[static_cast<std::size_t>(c)] =
                ~static_cast<std::int32_t>((offset << 4U) | static_cast<std::size_t>(length));
        }
        return t;
    }();
    return table;
}

/**
 * Full case folding grows the UTF-8 of a code point at most threefold (U+0390, two bytes, folds
 * to three code points of two bytes).
 */
constexpr std::size_t kFoldGrowth = 3;

/** Write the full case folding of code point `c` at `out`; returns the number of bytes. */
inline std::size_t fold_code_point(std::int32_t c, char* out) {
    if (c < 0x10000) {
        std::int32_t m = fold_table().map[static_cast<std::size_t>(c)];
        if (m >= 0) {
            return static_cast<std::size_t>(encode(m, out));
        }
        auto u = static_cast<std::uint32_t>(~m);
        std::memcpy(out, fold_table().bytes.data() + (u >> 4U), u & 15U);
        return u & 15U;
    }
    utf8proc_int32_t folded[4];
    utf8proc_int32_t boundary = 0;
    utf8proc_ssize_t k = utf8proc_decompose_char(c, folded, 4, kFoldOptions, &boundary);
    if (k < 1 || k > 3) {
        throw ValueError("lower: Unicode case folding failed for code point " + std::to_string(c) +
                         "; pass fold=False to map it to lower case instead");
    }
    std::size_t n = 0;
    for (utf8proc_ssize_t j = 0; j < k; ++j) {
        n += static_cast<std::size_t>(encode(folded[j], out + n));
    }
    return n;
}

/**
 * Decomposition of the code points below 0x10000 by utf8proc with `options` (those of NFD or
 * NFKD), made on first use. Entry c holds the UTF-8 of the decomposition of c at
 * bytes[offset, offset + length), or length 0 when c maps to itself, and the canonical combining
 * classes of the first and last code point of the decomposition. utf8proc decomposes every code
 * point on its own and then puts runs of combining marks in canonical order; a string whose
 * decomposition is not already in that order is left to utf8proc.
 */
struct DecompositionTable {
    struct Entry {
        std::uint32_t offset;
        std::uint8_t length;
        std::uint8_t first, last;
        /** Whether the decomposition itself is not in canonical order. */
        bool unordered;
    };
    std::vector<Entry> map;
    std::string bytes;
    /** Largest ratio of the UTF-8 length of a decomposition to that of its code point. */
    std::size_t growth = 1;
};

inline std::uint8_t combining_class(std::int32_t c) {
    return static_cast<std::uint8_t>(utf8proc_get_property(c)->combining_class);
}

/** The table of `options`, which is UTF8PROC_STABLE with the flags of NFD or of NFKD. */
const DecompositionTable& decomposition_table(int options) {
    auto make = [](int flags) {
        DecompositionTable t;
        t.map.resize(0x10000);
        for (std::int32_t c = 0x80; c < 0x10000; ++c) {
            DecompositionTable::Entry& entry = t.map[static_cast<std::size_t>(c)];
            if (c >= 0xD800 && c < 0xE000) {
                entry = {0, 0, 0, 0, false};
                continue;
            }
            utf8proc_int32_t parts[32];
            utf8proc_int32_t boundary = 0;
            utf8proc_ssize_t k =
                utf8proc_decompose_char(c, parts, 32, static_cast<unsigned>(flags), &boundary);
            if (k < 1 || k > 32) {
                // Not expected for a valid code point: such strings are left to utf8proc.
                entry = {0, 0, 0, 0, true};
                continue;
            }
            entry.first = combining_class(parts[0]);
            entry.last = combining_class(parts[k - 1]);
            entry.unordered = false;
            for (utf8proc_ssize_t j = 1; j < k; ++j) {
                std::uint8_t before = combining_class(parts[j - 1]);
                std::uint8_t here = combining_class(parts[j]);
                entry.unordered = entry.unordered || (here != 0 && before > here);
            }
            if (k == 1 && parts[0] == c) {
                entry.offset = 0;
                entry.length = 0;
                continue;
            }
            char utf8[32 * 4];
            std::size_t length = 0;
            for (utf8proc_ssize_t j = 0; j < k; ++j) {
                length += static_cast<std::size_t>(encode(parts[j], utf8 + length));
            }
            entry.offset = static_cast<std::uint32_t>(t.bytes.size());
            entry.length = static_cast<std::uint8_t>(length);
            t.bytes.append(utf8, length);
            std::size_t own = c < 0x800 ? 2 : 3;
            t.growth = std::max(t.growth, (length + own - 1) / own);
        }
        return t;
    };
    // Each table is made when its form is first used.
    if ((options & UTF8PROC_COMPAT) != 0) {
        static const DecompositionTable compatibility =
            make(UTF8PROC_STABLE | UTF8PROC_DECOMPOSE | UTF8PROC_COMPAT);
        return compatibility;
    }
    static const DecompositionTable canonical = make(UTF8PROC_STABLE | UTF8PROC_DECOMPOSE);
    return canonical;
}

/**
 * Decompositions of code points from 0x10000 on have at most this many bytes per byte of the
 * code point (four code points of four bytes; checked when one is made).
 */
constexpr std::size_t kWideGrowth = 4;

/**
 * Write the decomposition of the non-ASCII text `s` by table `t` (from options `options`) at
 * `out`, which has room for s.size() * max(t.growth, kWideGrowth) bytes; returns the number of
 * bytes, or kNotFound when the combining marks of the result need reordering (left to
 * utf8proc).
 */
inline std::size_t decompose_by_table(const DecompositionTable& t, int options, std::string_view s,
                                      char* out) {
    const char* p = s.data();
    const char* end = p + s.size();
    std::size_t k = 0;
    std::uint8_t last = 0; // Combining class of the last code point written.
    while (p < end) {
        if (static_cast<std::uint8_t>(*p) < 0x80) {
            out[k++] = *p++;
            last = 0;
            continue;
        }
        const char* start = p;
        std::int32_t c = decode(p);
        if (c >= 0x10000) {
            utf8proc_int32_t parts[4];
            utf8proc_int32_t boundary = 0;
            utf8proc_ssize_t n =
                utf8proc_decompose_char(c, parts, 4, static_cast<unsigned>(options), &boundary);
            if (n < 1 || n > 4) {
                return kNotFound;
            }
            for (utf8proc_ssize_t j = 0; j < n; ++j) {
                std::uint8_t here = combining_class(parts[j]);
                if (here != 0 && last > here) {
                    return kNotFound;
                }
                last = here;
                k += static_cast<std::size_t>(encode(parts[j], out + k));
            }
            continue;
        }
        const DecompositionTable::Entry& entry = t.map[static_cast<std::size_t>(c)];
        if (entry.unordered || (entry.first != 0 && last > entry.first)) {
            return kNotFound;
        }
        last = entry.last;
        if (entry.length == 0) {
            std::memcpy(out + k, start, static_cast<std::size_t>(p - start));
            k += static_cast<std::size_t>(p - start);
        } else {
            std::memcpy(out + k, t.bytes.data() + entry.offset, entry.length);
            k += entry.length;
        }
    }
    return k;
}

template <CaseMap Map>
StringElement map_case_element(StringAppender& app, std::int64_t b, const StringElement& e,
                               const Column& col, bool adopted) {
    constexpr bool kUpper = Map == CaseMap::Upper;
    if (e.length <= kInlineBytes) {
        uint8x16_t v = vld1q_u8(reinterpret_cast<const std::uint8_t*>(&e));
        // Lanes 4 to 4 + length hold the text; the length lanes and the padding stay as they are.
        uint8x16_t text =
            vandq_u8(vcgeq_u8(lane_index(), vdupq_n_u8(4)),
                     vcltq_u8(lane_index(), vdupq_n_u8(static_cast<std::uint8_t>(4 + e.length))));
        if (vmaxvq_u8(vandq_u8(v, text)) < 0x80) {
            uint8x16_t changed = vdupq_n_u8(0);
            uint8x16_t mapped = ascii_case16<kUpper>(vandq_u8(v, text), changed);
            uint8x16_t keep = vorrq_u8(text, vcltq_u8(lane_index(), vdupq_n_u8(4)));
            StringElement out;
            vst1q_u8(reinterpret_cast<std::uint8_t*>(&out),
                     vbslq_u8(text, mapped, vandq_u8(v, keep)));
            return out;
        }
    }
    std::string_view s = col.view_of(e);
    if (is_ascii(s.data(), s.size())) {
        char* w = app.scratch(b, s.size());
        bool changed = ascii_case_bytes<kUpper>(s.data(), s.size(), w);
        if (!changed && adopted && e.length > kInlineBytes) {
            return e;
        }
        return app.commit(b, s.size());
    }
    // A simple case mapping changes the UTF-8 length of a code point by at most half.
    char* w = app.scratch(b, s.size() * (Map == CaseMap::Fold ? kFoldGrowth : std::size_t{2}));
    std::size_t k = 0;
    const char* p = s.data();
    const char* end = p + s.size();
    while (p < end) {
        if (end - p >= 8) {
            std::uint64_t v = load64(p);
            if ((v & kHighBits) == 0) {
                // Eight ASCII bytes: the letters of the range get bit 0x20 flipped.
                std::uint64_t ge = v + broadcast_byte(kUpper ? 0x80 - 'a' : 0x80 - 'A');
                std::uint64_t gt = v + broadcast_byte(kUpper ? 0x80 - 'z' - 1 : 0x80 - 'Z' - 1);
                v ^= ((ge & ~gt) & kHighBits) >> 2;
                std::memcpy(w + k, &v, 8);
                k += 8;
                p += 8;
                continue;
            }
        }
        if (static_cast<std::uint8_t>(*p) < 0x80) {
            w[k++] = ascii_case<kUpper>(*p++);
            continue;
        }
        std::int32_t c = decode(p);
        if constexpr (Map == CaseMap::Fold) {
            k += fold_code_point(c, w + k);
        } else {
            std::int32_t m = c < 0x10000 ? case_table<kUpper>()[c]
                             : kUpper    ? utf8proc_toupper(c)
                                         : utf8proc_tolower(c);
            k += static_cast<std::size_t>(encode(m, w + k));
        }
    }
    return result_or_same(app, b, e, s, w, k, adopted);
}

template <CaseMap Map>
NDArray change_case_impl(const NDArray& x) {
    Column col(x);
    NDArray out = new_strings(x.shape());
    const StringHeap* adopt = adoptable(col);
    fill_strings(out, adopt, [&](StringAppender& app, std::int64_t b, std::int64_t i) {
        return map_case_element<Map>(app, b, col[i], col, adopt != nullptr);
    });
    return out;
}

// ---------------------------------------------------------------------------------------------
// Stripping

/** The code points to strip: white space, or the members of a set. */
class StripSet {
public:
    explicit StripSet(const std::optional<std::string>& chars) : space_(!chars) {
        if (!chars) {
            ascii_[0] = kAsciiSpace;
            return;
        }
        const char* p = chars->data();
        const char* end = p + chars->size();
        while (p < end) {
            std::int32_t c = decode(p);
            if (c < 0x80) {
                ascii_[static_cast<std::size_t>(c) / 64] |= std::uint64_t{1} << (c % 64);
            } else {
                others_.push_back(c);
            }
        }
    }

    bool ascii(std::uint8_t c) const { return ((ascii_[c / 64] >> (c % 64)) & 1) != 0; }

    bool other(std::int32_t c) const {
        return space_ ? is_space(c) : std::find(others_.begin(), others_.end(), c) != others_.end();
    }

private:
    bool space_;
    std::uint64_t ascii_[2] = {0, 0};
    std::vector<std::int32_t> others_;
};

// ---------------------------------------------------------------------------------------------
// Positions

/** Byte offset of code point `k` (at most the number of code points) in `n` bytes at `s`. */
inline std::size_t byte_of(const char* s, std::size_t n, std::size_t k) {
    std::size_t at = 0;
    while (k > 0 && at < n) {
        at += static_cast<std::size_t>(sequence_length(static_cast<std::uint8_t>(s[at])));
        --k;
    }
    return at;
}

/** Byte offset of the start of code point `k` before byte `end` (at most the code points there). */
inline std::size_t byte_back(const char* s, std::size_t end, std::size_t k) {
    std::size_t at = end;
    for (; k > 0 && at > 0; --k) {
        do {
            --at;
        } while (at > 0 && (static_cast<std::uint8_t>(s[at]) & 0xC0) == 0x80);
    }
    return at;
}

/**
 * byte_back(s, len, k1) as z and byte_back(s, z, k2) as a, read from one window of the last 16
 * bytes of the string of `e` (whose bytes are at s); false when the window does not hold both
 * positions. The lead bytes of the window are a mask of four bits per byte.
 */
inline bool back_in_window(const StringElement& e, const char* s, std::size_t len, std::size_t k1,
                           std::size_t k2, std::size_t& z, std::size_t& a) {
    if (k1 + k2 > 16) {
        return false;
    }
    std::size_t start = 0;
    uint8x16_t v;
    if (len <= kInlineBytes) {
        v = vextq_u8(vld1q_u8(reinterpret_cast<const std::uint8_t*>(&e)), vdupq_n_u8(0), 4);
    } else {
        // Bytes [start, start + 16) as two words inside the string, those past its end zero.
        start = len >= 16 ? len - 16 : 0;
        std::size_t high = std::min(start + 8, len - 8);
        std::uint64_t w1 = load64(s + high) >> (8 * (start + 8 - high));
        v = vcombine_u8(vcreate_u8(load64(s + start)), vcreate_u8(w1));
    }
    // Lead bytes: not 0x80 to 0xBF, that is at least -64 as signed bytes.
    uint8x16_t lead = vcgeq_s8(vreinterpretq_s8_u8(v), vdupq_n_s8(-64));
    std::uint64_t m =
        vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(lead), 4)), 0);
    std::size_t have = len - start;
    if (have < 16) {
        m &= (std::uint64_t{1} << (4 * have)) - 1;
    }
    if (start == 0) {
        m |= 0xF; // the walk stops at the first byte
    }
    // Each step goes to the highest lead below the position; the first byte is one when the
    // window starts there, and the walk stays at 0.
    auto step = [&](std::size_t& at) {
        if (at == 0) {
            return true;
        }
        if (m == 0) {
            return false;
        }
        int top = 63 - std::countl_zero(m);
        at = start + static_cast<std::size_t>(top / 4);
        m &= (std::uint64_t{1} << (top & ~3)) - 1;
        return true;
    };
    z = len;
    for (std::size_t i = 0; i < k1; ++i) {
        if (!step(z)) {
            return false;
        }
    }
    a = z;
    for (std::size_t i = 0; i < k2; ++i) {
        if (!step(a)) {
            return false;
        }
    }
    return true;
}

/**
 * The byte offsets a and z of code points k0 <= k1 < 16 of the string of element `e`, clamped to
 * its length, from one window of its first 16 bytes and without a branch on the length or the
 * bytes; `p` is where its bytes start (in the element for an inline string). `window` receives
 * the 16 bytes, zero past the end. False when the string has more than 16 bytes and code point
 * k1 does not start in the window.
 */
inline bool front_in_window(const StringElement& e, const char* p, std::size_t k0, std::size_t k1,
                            uint8x16_t& window, std::size_t& a, std::size_t& z) {
    std::size_t len = e.length;
    // Two words inside the string, the second shifted to drop the bytes the first has. An
    // inline string has 12 readable bytes with zeros after the string; a heap string has at
    // least 13 bytes.
    std::size_t have = std::max<std::size_t>(len, kInlineBytes);
    std::size_t high = std::min<std::size_t>(8, have - 8);
    std::uint64_t w1 = load64(p + high) >> (8 * (8 - high));
    window = vcombine_u8(vcreate_u8(load64(p)), vcreate_u8(w1));
    // Lanes past the end count as code point starts, so that positions past the end land at
    // or after it and are clamped to it.
    uint8x16_t past = vcgeq_u8(
        lane_index(), vdupq_n_u8(static_cast<std::uint8_t>(std::min<std::size_t>(len, 16))));
    uint8x16_t lead = vorrq_u8(vcgeq_s8(vreinterpretq_s8_u8(window), vdupq_n_s8(-64)), past);
    std::uint64_t m =
        vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(lead), 4)), 0) &
        0x1111111111111111ULL;
    for (std::size_t k = 0; k < k0; ++k) {
        m &= m - 1;
    }
    a = std::min<std::size_t>(static_cast<std::size_t>(std::countr_zero(m)) / 4, len);
    for (std::size_t k = k0; k < k1; ++k) {
        m &= m - 1;
    }
    z = std::min<std::size_t>(static_cast<std::size_t>(std::countr_zero(m)) / 4, len);
    return (m | std::uint64_t{len <= 16}) != 0;
}

} // namespace

// ---------------------------------------------------------------------------------------------

NDArray length(const NDArray& x, bool bytes, const NDArray* out) {
    Column col(x);
    const StringElement* e = col.elements();
    NDArray target = contiguous_out(x.shape(), DType::Int64, out, "length");
    if (bytes) {
        values_of<std::int64_t>(
            target, [e](std::int64_t i) { return static_cast<std::int64_t>(e[i].length); },
            kSerialCheap);
        deliver_to(target, out);
        return target;
    }
    auto* o = reinterpret_cast<std::int64_t*>(target.data());
    parallel_blocks(target.size(), kValueBlock,
                    [&](std::int64_t, std::int64_t begin, std::int64_t end) {
                        // Every element as if inline, without branches, noting the long ones; then
                        // the long ones from the heap. Mixed lengths would otherwise mispredict a
                        // branch per element.
                        std::uint32_t longs[kValueBlock];
                        std::size_t k = 0;
                        for (std::int64_t i = begin; i < end; ++i) {
                            std::uint64_t lo, hi;
                            inline_words(e[i], lo, hi);
                            o[i] = static_cast<std::int64_t>(e[i].length) - continuation_count(lo) -
                                   continuation_count(hi);
                            longs[k] = static_cast<std::uint32_t>(i - begin);
                            k += e[i].length > kInlineBytes ? 1 : 0;
                        }
                        for (std::size_t j = 0; j < k; ++j) {
                            std::int64_t i = begin + longs[j];
                            const char* p = col.bytes(e[i]);
                            std::size_t n = e[i].length;
                            if (n > 32) {
                                o[i] = static_cast<std::int64_t>(count_code_points(p, n));
                                continue;
                            }
                            // Up to 32 bytes without a loop: four words that end inside the string,
                            // each shifted so that it counts only bytes from its own offset on.
                            std::size_t c = 0;
                            for (std::size_t at = 0; at < 32; at += 8) {
                                std::size_t from = std::min(at, n - 8);
                                std::uint64_t w = load64(p + from);
                                w = at < n ? w >> (8 * (at - from)) : 0;
                                c += static_cast<std::size_t>(continuation_count(w));
                            }
                            o[i] = static_cast<std::int64_t>(n - c);
                        }
                    });
    deliver_to(target, out);
    return target;
}

NDArray change_case(const NDArray& x, CaseMap map) {
    switch (map) {
    case CaseMap::Lower:
        return change_case_impl<CaseMap::Lower>(x);
    case CaseMap::Upper:
        return change_case_impl<CaseMap::Upper>(x);
    case CaseMap::Fold:
        break;
    }
    return change_case_impl<CaseMap::Fold>(x);
}

NDArray normalize(const NDArray& x, int options) {
    Column col(x);
    NDArray out = new_strings(x.shape());
    const StringHeap* adopt = adoptable(col);
    // The decomposing forms map code point by code point from a table, the composing ones
    // through utf8proc.
    const DecompositionTable* table =
        (options & UTF8PROC_COMPOSE) == 0 ? &decomposition_table(options) : nullptr;
    std::size_t growth = table != nullptr ? std::max(table->growth, kWideGrowth) : 0;
    fill_strings(out, adopt, [&](StringAppender& app, std::int64_t b, std::int64_t i) {
        const StringElement& e = col[i];
        std::string_view s = col.view_of(e);
        // Every normalization form leaves ASCII text as it is.
        if (element_is_ascii(e, s.data())) {
            return keep_substring(app, b, e, s.data(), s.data(), s.size(), adopt != nullptr);
        }
        if (table != nullptr) {
            char* w = app.scratch(b, s.size() * growth);
            std::size_t k = decompose_by_table(*table, options, s, w);
            if (k != kNotFound) {
                return result_or_same(app, b, e, s, w, k, adopt != nullptr);
            }
        }
        std::string_view r = utf8proc_apply(s, options, "normalize");
        char* w = app.scratch(b, r.size());
        std::memcpy(w, r.data(), r.size());
        return result_or_same(app, b, e, s, w, r.size(), adopt != nullptr);
    });
    return out;
}

NDArray strip(const NDArray& x, const std::optional<std::string>& chars, bool left, bool right) {
    Column col(x);
    NDArray out = new_strings(x.shape());
    const StringHeap* adopt = adoptable(col);
    StripSet set(chars);
    fill_strings(out, adopt, [&](StringAppender& app, std::int64_t b, std::int64_t i) {
        const StringElement& e = col[i];
        const char* s = col.bytes(e);
        const char* lo = s;
        const char* hi = s + e.length;
        while (left && lo < hi) {
            auto u = static_cast<std::uint8_t>(*lo);
            if (u < 0x80) {
                if (!set.ascii(u)) {
                    break;
                }
                ++lo;
                continue;
            }
            const char* q = lo;
            if (!set.other(decode(q))) {
                break;
            }
            lo = q;
        }
        while (right && hi > lo) {
            auto u = static_cast<std::uint8_t>(hi[-1]);
            if (u < 0x80) {
                if (!set.ascii(u)) {
                    break;
                }
                --hi;
                continue;
            }
            const char* start = previous_start(lo, hi);
            const char* q = start;
            if (!set.other(decode(q))) {
                break;
            }
            hi = start;
        }
        return keep_substring(app, b, e, s, lo, static_cast<std::size_t>(hi - lo),
                              adopt != nullptr);
    });
    return out;
}

NDArray pad(const NDArray& x, std::int64_t width, Side side, std::string_view unit) {
    Column col(x);
    NDArray out = new_strings(x.shape());
    const StringHeap* adopt = adoptable(col);
    fill_strings(out, adopt, [&](StringAppender& app, std::int64_t b, std::int64_t i) {
        const StringElement& e = col[i];
        const char* s = col.bytes(e);
        auto n = static_cast<std::int64_t>(element_code_points(e, s));
        if (n >= width) {
            return keep_substring(app, b, e, s, s, e.length, adopt != nullptr);
        }
        auto missing = static_cast<std::size_t>(width - n);
        std::size_t before = side == Side::Left ? missing : side == Side::Right ? 0 : missing / 2;
        std::size_t u = unit.size();
        std::size_t total = result_length("pad", e.length, missing, u);
        char* w = app.scratch(b, total);
        char* p = w;
        if (u == 1) {
            std::memset(p, unit[0], before);
            p += before;
        } else {
            for (std::size_t k = 0; k < before; ++k, p += u) {
                std::memcpy(p, unit.data(), u);
            }
        }
        std::memcpy(p, s, e.length);
        p += e.length;
        std::size_t after = missing - before;
        if (u == 1) {
            std::memset(p, unit[0], after);
        } else {
            for (std::size_t k = 0; k < after; ++k, p += u) {
                std::memcpy(p, unit.data(), u);
            }
        }
        return app.commit(b, total);
    });
    return out;
}

NDArray slice(const NDArray& x, std::optional<std::int64_t> start,
              std::optional<std::int64_t> stop) {
    Column col(x);
    NDArray out = new_strings(x.shape());
    const StringHeap* adopt = adoptable(col);
    bool negative = (start && *start < 0) || (stop && *stop < 0);
    bool both_from_end = start && *start < 0 && (!stop || *stop < 0);
    // Positions in the first 16 code points are found in a window of the first 16 bytes, for
    // inline and heap strings, ASCII or not, alike.
    std::int64_t from_cp = start.value_or(0);
    std::int64_t to_cp = stop.value_or(-1);
    bool front = from_cp >= 0 && from_cp <= to_cp && to_cp < 16;
    auto general = [&](StringAppender& app, std::int64_t b, std::int64_t i) {
        const StringElement& e = col[i];
        const char* s = col.bytes(e);
        std::size_t len = e.length;
        if (len <= kInlineBytes) {
            std::uint64_t w0, w1;
            inline_words(e, w0, w1);
            if (((w0 | w1) & kHighBits) == 0) {
                // Short ASCII: positions are bytes, and the result comes from the element by
                // one table lookup, without a branch on the length.
                auto n = static_cast<std::int64_t>(len);
                auto clamp = [n](std::int64_t k) {
                    return std::clamp<std::int64_t>(k < 0 ? k + n : k, 0, n);
                };
                std::int64_t lo = start ? clamp(*start) : 0;
                std::int64_t hi = stop ? clamp(*stop) : n;
                return inline_from_window(
                    vld1q_u8(reinterpret_cast<const std::uint8_t*>(&e)),
                    static_cast<std::size_t>(4 + lo),
                    static_cast<std::size_t>(std::max<std::int64_t>(hi - lo, 0)));
            }
        }
        if (both_from_end) {
            // Both positions count from the end: walking back from it finds them without the
            // number of code points (a walk that reaches the start is a position clamped to 0).
            if (stop && *stop <= *start) {
                return StringElement{};
            }
            auto back = [](std::int64_t k) {
                return std::size_t{0} - static_cast<std::size_t>(k);
            };
            std::size_t k1 = stop ? back(*stop) : 0;
            std::size_t k2 = back(*start) - k1;
            std::size_t z = 0;
            std::size_t a = 0;
            if (!back_in_window(e, s, len, k1, k2, z, a)) {
                z = byte_back(s, len, k1);
                a = byte_back(s, z, k2);
            }
            return keep_substring(app, b, e, s, s + a, z - a, adopt != nullptr);
        }
        // With non-negative positions the bytes up to `stop` decide; otherwise the whole string.
        std::size_t scanned =
            negative || !stop ? len : std::min(len, static_cast<std::size_t>(*stop));
        // A string has at least 8 readable bytes at s: 12 inline, more than 12 on the heap.
        bool ascii = scanned == len ? element_is_ascii(e, s)
                     : scanned <= 8 ? (low_bytes(load64(s), scanned) & kHighBits) == 0
                                    : is_ascii(s, scanned);
        std::int64_t n = 0;
        if (ascii && scanned == len) {
            n = static_cast<std::int64_t>(len);
        } else if (ascii) {
            n = std::numeric_limits<std::int64_t>::max();
        } else if (negative) {
            n = static_cast<std::int64_t>(count_code_points(s, len));
        } else {
            n = std::numeric_limits<std::int64_t>::max();
        }
        auto clamp = [n](std::int64_t k) {
            return std::clamp<std::int64_t>(k < 0 ? k + n : k, 0, n);
        };
        std::int64_t lo = start ? clamp(*start) : 0;
        std::int64_t hi = stop ? clamp(*stop) : n;
        if (hi <= lo) {
            return StringElement{};
        }
        std::size_t a = 0, z = len;
        if (ascii) {
            a = std::min(len, static_cast<std::size_t>(lo));
            z = hi == std::numeric_limits<std::int64_t>::max()
                    ? len
                    : std::min(len, static_cast<std::size_t>(hi));
        } else if (negative) {
            // n is the code point count: positions in the second half are found from the end,
            // the start from the stop when that is nearer.
            auto from_end = static_cast<std::size_t>(n - hi);
            z = from_end <= static_cast<std::size_t>(hi)
                    ? byte_back(s, len, from_end)
                    : byte_of(s, len, static_cast<std::size_t>(hi));
            auto span = static_cast<std::size_t>(hi - lo);
            a = span <= static_cast<std::size_t>(lo)
                    ? byte_back(s, z, span)
                    : byte_of(s, len, static_cast<std::size_t>(lo));
        } else {
            a = byte_of(s, len, static_cast<std::size_t>(lo));
            z = hi == std::numeric_limits<std::int64_t>::max()
                    ? len
                    : a + byte_of(s + a, len - a, static_cast<std::size_t>(hi - lo));
        }
        return keep_substring(app, b, e, s, s + a, z - a, adopt != nullptr);
    };
    if (!front) {
        fill_strings(out, adopt, general);
        return out;
    }
    fill_string_blocks(out, adopt,
                       [&](StringAppender& app, std::int64_t b, std::int64_t begin,
                           std::int64_t end, StringElement* o) {
                           // Locals, which the element stores cannot alias, stay in registers.
                           const StringElement* elements = col.elements();
                           const Column::HeapBytes heap = col.heap_bytes();
                           const auto k0 = static_cast<std::size_t>(from_cp);
                           const auto k1 = static_cast<std::size_t>(to_cp);
                           const bool adopted = adopt != nullptr;
                           for (std::int64_t i = begin; i < end; ++i) {
                               const StringElement& e = elements[i];
                               const char* p =
                                   heap.or_inline(e, reinterpret_cast<const char*>(&e) + 4);
                               uint8x16_t window;
                               std::size_t a = 0;
                               std::size_t z = 0;
                               if (!front_in_window(e, p, k0, k1, window, a, z)) [[unlikely]] {
                                   o[i] = general(app, b, i);
                               } else if (z - a <= kInlineBytes) {
                                   o[i] = inline_from_window(window, a, z - a);
                               } else {
                                   o[i] = keep_substring(app, b, e, p, p + a, z - a, adopted);
                               }
                           }
                       });
    return out;
}

namespace {

/** f.find() in the string of element `e`, whose bytes start at `s`. */
inline std::size_t find_in(const Finder& f, const StringElement& e, const char* s,
                           std::size_t from = 0) {
    return e.length <= kInlineBytes ? f.find_inline(s, e.length, from) : f.find(s, e.length, from);
}

/** The first 16 bytes of the string of element `e` (at `s`) when it has at most 16; lanes past
 * its end are unspecified. */
inline uint8x16_t first16(const StringElement& e, const char* s) {
    std::size_t n = e.length;
    if (n <= kInlineBytes) {
        return vextq_u8(vld1q_u8(reinterpret_cast<const std::uint8_t*>(&e)), vdupq_n_u8(0), 4);
    }
    // 13 to 16 bytes: two words inside the string.
    std::uint64_t w1 = load64(s + n - 8) >> (8 * (16 - n));
    return vcombine_u8(vcreate_u8(load64(s)), vcreate_u8(w1));
}

/** The code point index (`code_points`) or byte index of the first match of f in the string of
 * element `e`, whose bytes start at `s`, or kNotFound. */
inline std::size_t first_match(const Finder& f, const StringElement& e, const char* s,
                               bool code_points) {
    if (e.length <= 16) {
        return f.find16(first16(e, s), s, e.length, code_points);
    }
    return code_points ? f.find_code_point(s, e.length) : f.find(s, e.length);
}

/**
 * When element `e` at `i` is a long text, ask for the first two lines of the text four elements
 * on: a search that stops early touches one or two lines of each long text, a pattern the
 * hardware does not fetch ahead (find in 10^5 texts of 600 bytes: 16% faster). Short texts sit
 * next to each other and gain nothing.
 */
inline void prefetch_after(const Column& text, const StringElement& current, std::int64_t i) {
    constexpr std::int64_t kAhead = 4;
    if (current.length > 128 && i + kAhead < text.size()) {
        const StringElement& e = text[i + kAhead];
        if (e.length > kInlineBytes) {
            const char* p = text.bytes(e);
            __builtin_prefetch(p);
            __builtin_prefetch(p + 64);
        }
    }
}

/** Fill `target` with the search `kind` of pattern `cols[1]` in text `cols[0]`. */
void search_into(const std::vector<Column>& cols, Search kind, const NDArray& target) {
    const Column& text = cols[0];
    const Column& pattern = cols[1];
    // One pattern for every element is prepared once.
    std::optional<Finder> fixed;
    std::string_view fixed_text;
    if (pattern.broadcast()) {
        fixed_text = pattern.size() > 0 ? pattern.view(0) : std::string_view();
        fixed.emplace(fixed_text);
    }
    auto pattern_at = [&](std::int64_t i) {
        return fixed ? fixed_text : pattern.view_of(pattern[i]);
    };
    switch (kind) {
    case Search::StartsWith: {
        if (fixed && fixed_text.size() <= 4) {
            // The first four bytes of every string sit in its element, inline or not.
            std::size_t m = fixed_text.size();
            std::uint32_t want = 0;
            std::memcpy(&want, fixed_text.data(), m);
            std::uint32_t mask = m == 4 ? 0xFFFFFFFFu : (std::uint32_t{1} << (8 * m)) - 1;
            return values_of<bool>(
                target,
                [&](std::int64_t i) {
                    const StringElement& e = text[i];
                    std::uint32_t head;
                    std::memcpy(&head, e.prefix, 4);
                    return e.length >= m && (head & mask) == want;
                },
                kSerialCheap);
        }
        return values_of<bool>(target, [&](std::int64_t i) {
            std::string_view p = pattern_at(i);
            const StringElement& e = text[i];
            return e.length >= p.size() && std::memcmp(text.bytes(e), p.data(), p.size()) == 0;
        });
    }
    case Search::EndsWith:
        if (fixed && fixed_text.size() <= 8) {
            // The last bytes as one word: from the 16 bytes of an inline element, or from the
            // word that ends a heap string (which has more than 8 bytes).
            std::size_t m = fixed_text.size();
            std::uint64_t want = 0;
            std::memcpy(&want, fixed_text.data(), m);
            return values_of<bool>(target, [&, m, want](std::int64_t i) {
                const StringElement& e = text[i];
                if (e.length < m || m == 0) {
                    return m == 0;
                }
                std::uint64_t last;
                if (e.length <= kInlineBytes) {
                    unsigned __int128 v;
                    std::memcpy(&v, &e, sizeof(v));
                    last = static_cast<std::uint64_t>(v >> (8 * (4 + e.length - m)));
                } else {
                    last = load64(text.bytes(e) + e.length - 8) >> (8 * (8 - m));
                }
                return low_bytes(last, m) == want;
            });
        }
        return values_of<bool>(target, [&](std::int64_t i) {
            std::string_view p = pattern_at(i);
            const StringElement& e = text[i];
            return e.length >= p.size() &&
                   std::memcmp(text.bytes(e) + e.length - p.size(), p.data(), p.size()) == 0;
        });
    case Search::Contains:
        return values_of<bool>(target, [&](std::int64_t i) {
            const StringElement& e = text[i];
            prefetch_after(text, e, i);
            const char* s = text.bytes(e);
            if (fixed) {
                return first_match(*fixed, e, s, false) != kNotFound;
            }
            return first_match(Finder(pattern_at(i)), e, s, false) != kNotFound;
        });
    case Search::Count:
        return values_of<std::int64_t>(target, [&](std::int64_t i) {
            const StringElement& e = text[i];
            const char* s = text.bytes(e);
            auto run = [&](const Finder& f) {
                if (f.size() == 0) {
                    // The empty pattern occurs before every code point and at the end.
                    return static_cast<std::int64_t>(count_code_points(s, e.length)) + 1;
                }
                if (f.size() == 1) {
                    return static_cast<std::int64_t>(count_byte(s, e.length, f.first()));
                }
                std::int64_t c = 0;
                for (std::size_t at = find_in(f, e, s); at != kNotFound;
                     at = find_in(f, e, s, at + f.size())) {
                    ++c;
                }
                return c;
            };
            return fixed ? run(*fixed) : run(Finder(pattern_at(i)));
        });
    case Search::Find:
    case Search::FindLast:
        break;
    }
    bool last = kind == Search::FindLast;
    return values_of<std::int64_t>(target, [&](std::int64_t i) {
        const StringElement& e = text[i];
        prefetch_after(text, e, i);
        const char* s = text.bytes(e);
        auto run = [&](const Finder& f) {
            if (!last) {
                std::size_t k = first_match(f, e, s, true);
                return k == kNotFound ? std::int64_t{-1} : static_cast<std::int64_t>(k);
            }
            std::size_t at = last ? f.rfind(s, e.length) : find_in(f, e, s);
            return at == kNotFound ? std::int64_t{-1}
                                   : static_cast<std::int64_t>(count_code_points(s, at));
        };
        return fixed ? run(*fixed) : run(Finder(pattern_at(i)));
    });
}

} // namespace

NDArray search(const std::vector<NDArray>& args, Search kind, const NDArray* out,
               const char* name) {
    Shape shape;
    std::vector<Column> cols = broadcast_columns(args, shape, name);
    bool counts = kind == Search::Count || kind == Search::Find || kind == Search::FindLast;
    NDArray target = contiguous_out(shape, counts ? DType::Int64 : DType::Bool, out, name);
    search_into(cols, kind, target);
    deliver_to(target, out);
    return target;
}

NDArray replace(const std::vector<NDArray>& args, std::int64_t limit) {
    Shape shape;
    std::vector<Column> cols = broadcast_columns(args, shape, "replace");
    const Column& text = cols[0];
    NDArray out = new_strings(shape);
    // Unchanged strings refer to the text's bytes when the text is not broadcast.
    const StringHeap* adopt = text.broadcast() ? nullptr : adoptable(text);
    std::optional<Finder> fixed;
    if (cols[1].broadcast() && shape_size(shape, "replace") > 0) {
        fixed.emplace(cols[1].view(0));
    }
    fill_strings(out, adopt, [&](StringAppender& app, std::int64_t b, std::int64_t i) {
        const StringElement& e = text[i];
        const char* s = text.bytes(e);
        std::string_view old = cols[1].view(i);
        std::string_view repl = cols[2].view(i);
        Finder local(old);
        const Finder& f = fixed ? *fixed : local;
        std::size_t hit = old.empty() || limit == 0 ? kNotFound : f.find(s, e.length);
        if (hit == kNotFound) {
            return keep_substring(app, b, e, s, s, e.length, adopt != nullptr);
        }
        // Count the replacements first, so that the result is written once.
        std::size_t hits = 0;
        for (std::size_t at = hit;
             at != kNotFound && (limit < 0 || hits < static_cast<std::size_t>(limit));
             at = f.find(s, e.length, at + old.size())) {
            ++hits;
        }
        std::size_t total =
            result_length("replace", e.length - hits * old.size(), hits, repl.size());
        char* w = app.scratch(b, total);
        char* p = w;
        std::size_t from = 0;
        std::size_t at = hit;
        for (std::size_t k = 0; k < hits; ++k) {
            std::memcpy(p, s + from, at - from);
            p += at - from;
            std::memcpy(p, repl.data(), repl.size());
            p += repl.size();
            from = at + old.size();
            if (k + 1 < hits) {
                at = f.find(s, e.length, from);
            }
        }
        std::memcpy(p, s + from, e.length - from);
        return app.commit(b, total);
    });
    return out;
}

NDArray concat(const std::vector<NDArray>& args, std::string_view separator) {
    Shape shape;
    std::vector<Column> cols = broadcast_columns(args, shape, "concat");
    NDArray out = new_strings(shape);
    std::size_t sep = separator.size();
    fill_strings(out, nullptr, [&](StringAppender& app, std::int64_t b, std::int64_t i) {
        std::size_t parts = 0;
        for (const Column& c : cols) {
            parts += c[i].length;
        }
        std::size_t total = result_length("concat", parts, cols.size() - 1, sep);
        char* w = app.scratch(b, total + kCopySlack);
        char* p = w;
        for (std::size_t k = 0; k < cols.size(); ++k) {
            if (k > 0) {
                std::memcpy(p, separator.data(), sep);
                p += sep;
            }
            const StringElement& e = cols[k][i];
            copy_string(p, e, cols[k].heap());
            p += e.length;
        }
        return app.commit(b, total);
    });
    return out;
}

namespace {

/** Four bits per byte of v (lane j at bits 4j to 4j + 3), all set where `m` is set. */
inline std::uint64_t nibbles(uint8x16_t m) {
    return vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(m), 4)), 0);
}

/** The bytes of v that are ASCII white space (as ascii_space). */
inline uint8x16_t ascii_spaces(uint8x16_t v) {
    uint8x16_t space = vceqq_u8(v, vdupq_n_u8(0x20));
    space = vorrq_u8(space, vcltq_u8(vsubq_u8(v, vdupq_n_u8(0x09)), vdupq_n_u8(5)));
    return vorrq_u8(space, vcltq_u8(vsubq_u8(v, vdupq_n_u8(0x1C)), vdupq_n_u8(4)));
}

/** Whether v holds a lead byte of a white-space code point outside ASCII (U+0085 and U+00A0
 * start with C2, the others with E1, E2 or E3). */
inline bool may_hold_wide_space(uint8x16_t v) {
    uint8x16_t lead = vorrq_u8(vceqq_u8(v, vdupq_n_u8(0xC2)),
                               vcltq_u8(vsubq_u8(v, vdupq_n_u8(0xE1)), vdupq_n_u8(3)));
    return vmaxvq_u8(lead) != 0;
}

/**
 * The white-space split of the string of element `e` (bytes at s) by blocks of 16 bytes, when
 * none of its bytes can start a white-space code point outside ASCII: calls part(begin, end)
 * for each part and sets `parts` to their number. Returns false, having called nothing, for any
 * other string.
 */
template <class Part>
bool split_ascii_space(const StringElement& e, const char* s, std::size_t n, std::int64_t& parts,
                       Part&& part) {
    auto block = [&](std::size_t at) {
        return vld1q_u8(reinterpret_cast<const std::uint8_t*>(s + at));
    };
    // The blocks: from `at`, with the first `skip` bytes already seen (the last block of a
    // string that is not a multiple of 16 overlaps the one before).
    if (n <= 16) {
        if (may_hold_wide_space(first16(e, s))) {
            return false;
        }
    } else {
        for (std::size_t at = 0; at < n; at += 16) {
            if (may_hold_wide_space(block(std::min(at, n - 16)))) {
                return false;
            }
        }
    }
    parts = 0;
    std::uint64_t carry = 0; // whether the byte before the block is part of a word
    std::size_t begin = 0;
    // Words are the runs of non-space bytes: each change between space and non-space starts
    // or ends one.
    auto feed = [&](uint8x16_t v, std::size_t base, std::size_t skip, std::size_t count) {
        std::uint64_t word = ~nibbles(ascii_spaces(v)) >> (4 * skip);
        std::uint64_t valid =
            count == 16 ? ~std::uint64_t{0} : (std::uint64_t{1} << (4 * count)) - 1;
        word &= valid;
        std::uint64_t change = (word ^ ((word << 4) | carry)) & valid & 0x1111111111111111ULL;
        while (change != 0) {
            int bit = std::countr_zero(change);
            std::size_t at = base + static_cast<std::size_t>(bit / 4);
            if (((word >> bit) & 1) != 0) {
                begin = at;
            } else {
                part(begin, at);
                ++parts;
            }
            change &= change - 1;
        }
        carry = (word >> (4 * (count - 1))) & 0xF;
    };
    if (n <= 16) {
        if (n > 0) {
            feed(first16(e, s), 0, 0, n);
        }
    } else {
        std::size_t at = 0;
        for (; at + 16 <= n; at += 16) {
            feed(block(at), at, 0, 16);
        }
        if (at < n) {
            feed(block(n - 16), at, 16 - (n - at), n - at);
        }
    }
    if (carry != 0) {
        part(begin, n);
        ++parts;
    }
    return true;
}

/**
 * Call `part(begin, end)` for the parts of [s, s + n) split as split() describes, and return
 * their number.
 */
template <class Part>
std::int64_t split_one(const char* s, std::size_t n, const std::optional<Finder>& sep,
                       std::int64_t limit, Part&& part) {
    std::int64_t parts = 0;
    if (sep && sep->size() == 1) {
        // One byte: scan words for it.
        std::size_t at = 0;
        for_each_byte(s, n, sep->first(), [&](std::size_t hit) {
            if (limit >= 0 && parts >= limit) {
                return false;
            }
            part(at, hit);
            ++parts;
            at = hit + 1;
            return true;
        });
        part(at, n);
        return parts + 1;
    }
    if (sep) {
        std::size_t at = 0;
        std::int64_t splits = 0;
        while (limit < 0 || splits < limit) {
            std::size_t hit = sep->find(s, n, at);
            if (hit == kNotFound) {
                break;
            }
            part(at, hit);
            ++parts;
            at = hit + sep->size();
            ++splits;
        }
        part(at, n);
        return parts + 1;
    }
    // Runs of white space separate the parts, and none are empty.
    auto space_at = [&](std::size_t at, std::size_t& next) {
        auto u = static_cast<std::uint8_t>(s[at]);
        if (u < 0x80) {
            next = at + 1;
            return ascii_space(u);
        }
        const char* q = s + at;
        std::int32_t c = decode(q);
        next = static_cast<std::size_t>(q - s);
        return is_space(c);
    };
    std::size_t i = 0;
    std::int64_t splits = 0;
    while (i < n) {
        std::size_t next = 0;
        while (i < n && space_at(i, next)) {
            i = next;
        }
        if (i == n) {
            break;
        }
        if (limit >= 0 && splits >= limit) {
            std::size_t e = n;
            while (e > i) {
                std::size_t start = static_cast<std::size_t>(previous_start(s + i, s + e) - s);
                std::size_t after = 0;
                if (!space_at(start, after)) {
                    break;
                }
                e = start;
            }
            part(i, e);
            ++parts;
            break;
        }
        std::size_t j = i;
        while (j < n && !space_at(j, next)) {
            j = next;
        }
        part(i, j);
        ++parts;
        ++splits;
        i = j;
    }
    return parts;
}

} // namespace

std::pair<NDArray, NDArray> split(const NDArray& x, const std::optional<std::string>& separator,
                                  std::int64_t limit) {
    Column col(x);
    const StringHeap* heap = col.heap();
    std::int64_t n = col.size();
    std::optional<Finder> sep;
    if (separator) {
        sep.emplace(*separator);
    }
    // First the number of parts of every string, then the parts at their offsets.
    NDArray offsets = NDArray::allocate(DType::Int64, {n + 1});
    auto* off = reinterpret_cast<std::int64_t*>(offsets.data());
    off[0] = 0;
    bool one_byte = sep && sep->size() == 1;
    parallel_blocks(n, kValueBlock, [&](std::int64_t, std::int64_t begin, std::int64_t end) {
        for (std::int64_t i = begin; i < end; ++i) {
            const StringElement& e = col[i];
            if (one_byte) {
                // One part more than separators, at most limit + 1.
                auto k =
                    static_cast<std::int64_t>(count_byte(col.bytes(e), e.length, sep->first()));
                off[i + 1] = 1 + (limit >= 0 ? std::min(k, limit) : k);
                continue;
            }
            std::int64_t parts = 0;
            auto none = [](std::size_t, std::size_t) {
            };
            if (!sep && limit < 0 && split_ascii_space(e, col.bytes(e), e.length, parts, none)) {
                off[i + 1] = parts;
                continue;
            }
            off[i + 1] = split_one(col.bytes(e), e.length, sep, limit, none);
        }
    });
    for (std::int64_t i = 0; i < n; ++i) {
        off[i + 1] += off[i];
    }
    NDArray values = new_strings({off[n]});
    auto* o = reinterpret_cast<StringElement*>(values.data());
    const StringHeap* adopt = may_adopt(*heap, off[n]) ? heap : nullptr;
    StringHeap& out_heap = *values.strings();
    if (adopt != nullptr) {
        out_heap.adopt(*adopt);
    }
    StringAppender app(out_heap, block_count(n, kStringBlock));
    parallel_blocks(n, kStringBlock, [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
        for (std::int64_t i = begin; i < end; ++i) {
            const StringElement& e = col[i];
            const char* s = col.bytes(e);
            StringElement* w = o + off[i];
            auto put = [&](std::size_t a, std::size_t z) {
                *w++ = keep_substring(app, b, e, s, s + a, z - a, adopt != nullptr);
            };
            std::int64_t parts = 0;
            if (!sep && limit < 0 && split_ascii_space(e, s, e.length, parts, put)) {
                continue;
            }
            split_one(s, e.length, sep, limit, put);
        }
    });
    app.publish();
    return {values, offsets};
}

NDArray join(const NDArray& values, const NDArray& offsets, std::string_view separator) {
    Column col(values.reshaped({values.size()}));
    NDArray off_copy = offsets.copy();
    const auto* o = reinterpret_cast<const std::int64_t*>(off_copy.data());
    std::int64_t n = off_copy.size() - 1;
    for (std::int64_t i = 0; i < n; ++i) {
        if (o[i] < 0 || o[i + 1] < o[i] || o[i + 1] > col.size()) {
            throw ValueError("join: offsets must be increasing and within values; pass "
                             "offsets from 0 to the length of values in increasing order");
        }
    }
    NDArray out = new_strings({n});
    const StringHeap* heap = col.heap();
    std::size_t sep = separator.size();
    fill_strings(out, nullptr, [&](StringAppender& app, std::int64_t b, std::int64_t i) {
        std::size_t parts = 0;
        for (std::int64_t k = o[i]; k < o[i + 1]; ++k) {
            parts += col[k].length;
        }
        std::size_t total =
            result_length("join", parts,
                          o[i + 1] > o[i] ? static_cast<std::size_t>(o[i + 1] - o[i] - 1) : 0, sep);
        char* w = app.scratch(b, total + kCopySlack);
        char* p = w;
        for (std::int64_t k = o[i]; k < o[i + 1]; ++k) {
            if (k > o[i]) {
                std::memcpy(p, separator.data(), sep);
                p += sep;
            }
            const StringElement& e = col[k];
            copy_string(p, e, heap);
            p += e.length;
        }
        return app.commit(b, total);
    });
    return out;
}

} // namespace pyst::strings
