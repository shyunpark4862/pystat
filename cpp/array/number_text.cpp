// SPDX-License-Identifier: MIT
/**
 * @file
 * Decimal text to float64 by the Eisel-Lemire algorithm, and float64 to its shortest decimal
 * by Schubfach.
 *
 * A decimal w * 10^q with w < 10^19 is converted by one (rarely two) 64 x 64-bit products of w
 * with a 128-bit approximation of 5^q, which give the 55 leading bits of the value; these are
 * provably enough to round correctly (D. Lemire, "Number Parsing at a Gigabyte per Second",
 * Software: Practice and Experience 51, 2021; N. Mushtak and D. Lemire, "Fast number parsing
 * without fallback", Software: Practice and Experience 53, 2023). Text outside this form, values
 * outside the normal range and longer digit strings are left to the general reader.
 */

#include "array/number_text.hpp"

#include <bit>
#include <cstdint>
#include <cstring>

namespace pyst::detail {

namespace {

#include "array/decimal_table.inc"

struct Product {
    std::uint64_t high, low;
};

inline Product multiply(std::uint64_t a, std::uint64_t b) {
    unsigned __int128 r = static_cast<unsigned __int128>(a) * b;
    return {static_cast<std::uint64_t>(r >> 64), static_cast<std::uint64_t>(r)};
}

/** w * 10^q as the bits of a normal float64, or false when it is not one. */
bool eisel_lemire(std::uint64_t w, std::int64_t q, std::uint64_t& bits) {
    if (q < kSmallestPowerOfFive || q > kLargestPowerOfFive) {
        return false;
    }
    int lz = std::countl_zero(w);
    w <<= lz;
    const std::uint64_t* power = kPowersOfFive[q - kSmallestPowerOfFive];
    Product p = multiply(w, power[0]);
    // 55 bits are needed: 52 explicit, the implicit one, one for rounding and one that the
    // product may lack. When the bits below them are all ones, the low word decides.
    constexpr std::uint64_t kBelow = 0xFFFFFFFFFFFFFFFFULL >> 55;
    if ((p.high & kBelow) == kBelow) {
        Product second = multiply(w, power[1]);
        p.low += second.high;
        if (second.high > p.low) {
            ++p.high;
        }
    }
    int upper = static_cast<int>(p.high >> 63);
    int shift = upper + 64 - 52 - 3;
    std::uint64_t mantissa = p.high >> shift;
    // Binary exponent: floor(log2(10^q)) + 63 from the product, plus the bias.
    auto power2 = static_cast<std::int32_t>(((152170 + 65536) * q) >> 16) + 63 + upper - lz + 1023;
    if (power2 <= 0) {
        return false; // Subnormal or zero.
    }
    // Ties round to even; a tie needs 5^q to fit in 64 bits, so q is small.
    if (p.low <= 1 && q >= -4 && q <= 23 && (mantissa & 3) == 1 && (mantissa << shift) == p.high) {
        mantissa &= ~std::uint64_t{1};
    }
    mantissa += mantissa & 1;
    mantissa >>= 1;
    if (mantissa >= (std::uint64_t{2} << 52)) {
        mantissa = std::uint64_t{1} << 52;
        ++power2;
    }
    mantissa &= ~(std::uint64_t{1} << 52);
    if (power2 >= 0x7FF) {
        return false; // Overflow.
    }
    bits = mantissa | (static_cast<std::uint64_t>(power2) << 52);
    return true;
}

inline bool is_digit(char c) {
    return static_cast<unsigned char>(c - '0') < 10;
}

/** Whether the 8 bytes of `v` are all ASCII digits. */
inline bool eight_digits(std::uint64_t v) {
    return ((v & 0xF0F0F0F0F0F0F0F0ULL) |
            (((v + 0x0606060606060606ULL) & 0xF0F0F0F0F0F0F0F0ULL) >> 4)) == 0x3333333333333333ULL;
}

/**
 * The value of 8 ASCII digits in `v` (first digit in the low byte), by three multiplications
 * that combine pairs, then quadruples (D. Lemire, "Number Parsing at a Gigabyte per Second",
 * 2021, section 7).
 */
inline std::uint64_t eight_digit_value(std::uint64_t v) {
    constexpr std::uint64_t kMask = 0x000000FF000000FFULL;
    constexpr std::uint64_t kMul1 = 100 + (1000000ULL << 32);
    constexpr std::uint64_t kMul2 = 1 + (10000ULL << 32);
    v -= 0x3030303030303030ULL;
    v = (v * 10) + (v >> 8);
    return (((v & kMask) * kMul1) + (((v >> 16) & kMask) * kMul2)) >> 32;
}

/**
 * Add the decimal figures at p to w, skipping leading zeros while w has none yet; stops at the
 * first other byte. Returns false when more than 19 significant figures occur.
 */
inline bool read_figures(const char*& p, const char* end, std::uint64_t& w, int& figures) {
    if (figures == 0) {
        while (p < end && *p == '0') {
            ++p;
        }
    }
    while (end - p >= 8 && figures <= 11) {
        std::uint64_t v;
        std::memcpy(&v, p, 8);
        if (!eight_digits(v)) {
            break;
        }
        w = w * 100000000 + eight_digit_value(v);
        figures += 8;
        p += 8;
    }
    while (p < end && is_digit(*p)) {
        if (figures == 19) {
            return false;
        }
        w = w * 10 + static_cast<std::uint64_t>(*p - '0');
        ++figures;
        ++p;
    }
    return true;
}

} // namespace

bool parse_decimal(std::string_view text, double& value) {
    const char* p = text.data();
    const char* end = p + text.size();
    if (p == end) {
        return false;
    }
    bool negative = *p == '-';
    if (*p == '-' || *p == '+') {
        ++p;
    }
    std::uint64_t w = 0;
    int figures = 0; // Significant figures in w (leading zeros do not count).
    std::int64_t exponent = 0;
    const char* start = p;
    if (!read_figures(p, end, w, figures)) {
        return false;
    }
    bool any = p > start;
    if (p < end && *p == '.') {
        ++p;
        const char* fraction = p;
        if (!read_figures(p, end, w, figures)) {
            return false;
        }
        exponent -= p - fraction;
        any = any || p > fraction;
    }
    if (!any) {
        return false;
    }
    if (p < end && (*p == 'e' || *p == 'E')) {
        ++p;
        bool minus = false;
        if (p < end && (*p == '+' || *p == '-')) {
            minus = *p == '-';
            ++p;
        }
        if (p == end) {
            return false;
        }
        std::int64_t e = 0;
        while (p < end && is_digit(*p)) {
            if (e > 100000) {
                return false;
            }
            e = e * 10 + (*p - '0');
            ++p;
        }
        exponent += minus ? -e : e;
    }
    if (p != end) {
        return false;
    }
    std::uint64_t bits = 0;
    if (w != 0 && !eisel_lemire(w, exponent, bits)) {
        return false;
    }
    if (negative) {
        bits |= std::uint64_t{1} << 63;
    }
    value = std::bit_cast<double>(bits);
    return true;
}

// ---------------------------------------------------------------------------------------------
// Float64 to the shortest decimal (R. Giulietti, "The Schubfach way to render doubles", 2021).

namespace {

/** floor(log10(2^e)) for |e| <= 5456721. */
inline int floor_log10_pow2(int e) {
    return static_cast<int>((std::int64_t{e} * 661971961083LL) >> 41);
}

/** floor(log10(3/4 2^e)) for |e| <= 5456721. */
inline int floor_log10_three_quarters_pow2(int e) {
    return static_cast<int>((std::int64_t{e} * 661971961083LL - 274743187321LL) >> 41);
}

/** floor(log2(10^e)) for |e| <= 1838394. */
inline int floor_log2_pow10(int e) {
    return static_cast<int>((std::int64_t{e} * 913124641741LL) >> 38);
}

inline std::uint64_t multiply_high(std::uint64_t a, std::uint64_t b) {
    return static_cast<std::uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
}

/**
 * The product of g = g1 2^63 + g0 with cp, rounded to odd at 2^-127: the integer part of
 * g cp 2^-127 with its lowest bit set when the dropped bits are not all zero (section 9.8).
 */
inline std::uint64_t round_to_odd(std::uint64_t g1, std::uint64_t g0, std::uint64_t cp) {
    constexpr std::uint64_t kMask63 = (std::uint64_t{1} << 63) - 1;
    std::uint64_t x1 = multiply_high(g0, cp);
    std::uint64_t y0 = g1 * cp;
    std::uint64_t y1 = multiply_high(g1, cp);
    std::uint64_t z = (y0 >> 1) + x1;
    std::uint64_t vbp = y1 + (z >> 63);
    return vbp | (((z & kMask63) + kMask63) >> 63);
}

/** Section 9 of the paper: the shortest decimal of the normal value c 2^q. */
void to_decimal(int q, std::uint64_t c, std::uint64_t& f, int& e) {
    constexpr std::uint64_t kCMin = std::uint64_t{1} << 52;
    constexpr int kQMin = -1074;
    std::uint64_t out = c & 1;
    std::uint64_t cb = c << 2;
    std::uint64_t cbr = cb + 2;
    std::uint64_t cbl;
    int k;
    if (c != kCMin || q == kQMin) {
        // Regular spacing of the neighbours.
        cbl = cb - 2;
        k = floor_log10_pow2(q);
    } else {
        // At a power of two the lower neighbour is half as far.
        cbl = cb - 1;
        k = floor_log10_three_quarters_pow2(q);
    }
    int h = q + floor_log2_pow10(-k) + 2;
    const std::uint64_t* g = kPowersOfTen[k - kSmallestPowerOfTen];
    std::uint64_t vb = round_to_odd(g[0], g[1], cb << h);
    std::uint64_t vbl = round_to_odd(g[0], g[1], cbl << h);
    std::uint64_t vbr = round_to_odd(g[0], g[1], cbr << h);
    std::uint64_t s = vb >> 2;
    if (s >= 100) {
        // s' = floor(s / 10) by a multiplication (table of section 10, n = 17, m = 1).
        std::uint64_t sp10 = 10 * multiply_high(s, 115292150460684698ULL << 4);
        std::uint64_t tp10 = sp10 + 10;
        bool upin = vbl + out <= sp10 << 2;
        bool wpin = (tp10 << 2) + out <= vbr;
        if (upin != wpin) {
            f = upin ? sp10 : tp10;
            e = k;
            return;
        }
    }
    std::uint64_t t = s + 1;
    bool uin = vbl + out <= s << 2;
    bool win = (t << 2) + out <= vbr;
    if (uin != win) {
        f = uin ? s : t;
        e = k;
        return;
    }
    // Both candidates read back: the nearer one, the even one on a tie.
    std::int64_t cmp = static_cast<std::int64_t>(vb - ((s + t) << 1));
    f = cmp < 0 || (cmp == 0 && (s & 1) == 0) ? s : t;
    e = k;
}

} // namespace

bool shortest_decimal(double v, std::uint64_t& f, int& e) {
    constexpr int kP = 53;
    constexpr int kQMin = -1074;
    constexpr std::uint64_t kTMask = (std::uint64_t{1} << 52) - 1;
    auto bits = std::bit_cast<std::uint64_t>(v);
    std::uint64_t t = bits & kTMask;
    auto bq = static_cast<int>((bits >> 52) & 0x7FF);
    if (bq == 0) {
        return false; // Subnormal: left to the general writer.
    }
    int mq = -kQMin + 1 - bq;
    std::uint64_t c = (std::uint64_t{1} << 52) | t;
    if (mq > 0 && mq < kP && ((c >> mq) << mq) == c) {
        // An integer below 2^53: its digits are the shortest.
        f = c >> mq;
        e = 0;
    } else {
        to_decimal(-mq, c, f, e);
    }
    while (f % 10 == 0) {
        f /= 10;
        ++e;
    }
    return true;
}

} // namespace pyst::detail
