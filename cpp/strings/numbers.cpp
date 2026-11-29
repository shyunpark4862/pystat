// SPDX-License-Identifier: MIT
/**
 * @file
 * Decimal text to float64 by the Eisel-Lemire algorithm.
 *
 * A decimal w * 10^q with w < 10^19 is converted by one (rarely two) 64 x 64-bit products of w
 * with a 128-bit approximation of 5^q, which give the 55 leading bits of the value; these are
 * provably enough to round correctly (D. Lemire, "Number Parsing at a Gigabyte per Second",
 * Software: Practice and Experience 51, 2021; N. Mushtak and D. Lemire, "Fast number parsing
 * without fallback", Software: Practice and Experience 53, 2023). Text outside this form, values
 * outside the normal range and longer digit strings are left to the general reader.
 */

#include "strings/numbers.hpp"

#include <bit>
#include <cstdint>

#include "strings/text.hpp"

namespace pyst::strings {

namespace {

#include "strings/decimal_table.inc"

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
        std::uint64_t v = load64(p);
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

} // namespace pyst::strings
