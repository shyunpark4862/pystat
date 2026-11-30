// SPDX-License-Identifier: MIT
/**
 * @file
 * Conversions between numbers and text without allocation, for the casts of the string dtype.
 */

#pragma once

#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <type_traits>

namespace pyst::detail {

/** Room that format_real needs. */
inline constexpr std::size_t kRealText = 48;

/**
 * The shortest decimal f 10^e (f without trailing zeros) that reads back to |v|, for finite
 * nonzero normal float64 v; among several of that length, the one nearest to v (Schubfach).
 * Returns false for subnormal v.
 */
bool shortest_decimal(double v, std::uint64_t& f, int& e);

/** Eight decimal figures of `x` < 10^8 at `out`, as four independent pairs. */
inline void write_eight(std::uint32_t x, char* out) {
    static constexpr char kPairs[] = "00010203040506070809101112131415161718192021222324"
                                     "25262728293031323334353637383940414243444546474849"
                                     "50515253545556575859606162636465666768697071727374"
                                     "75767778798081828384858687888990919293949596979899";
    std::uint32_t hi = x / 10000, lo = x % 10000;
    std::memcpy(out, kPairs + 2 * (hi / 100), 2);
    std::memcpy(out + 2, kPairs + 2 * (hi % 100), 2);
    std::memcpy(out + 4, kPairs + 2 * (lo / 100), 2);
    std::memcpy(out + 6, kPairs + 2 * (lo % 100), 2);
}

/**
 * The decimal figures of 0 < f < 10^17 at `out` (without leading zeros); returns their number.
 * The figures are written as 17 with leading zeros, in independent groups of eight, then moved.
 */
inline std::size_t write_figures(std::uint64_t f, char* out) {
    static constexpr std::uint64_t kPow10[] = {1ULL,
                                               10ULL,
                                               100ULL,
                                               1000ULL,
                                               10000ULL,
                                               100000ULL,
                                               1000000ULL,
                                               10000000ULL,
                                               100000000ULL,
                                               1000000000ULL,
                                               10000000000ULL,
                                               100000000000ULL,
                                               1000000000000ULL,
                                               10000000000000ULL,
                                               100000000000000ULL,
                                               1000000000000000ULL,
                                               10000000000000000ULL,
                                               100000000000000000ULL};
    // Number of figures: from the bit length, then one comparison (1233 / 4096 ~ log10 2).
    auto t = static_cast<std::size_t>((std::bit_width(f) * 1233) >> 12);
    std::size_t n = t + (f >= kPow10[t] ? 1 : 0);
    char buffer[40];
    std::uint64_t mid = f % 10000000000000000ULL;
    buffer[0] = static_cast<char>('0' + f / 10000000000000000ULL);
    write_eight(static_cast<std::uint32_t>(mid / 100000000), buffer + 1);
    write_eight(static_cast<std::uint32_t>(mid % 100000000), buffer + 9);
    std::memcpy(out, buffer + 17 - n, 17);
    return n;
}

/**
 * Python's float layout of `nd` digits (the first nonzero) times 10^exponent, the exponent being
 * that of the first digit, into `w`; returns the end. Fixed notation when the exponent is in
 * [-4, 16), scientific with at least two exponent digits otherwise; integers keep ".0".
 */
inline char* python_layout(const char* digits, std::size_t nd, int exponent, char* w) {
    // Figures move in fixed 24-byte copies (inlined, no call); `digits` has kRealText readable
    // bytes and `w` room for kRealText, so the bytes past the text are scratch.
    auto copy = [](char* d, const char* s) {
        std::memcpy(d, s, 24);
    };
    if (exponent >= -4 && exponent < 16) {
        if (exponent < 0) {
            *w++ = '0';
            *w++ = '.';
            for (int k = 0; k < -exponent - 1; ++k) {
                *w++ = '0';
            }
            copy(w, digits);
            return w + nd;
        }
        auto whole = static_cast<std::size_t>(exponent) + 1;
        if (nd <= whole) {
            copy(w, digits);
            w += nd;
            for (std::size_t k = nd; k < whole; ++k) {
                *w++ = '0';
            }
            *w++ = '.';
            *w++ = '0';
            return w;
        }
        copy(w, digits);
        w += whole;
        *w++ = '.';
        copy(w, digits + whole);
        return w + nd - whole;
    }
    *w++ = digits[0];
    if (nd > 1) {
        *w++ = '.';
        copy(w, digits + 1);
        w += nd - 1;
    }
    *w++ = 'e';
    *w++ = exponent < 0 ? '-' : '+';
    int magnitude = exponent < 0 ? -exponent : exponent;
    if (magnitude >= 100) {
        *w++ = static_cast<char>('0' + magnitude / 100);
    }
    *w++ = static_cast<char>('0' + magnitude / 10 % 10);
    *w++ = static_cast<char>('0' + magnitude % 10);
    return w;
}

/**
 * Python's repr of a float32 or float64 into `out` (kRealText bytes); returns the length: the
 * shortest digits that read back to the value in python_layout; "nan", "inf" and "-inf" for the
 * others.
 */
template <class F>
std::size_t format_real(F value, char* out) {
    if (std::isnan(value)) {
        std::memcpy(out, "nan", 3);
        return 3;
    }
    if (std::isinf(value)) {
        std::memcpy(out, value > 0 ? "inf" : "-inf", value > 0 ? 3 : 4);
        return value > 0 ? 3 : 4;
    }
    char* w = out;
    if (std::signbit(value)) {
        *w++ = '-';
    }
    char digits[kRealText];
    std::size_t nd = 0;
    int exponent = 0;
    int e10 = 0;
    if (value == F{0}) {
        digits[nd++] = '0';
    } else if (std::uint64_t f = 0;
               std::is_same_v<F, double> && shortest_decimal(static_cast<double>(value), f, e10)) {
        nd = write_figures(f, digits);
        exponent = e10 + static_cast<int>(nd) - 1;
    } else {
        // "d[.ddd]e[+-]xx" from std::to_chars: the digits without the point, and the exponent.
        char sci[kRealText];
        auto r = std::to_chars(sci, sci + sizeof(sci), value, std::chars_format::scientific);
        const char* p = sci + (sci[0] == '-' ? 1 : 0);
        digits[nd++] = *p++;
        if (*p == '.') {
            ++p;
            while (*p != 'e') {
                digits[nd++] = *p++;
            }
        }
        ++p;
        bool negative_exponent = *p == '-';
        ++p;
        for (; p < r.ptr; ++p) {
            exponent = exponent * 10 + (*p - '0');
        }
        if (negative_exponent) {
            exponent = -exponent;
        }
    }
    return static_cast<std::size_t>(python_layout(digits, nd, exponent, w) - out);
}

/**
 * Read `text` as a decimal number [+-]digits[.digits][(e|E)[+-]digits] (digits on at least one
 * side of the point) of at most 19 significant digits whose value is a normal float64, rounded
 * to nearest with ties to even. Returns false for any other text, which callers then read the
 * general way; for the text it accepts, the value is the one std::from_chars gives.
 */
bool parse_decimal(std::string_view text, double& value);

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
 * Read the `n` bytes at `p` as [+-]digits with 1 to 18 digits, the value std::from_chars gives.
 * Returns false for any other text, which callers then read the general way. The bytes
 * p[0, max(n, 9)) must be readable: the figures are read in groups of eight from the end, the
 * first group, with what is left, from the 8 bytes after the sign moved behind '0's.
 */
inline bool parse_short_integer(const char* p, std::size_t n, std::int64_t& value) {
    std::size_t skip = n > 0 && (p[0] == '-' || p[0] == '+') ? 1 : 0;
    std::size_t m = n - skip;
    if (m == 0 || m > 18) {
        return false;
    }
    const char* d = p + skip;
    std::size_t head = (m - 1) % 8 + 1;
    std::uint64_t g;
    std::memcpy(&g, d, 8);
    auto shift = static_cast<unsigned>(8 * (8 - head));
    g = (g << shift) | (0x3030303030303030ULL & ((std::uint64_t{1} << shift) - 1));
    bool ok = eight_digits(g);
    std::uint64_t x = eight_digit_value(g);
    for (std::size_t at = head; at < m; at += 8) {
        std::memcpy(&g, d + at, 8);
        ok = ok && eight_digits(g);
        x = x * 100000000 + eight_digit_value(g);
    }
    // Negated as unsigned: x is below 10^18 when ok, any value otherwise.
    value = static_cast<std::int64_t>(p[0] == '-' ? 0 - x : x);
    return ok;
}

} // namespace pyst::detail
