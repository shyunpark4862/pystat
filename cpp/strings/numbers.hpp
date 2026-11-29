// SPDX-License-Identifier: MIT
/**
 * @file
 * Conversions between numbers and text without allocation, for the casts of the string dtype.
 */

#pragma once

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <string_view>

namespace pyst::strings {

/** Room that format_real needs. */
inline constexpr std::size_t kRealText = 48;

/**
 * Python's repr of a float32 or float64 into `out` (kRealText bytes); returns the length.
 *
 * The shortest digits that read back to the value (std::to_chars), in fixed notation when the
 * decimal exponent is in [-4, 16) and in scientific notation with at least two exponent digits
 * otherwise; integral values keep ".0"; "nan", "inf" and "-inf" for the others.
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
    char sci[kRealText];
    auto r = std::to_chars(sci, sci + sizeof(sci), value, std::chars_format::scientific);
    const char* p = sci;
    const char* end = r.ptr;
    char* w = out;
    if (*p == '-') {
        *w++ = '-';
        ++p;
    }
    // "d[.ddd]e[+-]xx": the digits without the point, and the exponent.
    char digits[kRealText];
    std::size_t nd = 0;
    digits[nd++] = *p++;
    if (*p == '.') {
        ++p;
        while (*p != 'e') {
            digits[nd++] = *p++;
        }
    }
    ++p; // 'e'
    bool negative_exponent = *p == '-';
    ++p;
    int exponent = 0;
    for (; p < end; ++p) {
        exponent = exponent * 10 + (*p - '0');
    }
    if (negative_exponent) {
        exponent = -exponent;
    }
    if (exponent >= -4 && exponent < 16) {
        if (exponent < 0) {
            *w++ = '0';
            *w++ = '.';
            for (int k = 0; k < -exponent - 1; ++k) {
                *w++ = '0';
            }
            std::memcpy(w, digits, nd);
            w += nd;
        } else if (nd <= static_cast<std::size_t>(exponent) + 1) {
            std::memcpy(w, digits, nd);
            w += nd;
            for (std::size_t k = nd; k < static_cast<std::size_t>(exponent) + 1; ++k) {
                *w++ = '0';
            }
            *w++ = '.';
            *w++ = '0';
        } else {
            auto whole = static_cast<std::size_t>(exponent) + 1;
            std::memcpy(w, digits, whole);
            w += whole;
            *w++ = '.';
            std::memcpy(w, digits + whole, nd - whole);
            w += nd - whole;
        }
    } else {
        *w++ = digits[0];
        if (nd > 1) {
            *w++ = '.';
            std::memcpy(w, digits + 1, nd - 1);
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
    }
    return static_cast<std::size_t>(w - out);
}

/**
 * Read `text` as a decimal number [+-]digits[.digits][(e|E)[+-]digits] (digits on at least one
 * side of the point) of at most 19 significant digits whose value is a normal float64, rounded
 * to nearest with ties to even. Returns false for any other text, which callers then read the
 * general way; for the text it accepts, the value is the one std::from_chars gives.
 */
bool parse_decimal(std::string_view text, double& value);

} // namespace pyst::strings
