// SPDX-License-Identifier: MIT
/**
 * @file
 * Formatting of arrays and scalars.
 */

#include "array/format.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <complex>
#include <cstring>
#include <vector>

#include "array/string_heap.hpp"
#include "base/error.hpp"

namespace pyst {

namespace {

/**
 * Python's float repr: shortest round-trip digits, fixed notation when the decimal exponent is in
 * [-4, 16), scientific otherwise with at least two exponent digits; integral values keep ".0".
 */
std::string python_layout(const char* scientific) {
    // `scientific` is "d[.ddd]e[+-]xx" from std::to_chars with chars_format::scientific.
    std::string text(scientific);
    bool negative = text[0] == '-';
    if (negative) {
        text.erase(0, 1);
    }
    std::size_t e = text.find('e');
    std::string mantissa = text.substr(0, e);
    int exponent = std::stoi(text.substr(e + 1));
    std::string digits;
    for (char c : mantissa) {
        if (c != '.') {
            digits += c;
        }
    }
    std::string out;
    if (exponent >= -4 && exponent < 16) {
        if (exponent < 0) {
            out = "0." + std::string(static_cast<std::size_t>(-exponent - 1), '0') + digits;
        } else if (static_cast<int>(digits.size()) <= exponent + 1) {
            out = digits +
                  std::string(static_cast<std::size_t>(exponent + 1) - digits.size(), '0') + ".0";
        } else {
            out = digits.substr(0, static_cast<std::size_t>(exponent + 1)) + "." +
                  digits.substr(static_cast<std::size_t>(exponent + 1));
        }
    } else {
        out = digits.substr(0, 1);
        if (digits.size() > 1) {
            out += "." + digits.substr(1);
        }
        out += exponent < 0 ? "e-" : "e+";
        int magnitude = std::abs(exponent);
        out += (magnitude < 10 ? "0" : "") + std::to_string(magnitude);
    }
    return (negative ? "-" : "") + out;
}

template <class F>
std::string format_floating(F value) {
    if (std::isnan(value)) {
        return "nan";
    }
    if (std::isinf(value)) {
        return value > 0 ? "inf" : "-inf";
    }
    char buffer[64];
    auto result =
        std::to_chars(buffer, buffer + sizeof(buffer) - 1, value, std::chars_format::scientific);
    *result.ptr = '\0';
    return python_layout(buffer);
}

template <class F>
std::string format_complex(std::complex<F> z) {
    // Python writes complex parts like floats but without a trailing ".0".
    auto part = [](F v) {
        std::string t = format_floating(v);
        if (t.size() > 2 && t.compare(t.size() - 2, 2, ".0") == 0) {
            t.resize(t.size() - 2);
        }
        return t;
    };
    if (z.real() == F{0} && !std::signbit(z.real())) {
        return part(z.imag()) + "j";
    }
    std::string im = part(z.imag());
    if (im[0] != '-') {
        im = "+" + im;
    }
    return "(" + part(z.real()) + im + "j)";
}

/** Python's repr of a str: single quotes unless the text contains them and no double quotes. */
std::string quote(std::string_view text) {
    bool single =
        text.find('\'') == std::string_view::npos || text.find('"') != std::string_view::npos;
    char q = single ? '\'' : '"';
    std::string out(1, q);
    for (char ch : text) {
        auto c = static_cast<unsigned char>(ch);
        if (ch == q || ch == '\\') {
            out += '\\';
            out += static_cast<char>(c);
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else if (c == '\t') {
            out += "\\t";
        } else if (c < 0x20 || c == 0x7f) {
            const char* hex = "0123456789abcdef";
            out += "\\x";
            out += hex[c >> 4];
            out += hex[c & 15];
        } else {
            out += static_cast<char>(c);
        }
    }
    out += q;
    return out;
}

std::string format_element(const char* p, DType d, const StringHeap* heap) {
    if (d == DType::String) {
        StringElement e;
        std::memcpy(&e, p, sizeof(e));
        return quote(string_of(e, heap));
    }
    return format_number(p, d);
}

} // namespace

std::size_t display_width(std::string_view text) {
    std::size_t width = 0;
    for (std::size_t i = 0; i < text.size();) {
        auto c = static_cast<unsigned char>(text[i]);
        std::uint32_t cp = c;
        std::size_t n = 1;
        if (c >= 0xF0) {
            n = 4;
            cp = c & 0x07U;
        } else if (c >= 0xE0) {
            n = 3;
            cp = c & 0x0FU;
        } else if (c >= 0xC0) {
            n = 2;
            cp = c & 0x1FU;
        }
        for (std::size_t k = 1; k < n && i + k < text.size(); ++k) {
            cp = (cp << 6U) | (static_cast<unsigned char>(text[i + k]) & 0x3FU);
        }
        bool wide = (cp >= 0x1100 && cp <= 0x115F) || (cp >= 0x2E80 && cp <= 0xA4CF) ||
                    (cp >= 0xAC00 && cp <= 0xD7A3) || (cp >= 0xF900 && cp <= 0xFAFF) ||
                    (cp >= 0xFE30 && cp <= 0xFE4F) || (cp >= 0xFF00 && cp <= 0xFF60) ||
                    (cp >= 0xFFE0 && cp <= 0xFFE6) || (cp >= 0x1F300 && cp <= 0x1FAFF) ||
                    (cp >= 0x20000 && cp <= 0x3FFFD);
        width += wide ? 2 : 1;
        i += n;
    }
    return width;
}

std::string format_number(const char* p, DType d) {
    switch (d) {
    case DType::Bool:
        return *reinterpret_cast<const bool*>(p) ? "True" : "False";
    case DType::UInt8:
        return std::to_string(*reinterpret_cast<const std::uint8_t*>(p));
    case DType::Int32: {
        std::int32_t v;
        std::memcpy(&v, p, sizeof(v));
        return std::to_string(v);
    }
    case DType::Int64: {
        std::int64_t v;
        std::memcpy(&v, p, sizeof(v));
        return std::to_string(v);
    }
    case DType::Float32: {
        float v;
        std::memcpy(&v, p, sizeof(v));
        return format_float(v);
    }
    case DType::Float64: {
        double v;
        std::memcpy(&v, p, sizeof(v));
        return format_double(v);
    }
    case DType::Complex64: {
        std::complex<float> v;
        std::memcpy(&v, p, sizeof(v));
        return format_complex(v);
    }
    case DType::Complex128: {
        std::complex<double> v;
        std::memcpy(&v, p, sizeof(v));
        return format_complex(v);
    }
    case DType::String:
        break;
    }
    throw TypeError("format_number: not a numeric dtype");
}

namespace {

/** Indices shown along an axis of extent n: all, or the edges around a "..." marker (-1). */
std::vector<std::int64_t> shown(std::int64_t n, bool summarize, std::int64_t edge) {
    std::vector<std::int64_t> out;
    if (!summarize || n <= 2 * edge) {
        for (std::int64_t i = 0; i < n; ++i) {
            out.push_back(i);
        }
        return out;
    }
    for (std::int64_t i = 0; i < edge; ++i) {
        out.push_back(i);
    }
    out.push_back(-1);
    for (std::int64_t i = n - edge; i < n; ++i) {
        out.push_back(i);
    }
    return out;
}

struct Writer {
    const NDArray& a;
    bool summarize;
    PrintOptions options;
    std::size_t width = 0;
    std::string out;

    void measure(const char* p, int axis) {
        if (axis == a.ndim()) {
            width = std::max(width, display_width(format_element(p, a.dtype(), a.strings().get())));
            return;
        }
        for (std::int64_t i :
             shown(a.shape()[static_cast<std::size_t>(axis)], summarize, options.edge_items)) {
            if (i >= 0) {
                measure(p + i * a.strides()[static_cast<std::size_t>(axis)], axis + 1);
            }
        }
    }

    void write(const char* p, int axis, std::size_t indent) {
        if (axis == a.ndim()) {
            std::string t = format_element(p, a.dtype(), a.strings().get());
            out += std::string(width - display_width(t), ' ') + t;
            return;
        }
        auto stride = a.strides()[static_cast<std::size_t>(axis)];
        auto indices =
            shown(a.shape()[static_cast<std::size_t>(axis)], summarize, options.edge_items);
        out += "[";
        bool innermost = axis == a.ndim() - 1;
        std::size_t line_start = out.rfind('\n') == std::string::npos ? 0 : out.rfind('\n') + 1;
        for (std::size_t k = 0; k < indices.size(); ++k) {
            if (k > 0) {
                out += ",";
                if (innermost) {
                    std::size_t column = out.size() - line_start;
                    if (static_cast<std::int64_t>(column + width + 2) > options.width) {
                        out += "\n" + std::string(indent + 1, ' ');
                        line_start = out.size() - indent - 1;
                    } else {
                        out += " ";
                    }
                } else {
                    out += std::string(static_cast<std::size_t>(a.ndim() - axis - 1), '\n') +
                           std::string(indent + 1, ' ');
                }
            }
            if (indices[k] < 0) {
                out += innermost ? std::string(width > 3 ? width - 3 : 0, ' ') + "..." : "...";
            } else {
                write(p + indices[k] * stride, axis + 1, indent + 1);
            }
        }
        out += "]";
    }
};

} // namespace

PrintOptions& print_options() {
    static PrintOptions options;
    return options;
}

std::string format_double(double value) {
    return format_floating(value);
}

std::string format_float(float value) {
    return format_floating(value);
}

std::string format_array(const NDArray& array) {
    const std::string prefix = "pyst.array(";
    Writer w{array, array.size() > print_options().threshold, print_options(), 0, {}};
    w.measure(array.data(), 0);
    if (array.ndim() == 0) {
        throw ValueError("format_array: zero-dimensional arrays do not exist");
    }
    w.write(array.data(), 0, prefix.size());
    return prefix + w.out + ", dtype=" + std::string(info(array.dtype()).name) + ")";
}

} // namespace pyst
