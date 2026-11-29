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
#include "base/assert.hpp"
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
    // Strings have their own text; no caller passes them.
    PYST_ASSERT(d != DType::String);
    return {};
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

/** A finite value split for column layout: sign and integer digits, fraction digits, exponent. */
struct Parts {
    std::string whole;    ///< Sign and digits before the point.
    std::string fraction; ///< Digits after the point, without trailing zeros.
    int exponent = 0;     ///< Decimal exponent of the scientific form.
};

/** The shortest round-trip digits of `value` in fixed (`scientific` false) or scientific form. */
template <class F>
Parts parts_of(F value, bool scientific) {
    char buffer[64];
    auto result =
        std::to_chars(buffer, buffer + sizeof(buffer) - 1, value, std::chars_format::scientific);
    *result.ptr = '\0';
    std::string text(buffer);
    Parts out;
    std::string sign;
    if (text[0] == '-') {
        sign = "-";
        text.erase(0, 1);
    }
    std::size_t e = text.find('e');
    out.exponent = std::stoi(text.substr(e + 1));
    std::string digits;
    for (char c : text.substr(0, e)) {
        if (c != '.') {
            digits += c;
        }
    }
    if (scientific) {
        out.whole = sign + digits.substr(0, 1);
        out.fraction = digits.substr(1);
        return out;
    }
    if (digits == "0") {
        out.whole = sign + "0";
    } else if (out.exponent < 0) {
        out.whole = sign + "0";
        out.fraction = std::string(static_cast<std::size_t>(-out.exponent - 1), '0') + digits;
    } else {
        auto point = static_cast<std::size_t>(out.exponent) + 1;
        if (digits.size() < point) {
            digits.append(point - digits.size(), '0');
        }
        out.whole = sign + digits.substr(0, point);
        out.fraction = digits.substr(point);
    }
    return out;
}

/**
 * The layout of one column of floating-point values. Fixed notation is used when every finite
 * value would print in fixed notation on its own (decimal exponent in [-4, 16)), scientific
 * otherwise. Points line up: integer parts are right-aligned, fractions are padded on the right
 * with spaces in fixed notation and with zeros in scientific notation.
 */
template <class F>
class FloatColumn {
public:
    /** Take `value` into account; call for every value shown before any text(). */
    void add(F value) {
        if (!std::isfinite(value)) {
            return;
        }
        values_.push_back(value);
    }

    /** Fix the layout from the values added. */
    void settle() {
        for (F v : values_) {
            int e = parts_of(v, true).exponent;
            if (v != F{0} && (e < -4 || e >= 16)) {
                scientific_ = true;
            }
        }
        for (F v : values_) {
            Parts p = parts_of(v, scientific_);
            whole_ = std::max(whole_, p.whole.size());
            fraction_ = std::max(fraction_, p.fraction.size());
            exponent_ = std::max(exponent_, std::to_string(std::abs(p.exponent)).size());
        }
        values_.clear();
    }

    /** The text of `value`; `align` pads the integer part to the column's width. */
    [[nodiscard]] std::string text(F value, bool align = true) const {
        if (std::isnan(value)) {
            return "nan";
        }
        if (std::isinf(value)) {
            return value > 0 ? "inf" : "-inf";
        }
        Parts p = parts_of(value, scientific_);
        std::string out = align && p.whole.size() < whole_
                              ? std::string(whole_ - p.whole.size(), ' ') + p.whole
                              : p.whole;
        out += "." + p.fraction;
        out.append(fraction_ - p.fraction.size(), scientific_ ? '0' : ' ');
        if (scientific_) {
            std::string digits = std::to_string(std::abs(p.exponent));
            out += p.exponent < 0 ? "e-" : "e+";
            out += std::string(exponent_ - digits.size(), '0') + digits;
        }
        return out;
    }

private:
    std::vector<F> values_;
    bool scientific_ = false;
    std::size_t whole_ = 0;
    std::size_t fraction_ = 0;
    std::size_t exponent_ = 2;
};

/** The text of the elements of one array, laid out as columns of that array. */
class ElementText {
public:
    ElementText(DType d, const StringHeap* heap) : dtype_(d), heap_(heap) {}

    void add(const char* p) {
        switch (dtype_) {
        case DType::Float32:
            real32_.add(load<float>(p));
            break;
        case DType::Float64:
            real64_.add(load<double>(p));
            break;
        case DType::Complex64: {
            auto z = load<std::complex<float>>(p);
            real32_.add(z.real());
            imag32_.add(std::fabs(z.imag()));
            break;
        }
        case DType::Complex128: {
            auto z = load<std::complex<double>>(p);
            real64_.add(z.real());
            imag64_.add(std::fabs(z.imag()));
            break;
        }
        default:
            break;
        }
    }

    void settle() {
        real32_.settle();
        imag32_.settle();
        real64_.settle();
        imag64_.settle();
    }

    [[nodiscard]] std::string operator()(const char* p) const {
        switch (dtype_) {
        case DType::Float32:
            return real32_.text(load<float>(p));
        case DType::Float64:
            return real64_.text(load<double>(p));
        case DType::Complex64:
            return complex_text(load<std::complex<float>>(p), real32_, imag32_);
        case DType::Complex128:
            return complex_text(load<std::complex<double>>(p), real64_, imag64_);
        case DType::String:
            return quote(string_of(load<StringElement>(p), heap_));
        default:
            return format_number(p, dtype_);
        }
    }

private:
    template <class T>
    static T load(const char* p) {
        T v;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }

    template <class F>
    static std::string complex_text(std::complex<F> z, const FloatColumn<F>& re,
                                    const FloatColumn<F>& im) {
        // A non-finite imaginary part has no literal ("infj" is a name): complex(re, im).
        if (!std::isfinite(z.imag())) {
            std::string r = re.text(z.real(), false);
            r.erase(0, r.find_first_not_of(' '));
            return "complex(" + r + ", " + im.text(z.imag(), false) + ")";
        }
        // Padding of the imaginary fraction goes after the "j", keeping the "j" next to the digits.
        std::string imag = im.text(std::fabs(z.imag()), false);
        std::size_t digits = imag.find_last_not_of(' ') + 1;
        return re.text(z.real()) + (std::signbit(z.imag()) ? "-" : "+") + imag.substr(0, digits) +
               "j" + imag.substr(digits);
    }

    DType dtype_;
    const StringHeap* heap_;
    FloatColumn<float> real32_, imag32_;
    FloatColumn<double> real64_, imag64_;
};

struct Writer {
    const NDArray& a;
    bool summarize;
    PrintOptions options;
    bool expression; ///< repr form: elements separated by commas.
    ElementText text;
    std::size_t width = 0;
    std::string out;

    template <class Fn>
    void each(const char* p, int axis, Fn&& fn) {
        if (axis == a.ndim()) {
            fn(p);
            return;
        }
        for (std::int64_t i :
             shown(a.shape()[static_cast<std::size_t>(axis)], summarize, options.edge_items)) {
            if (i >= 0) {
                each(p + i * a.strides()[static_cast<std::size_t>(axis)], axis + 1, fn);
            }
        }
    }

    void measure() {
        each(a.data(), 0, [&](const char* p) { text.add(p); });
        text.settle();
        each(a.data(), 0, [&](const char* p) { width = std::max(width, display_width(text(p))); });
    }

    void write(const char* p, int axis, std::size_t indent) {
        if (axis == a.ndim()) {
            std::string t = text(p);
            out += std::string(width - display_width(t), ' ') + t;
            return;
        }
        auto stride = a.strides()[static_cast<std::size_t>(axis)];
        auto indices =
            shown(a.shape()[static_cast<std::size_t>(axis)], summarize, options.edge_items);
        out += "[";
        bool innermost = axis == a.ndim() - 1;
        std::size_t separator = expression ? 2 : 1;
        std::size_t line_start = out.rfind('\n') == std::string::npos ? 0 : out.rfind('\n') + 1;
        for (std::size_t k = 0; k < indices.size(); ++k) {
            if (k > 0) {
                if (expression) {
                    out += ",";
                }
                if (innermost) {
                    std::size_t column = out.size() - line_start;
                    if (static_cast<std::int64_t>(column + width + separator) > options.width) {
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

std::string layout(const NDArray& array, bool expression, std::size_t indent) {
    // pystat has no zero-dimensional arrays.
    PYST_ASSERT(array.ndim() > 0);
    Writer w{array,      array.size() > print_options().threshold,          print_options(),
             expression, ElementText(array.dtype(), array.strings().get()), 0,
             {}};
    w.measure();
    w.write(array.data(), 0, indent);
    return w.out;
}

/** Whether `pyst.array` given the printed values alone would choose dtype `d`. */
bool natural(const NDArray& array) {
    switch (array.dtype()) {
    case DType::Float64:
        return true;
    case DType::Bool:
    case DType::Int64:
    case DType::Complex128:
    case DType::String:
        return array.size() > 0;
    default:
        return false;
    }
}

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
    // An empty array with more than one axis has no nested-list form that keeps its shape.
    if (array.size() == 0 && array.ndim() != 1) {
        std::string shape = "(";
        for (std::size_t d = 0; d < array.shape().size(); ++d) {
            shape += (d > 0 ? ", " : "") + std::to_string(array.shape()[d]);
        }
        return "pyst.zeros(" + shape + "), dtype=" + std::string(info(array.dtype()).name) + ")";
    }
    const std::string prefix = "pyst.array(";
    std::string out = prefix + layout(array, true, prefix.size());
    if (!natural(array)) {
        out += ", dtype=" + std::string(info(array.dtype()).name);
    }
    return out + ")";
}

std::string format_array_values(const NDArray& array) {
    return layout(array, false, 0);
}

} // namespace pyst
