// SPDX-License-Identifier: MIT
/**
 * @file
 * Element conversion kernels for every pair of numeric dtypes.
 */

#include "array/cast.hpp"

#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "array/format.hpp"
#include "array/iterate.hpp"
#include "array/string_heap.hpp"
#include "base/error.hpp"

namespace pyst {

namespace {

template <class T>
struct is_complex : std::false_type {};
template <class T>
struct is_complex<std::complex<T>> : std::true_type {};

/** 2^k as a floating-point constant. */
template <class F>
constexpr F power_of_two(int k) {
    F r{1};
    for (int i = 0; i < k; ++i) {
        r *= F{2};
    }
    return r;
}

/** Integer to floating point; `lossy` when rounding changed the value. */
template <class To, class From>
To int_to_float(From v, bool& lossy) {
    To r = static_cast<To>(v);
    // 2^digits of From is the first value that cannot round-trip through From.
    constexpr To limit = static_cast<To>(std::numeric_limits<From>::max()) + static_cast<To>(1);
    if (r >= limit || static_cast<From>(r) != v) {
        lossy = true;
    }
    return r;
}

/** Floating point to integer: truncate toward zero, saturate out of range, nan to zero. */
template <class To, class From>
To float_to_int(From v, bool& lossy) {
    if (std::isnan(v)) {
        lossy = true;
        return 0;
    }
    From t = std::trunc(v);
    if (t != v) {
        lossy = true;
    }
    // Bounds as powers of two are exact in every floating-point type used here.
    constexpr From upper = power_of_two<From>(std::numeric_limits<To>::digits);
    constexpr From lower = std::is_signed_v<To> ? -upper : From{0};
    if (t >= upper) {
        lossy = true;
        return std::numeric_limits<To>::max();
    }
    if (t < lower) {
        lossy = true;
        return std::numeric_limits<To>::min();
    }
    return static_cast<To>(t);
}

/** Between floating-point types; `lossy` only when a finite value overflows or underflows. */
template <class To, class From>
To float_to_float(From v, bool& lossy) {
    To r = static_cast<To>(v);
    if constexpr (sizeof(To) < sizeof(From)) {
        if ((std::isfinite(v) && !std::isfinite(r)) || (v != From{0} && r == To{0})) {
            lossy = true;
        }
    }
    return r;
}

/** Conversion of one real (non-complex) value. */
template <class To, class From>
To convert_real(From v, bool& lossy) {
    if constexpr (std::is_same_v<To, bool>) {
        return v != From{0};
    } else if constexpr (std::is_same_v<From, bool>) {
        return static_cast<To>(v ? 1 : 0);
    } else if constexpr (std::is_integral_v<From> && std::is_integral_v<To>) {
        if (!std::in_range<To>(v)) {
            lossy = true;
        }
        // Conversion between integer types is modular (wraps).
        return static_cast<To>(v);
    } else if constexpr (std::is_integral_v<From>) {
        return int_to_float<To>(v, lossy);
    } else if constexpr (std::is_integral_v<To>) {
        return float_to_int<To>(v, lossy);
    } else {
        return float_to_float<To>(v, lossy);
    }
}

template <class To, class From>
To convert(From v, bool& lossy) {
    if constexpr (is_complex<From>::value && is_complex<To>::value) {
        using P = typename To::value_type;
        bool a = false, b = false;
        P re = float_to_float<P>(v.real(), a);
        P im = float_to_float<P>(v.imag(), b);
        lossy = a || b;
        return To(re, im);
    } else if constexpr (is_complex<From>::value) {
        if constexpr (std::is_same_v<To, bool>) {
            return v != From{};
        } else {
            if (v.imag() != typename From::value_type{0}) {
                lossy = true;
            }
            bool part = false;
            To r = convert_real<To>(v.real(), part);
            lossy = lossy || part;
            return r;
        }
    } else if constexpr (is_complex<To>::value) {
        using P = typename To::value_type;
        return To(convert_real<P>(v, lossy), P{0});
    } else {
        return convert_real<To>(v, lossy);
    }
}

using CastKernel = std::int64_t (*)(char* dst, std::int64_t dst_step, const char* src,
                                    std::int64_t src_step, std::int64_t n);

template <class To, class From>
std::int64_t cast_kernel(char* dst, std::int64_t dst_step, const char* src, std::int64_t src_step,
                         std::int64_t n) {
    std::int64_t changed = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        From v;
        std::memcpy(&v, src + i * src_step, sizeof(From));
        bool lossy = false;
        To r = convert<To>(v, lossy);
        changed += lossy ? 1 : 0;
        std::memcpy(dst + i * dst_step, &r, sizeof(To));
    }
    return changed;
}

constexpr int kNumeric = 8; // every dtype before String

template <int To, int From>
constexpr CastKernel kernel_for() {
    return &cast_kernel<element_t<static_cast<DType>(To)>, element_t<static_cast<DType>(From)>>;
}

template <int To, std::size_t... From>
constexpr std::array<CastKernel, kNumeric> row(std::index_sequence<From...>) {
    return {kernel_for<To, static_cast<int>(From)>()...};
}

template <std::size_t... To>
constexpr std::array<std::array<CastKernel, kNumeric>, kNumeric> table(std::index_sequence<To...>) {
    return {row<static_cast<int>(To)>(std::make_index_sequence<kNumeric>{})...};
}

const auto kCastTable = table(std::make_index_sequence<kNumeric>{});

CastKernel lookup(DType from, DType to) {
    return kCastTable[static_cast<std::size_t>(to)][static_cast<std::size_t>(from)];
}

std::string_view trim(std::string_view t) {
    while (!t.empty() && std::isspace(static_cast<unsigned char>(t.front()))) {
        t.remove_prefix(1);
    }
    while (!t.empty() && std::isspace(static_cast<unsigned char>(t.back()))) {
        t.remove_suffix(1);
    }
    return t;
}

bool equal_ignoring_case(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

/** A real number written as Python reads floats: decimal, exponent, inf, infinity or nan. */
std::optional<double> parse_real(std::string_view t) {
    t = trim(t);
    if (t.empty()) {
        return std::nullopt;
    }
    std::string_view body = t;
    bool negative = false;
    if (body.front() == '+' || body.front() == '-') {
        negative = body.front() == '-';
        body.remove_prefix(1);
    }
    if (equal_ignoring_case(body, "inf") || equal_ignoring_case(body, "infinity")) {
        return negative ? -std::numeric_limits<double>::infinity()
                        : std::numeric_limits<double>::infinity();
    }
    if (equal_ignoring_case(body, "nan")) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double v = 0;
    const char* begin = t.data() + (t.front() == '+' ? 1 : 0);
    auto r = std::from_chars(begin, t.data() + t.size(), v);
    if (r.ec != std::errc() || r.ptr != t.data() + t.size()) {
        return std::nullopt;
    }
    return v;
}

std::optional<std::int64_t> parse_integer(std::string_view t) {
    t = trim(t);
    if (!t.empty() && t.front() == '+') {
        t.remove_prefix(1);
    }
    std::int64_t v = 0;
    auto r = std::from_chars(t.data(), t.data() + t.size(), v);
    if (t.empty() || r.ec != std::errc() || r.ptr != t.data() + t.size()) {
        return std::nullopt;
    }
    return v;
}

/** A complex number in Python's forms: "a", "bj", "a+bj", "a-bj", optionally in parentheses. */
std::optional<std::complex<double>> parse_complex(std::string_view t) {
    t = trim(t);
    if (t.size() >= 2 && t.front() == '(' && t.back() == ')') {
        t = trim(t.substr(1, t.size() - 2));
    }
    if (t.empty()) {
        return std::nullopt;
    }
    if (t.back() != 'j' && t.back() != 'J') {
        auto re = parse_real(t);
        return re ? std::optional<std::complex<double>>({*re, 0.0}) : std::nullopt;
    }
    std::string_view body = t.substr(0, t.size() - 1);
    // The imaginary part starts at the last sign that does not belong to an exponent.
    std::size_t split = std::string_view::npos;
    for (std::size_t i = body.size(); i-- > 1;) {
        if ((body[i] == '+' || body[i] == '-') && body[i - 1] != 'e' && body[i - 1] != 'E') {
            split = i;
            break;
        }
    }
    auto imaginary = [](std::string_view s) -> std::optional<double> {
        if (s.empty() || s == "+") {
            return 1.0;
        }
        if (s == "-") {
            return -1.0;
        }
        return parse_real(s);
    };
    if (split == std::string_view::npos) {
        auto im = imaginary(body);
        return im ? std::optional<std::complex<double>>({0.0, *im}) : std::nullopt;
    }
    auto re = parse_real(body.substr(0, split));
    auto im = imaginary(body.substr(split));
    if (!re || !im) {
        return std::nullopt;
    }
    return std::complex<double>(*re, *im);
}

template <class T>
void store_value(char* p, T v) {
    std::memcpy(p, &v, sizeof(T));
}

/** Parse one string into an element of `to`; returns false when the text was unreadable. */
bool parse_into(std::string_view text, DType to, char* out) {
    switch (to) {
    case DType::Bool: {
        std::string_view t = trim(text);
        bool yes = equal_ignoring_case(t, "true");
        store_value(out, yes);
        return yes || equal_ignoring_case(t, "false");
    }
    case DType::UInt8:
    case DType::Int32:
    case DType::Int64: {
        auto v = parse_integer(text);
        std::int64_t w = v.value_or(0);
        bool ok = v.has_value();
        if (to == DType::UInt8) {
            ok = ok && w >= 0 && w <= 255;
            store_value(out, static_cast<std::uint8_t>(ok ? w : 0));
        } else if (to == DType::Int32) {
            ok = ok && std::in_range<std::int32_t>(w);
            store_value(out, static_cast<std::int32_t>(ok ? w : 0));
        } else {
            store_value(out, ok ? w : std::int64_t{0});
        }
        return ok;
    }
    case DType::Float32:
    case DType::Float64: {
        auto v = parse_real(text);
        double d = v.value_or(std::numeric_limits<double>::quiet_NaN());
        if (to == DType::Float32) {
            store_value(out, static_cast<float>(d));
        } else {
            store_value(out, d);
        }
        return v.has_value();
    }
    case DType::Complex64:
    case DType::Complex128: {
        auto v = parse_complex(text);
        double nan = std::numeric_limits<double>::quiet_NaN();
        std::complex<double> z = v.value_or(std::complex<double>(nan, nan));
        if (to == DType::Complex64) {
            store_value(out, std::complex<float>(static_cast<float>(z.real()),
                                                 static_cast<float>(z.imag())));
        } else {
            store_value(out, z);
        }
        return v.has_value();
    }
    case DType::String:
        break;
    }
    return false;
}

/** Casts in which `source` or `target` is a string array. */
void string_cast_into(const NDArray& source, const NDArray& target, WarningFlags& flags) {
    if (source.dtype() == DType::String && target.dtype() == DType::String) {
        copy_into(source, target);
        flags.total += target.size();
        return;
    }
    std::int64_t failed = 0;
    const StringHeap* from = source.strings().get();
    StringHeap* heap = target.strings().get();
    std::int64_t item = source.itemsize();
    std::array<char*, 2> base{target.data(), source.data()};
    std::array<Shape, 2> strides{target.strides(), broadcast_strides(source, target.shape())};
    // String building appends to one heap, so this loop runs on one thread.
    Shape shape = target.shape();
    std::int64_t n = target.size();
    Shape index(shape.size(), 0);
    for (std::int64_t k = 0; k < n; ++k) {
        char* dst = base[0];
        const char* src = base[1];
        for (std::size_t d = 0; d < shape.size(); ++d) {
            dst += index[d] * strides[0][d];
            src += index[d] * strides[1][d];
        }
        if (target.dtype() == DType::String) {
            StringElement e = heap->make(format_number(src, source.dtype()));
            std::memcpy(dst, &e, sizeof(e));
        } else {
            StringElement e;
            std::memcpy(&e, src, sizeof(e));
            failed += parse_into(string_of(e, from), target.dtype(), dst) ? 0 : 1;
        }
        for (std::size_t d = shape.size(); d-- > 0;) {
            if (++index[d] < shape[d]) {
                break;
            }
            index[d] = 0;
        }
    }
    (void)item;
    flags.add(Warning::Cast, failed);
    flags.total += n;
}

} // namespace

void cast_into(const NDArray& source, const NDArray& target, WarningFlags& flags) {
    if (source.dtype() == DType::String || target.dtype() == DType::String) {
        string_cast_into(source, target, flags);
        return;
    }
    CastKernel kernel = lookup(source.dtype(), target.dtype());
    std::vector<std::int64_t> changed(
        static_cast<std::size_t>(loop_blocks_upper_bound(target.shape())), 0);
    std::array<char*, 2> base{target.data(), source.data()};
    std::array<Shape, 2> strides{target.strides(), broadcast_strides(source, target.shape())};
    strided_loop<2>(target.shape(), base, strides,
                    [&](std::int64_t block, std::array<char*, 2> p, std::array<std::int64_t, 2> s,
                        std::int64_t n) {
                        changed[static_cast<std::size_t>(block)] +=
                            kernel(p[0], s[0], p[1], s[1], n);
                    });
    std::int64_t total_changed = 0;
    for (std::int64_t c : changed) {
        total_changed += c;
    }
    flags.add(Warning::Cast, total_changed);
    flags.total += target.size();
}

NDArray cast(const NDArray& source, DType to, WarningFlags& flags) {
    NDArray out = NDArray::allocate(to, source.shape());
    cast_into(source, out, flags);
    return out;
}

} // namespace pyst
