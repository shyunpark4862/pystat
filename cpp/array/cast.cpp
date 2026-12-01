// SPDX-License-Identifier: MIT
/**
 * @file
 * Element conversion kernels for every pair of numeric dtypes.
 */

#include "array/cast.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cfenv>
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

#include <arm_neon.h>

#include "array/format.hpp"
#include "array/iterate.hpp"
#include "array/number_text.hpp"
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
    // 2^digits of From is the first value that cannot round-trip through From. The round trip
    // converts a value that fits, so that the loop stays free of branches and of overflow.
    constexpr To limit = static_cast<To>(std::numeric_limits<From>::max()) + static_cast<To>(1);
    const bool over = r >= limit;
    const To back = over ? To{0} : r;
    lossy = lossy || over || static_cast<From>(back) != v;
    return r;
}

/** Floating point to integer: truncate toward zero, saturate out of range, nan to zero. */
template <class To, class From>
To float_to_int(From v, bool& lossy) {
    // Written with selects instead of early returns so that contiguous loops vectorize.
    const bool nan = std::isnan(v);
    const From t = std::trunc(v);
    // Bounds as powers of two are exact in every floating-point type used here.
    constexpr From upper = power_of_two<From>(std::numeric_limits<To>::digits);
    constexpr From lower = std::is_signed_v<To> ? -upper : From{0};
    const bool high = t >= upper;
    const bool low = t < lower;
    lossy = lossy || nan || t != v || high || low;
    // Only values inside the range are converted; nan becomes zero.
    const From inside = (nan || high || low) ? From{0} : t;
    To r = static_cast<To>(inside);
    r = high ? std::numeric_limits<To>::max() : r;
    r = low ? std::numeric_limits<To>::min() : r;
    return r;
}

/** Between floating-point types; `lossy` only when a finite value overflows or underflows. */
template <class To, class From>
To float_to_float(From v, bool& lossy) {
    To r = static_cast<To>(v);
    if constexpr (sizeof(To) < sizeof(From)) {
        lossy = lossy || (std::isfinite(v) && !std::isfinite(r)) || (v != From{0} && r == To{0});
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
        lossy = lossy || !std::in_range<To>(v);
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

/** Zero or infinite: the values that narrowing between floating-point types keeps as they are. */
template <class F>
bool zero_or_infinite(F x) {
    return x == F{0} || std::fabs(x) == std::numeric_limits<F>::infinity();
}

/**
 * float64 to int64 or int32, two lanes at a time with NEON. The conversion instruction truncates
 * toward zero, saturates out of range and turns nan into zero, which is the rule of the cast. A
 * value is lossy exactly when converting the result back does not give it, or when it is 2^63 or
 * more (2^63 - 1 rounds back to 2^63). nan compares unequal to everything.
 */
template <class To>
std::int64_t cast_float64_to_int(To* dst, const double* src, std::int64_t n) {
    std::int64_t i = 0;
    // Lanes that round-trip count one each: subtracting an all-ones mask adds 1. Four counters
    // keep the loop from waiting on one chain of additions.
    uint64x2_t kept[4] = {vdupq_n_u64(0), vdupq_n_u64(0), vdupq_n_u64(0), vdupq_n_u64(0)};
    const float64x2_t below = vdupq_n_f64(0x1.fffffffffffffp62);
    auto lanes = [&](std::int64_t at) {
        const float64x2_t v = vld1q_f64(src + at);
        const int64x2_t r = vcvtq_s64_f64(v);
        if constexpr (std::is_same_v<To, std::int64_t>) {
            vst1q_s64(dst + at, r);
            // v >= 2^63 becomes 2^63 - 1, which converts back to 2^63; against the largest
            // float64 below 2^63 in its place, the comparison fails as it should.
            return vceqq_f64(vcvtq_f64_s64(r), vminq_f64(v, below));
        } else {
            const int32x2_t narrow = vqmovn_s64(r);
            vst1_s32(dst + at, narrow);
            return vceqq_f64(vcvtq_f64_s64(vmovl_s32(narrow)), v);
        }
    };
    for (; i + 8 <= n; i += 8) {
        for (int k = 0; k < 4; ++k) {
            kept[k] = vsubq_u64(kept[k], lanes(i + 2 * k));
        }
    }
    for (; i + 2 <= n; i += 2) {
        kept[0] = vsubq_u64(kept[0], lanes(i));
    }
    const uint64x2_t total = vaddq_u64(vaddq_u64(kept[0], kept[1]), vaddq_u64(kept[2], kept[3]));
    std::int64_t changed = i - static_cast<std::int64_t>(vaddvq_u64(total));
    for (; i < n; ++i) {
        bool flag = false;
        dst[i] = float_to_int<To>(src[i], flag);
        changed += flag ? 1 : 0;
    }
    return changed;
}

/**
 * float64 to uint8, sixteen elements at a time with NEON. Values are first limited to 255 (nan
 * stays nan), then converted with the unsigned instruction, which truncates toward zero and turns
 * negative values and nan into zero: the rule of the cast. A value is lossy exactly when the
 * result converted back differs from it.
 */
std::int64_t cast_float64_to_uint8(std::uint8_t* dst, const double* src, std::int64_t n) {
    std::int64_t i = 0;
    uint64x2_t kept[2] = {vdupq_n_u64(0), vdupq_n_u64(0)};
    const float64x2_t top = vdupq_n_f64(255.0);
    for (; i + 16 <= n; i += 16) {
        std::array<uint32x4_t, 4> words;
        for (int k = 0; k < 4; ++k) {
            std::array<uint64x2_t, 2> r;
            for (int h = 0; h < 2; ++h) {
                const float64x2_t v = vld1q_f64(src + i + 4 * k + 2 * h);
                r[static_cast<std::size_t>(h)] = vcvtq_u64_f64(vminq_f64(v, top));
                const uint64x2_t same = vceqq_f64(vcvtq_f64_u64(r[static_cast<std::size_t>(h)]), v);
                kept[h] = vsubq_u64(kept[h], same);
            }
            words[static_cast<std::size_t>(k)] = vcombine_u32(vmovn_u64(r[0]), vmovn_u64(r[1]));
        }
        const uint16x8_t lo = vcombine_u16(vmovn_u32(words[0]), vmovn_u32(words[1]));
        const uint16x8_t hi = vcombine_u16(vmovn_u32(words[2]), vmovn_u32(words[3]));
        vst1q_u8(dst + i, vcombine_u8(vmovn_u16(lo), vmovn_u16(hi)));
    }
    std::int64_t changed = i - static_cast<std::int64_t>(vaddvq_u64(vaddq_u64(kept[0], kept[1])));
    for (; i < n; ++i) {
        bool flag = false;
        dst[i] = float_to_int<std::uint8_t>(src[i], flag);
        changed += flag ? 1 : 0;
    }
    return changed;
}

/** Elements per chunk of the narrowing casts, whose lossy elements are counted only in chunks
 * where a cheaper test finds some. */
constexpr std::int64_t kNarrowChunk = 16384;

/** Below this many elements the float64 to float32 cast counts its lossy elements directly. */
constexpr std::int64_t kNarrowDirect = 256;

/**
 * float64 to float32 over one chunk; true when the conversion overflowed or underflowed.
 *
 * The test is the cumulative overflow and underflow flags of the FPSR, which the conversion
 * instructions raise as a side effect: a finite value that becomes infinite overflows, and a
 * nonzero value that becomes zero underflows (an inexact subnormal result raises underflow as
 * well, and the caller's count then finds nothing). The flags are those of the calling thread;
 * their state on entry is saved and restored, so that the caller's own flags survive the cast.
 *
 * Testing the flags is defined only where FENV_ACCESS is on (C++ [cfenv.syn], C11 7.6.1), so
 * the pragma covers this function. clang then emits every conversion of it as a constrained
 * operation with strict exception semantics, which the optimizer neither folds, nor moves across
 * the calls that clear and read the flags, nor removes. The conversions are written as generic
 * vector conversions of four elements (__builtin_convertvector), which keep those semantics and
 * still become two NEON narrowing instructions and one 16-byte store; NEON conversion intrinsics
 * would be emitted with exceptions ignored, which gives no such guarantee. Checking each result
 * for zero or infinity instead takes three more vector operations per four elements and some 40%
 * more time on data in cache.
 */
bool narrow_float64_chunk(float* dst, const double* src, std::int64_t n) {
#pragma STDC FENV_ACCESS ON
    constexpr int kFlags = FE_OVERFLOW | FE_UNDERFLOW;
    std::fexcept_t saved;
    std::fegetexceptflag(&saved, kFlags);
    std::feclearexcept(kFlags);
    std::int64_t i = 0;
    // Element-aligned vectors, read and written through memcpy.
    using Double4 = double __attribute__((vector_size(32), aligned(8)));
    using Float4 = float __attribute__((vector_size(16), aligned(4)));
    for (; i + 16 <= n; i += 16) {
        for (int k = 0; k < 16; k += 4) {
            Double4 v;
            std::memcpy(&v, src + i + k, sizeof(v));
            const Float4 r = __builtin_convertvector(v, Float4);
            std::memcpy(dst + i + k, &r, sizeof(r));
        }
    }
    for (; i < n; ++i) {
        dst[i] = static_cast<float>(src[i]);
    }
    const bool raised = std::fetestexcept(kFlags) != 0;
    std::fesetexceptflag(&saved, kFlags);
    return raised;
}

/**
 * int64 to int32 over one chunk (modular), returning whether some value is out of range. v is in
 * range exactly when the high half of v + 2^31 is zero; vaddhn gives those halves, and four
 * accumulators collect them, so that the loop carries no dependency through one register.
 */
bool narrow_int64_chunk(std::int32_t* dst, const std::int64_t* src, std::int64_t n) {
    std::int64_t i = 0;
    uint32x4_t any[4] = {vdupq_n_u32(0), vdupq_n_u32(0), vdupq_n_u32(0), vdupq_n_u32(0)};
    const uint64x2_t bias = vdupq_n_u64(std::uint64_t{1} << 31);
    const auto* x = reinterpret_cast<const std::uint64_t*>(src);
    auto* out = reinterpret_cast<std::uint32_t*>(dst);
    for (; i + 16 <= n; i += 16) {
        for (int k = 0; k < 4; ++k) {
            const uint64x2_t a = vld1q_u64(x + i + 4 * k);
            const uint64x2_t b = vld1q_u64(x + i + 4 * k + 2);
            vst1q_u32(out + i + 4 * k,
                      vuzp1q_u32(vreinterpretq_u32_u64(a), vreinterpretq_u32_u64(b)));
            any[k] = vorrq_u32(any[k], vaddhn_high_u64(vaddhn_u64(a, bias), b, bias));
        }
    }
    bool found = vmaxvq_u32(vorrq_u32(vorrq_u32(any[0], any[1]), vorrq_u32(any[2], any[3]))) != 0;
    for (; i < n; ++i) {
        dst[i] = static_cast<std::int32_t>(src[i]);
        found = found || !std::in_range<std::int32_t>(src[i]);
    }
    return found;
}

/** Contiguous operands: a loop over typed pointers that clang vectorizes. */
template <class To, class From>
std::int64_t cast_contiguous(To* dst, const From* src, std::int64_t n) {
    if constexpr (std::is_same_v<From, double> &&
                  (std::is_same_v<To, std::int64_t> || std::is_same_v<To, std::int32_t>)) {
        return cast_float64_to_int(dst, src, n);
    } else if constexpr (std::is_same_v<From, double> && std::is_same_v<To, std::uint8_t>) {
        return cast_float64_to_uint8(dst, src, n);
    } else if constexpr (std::is_same_v<From, double> && std::is_same_v<To, float>) {
        // A narrowing is lossy when a finite value becomes infinite or a nonzero value becomes
        // zero. Zeros and infinities stay what they are and nan stays nan, so the lossy count of a
        // chunk is the number of zero or infinite results minus the number of zero or infinite
        // inputs, counted only where some result is zero or infinite.
        std::int64_t changed = 0;
        if (n < kNarrowDirect) {
            // Short runs count directly: writing the FPSR costs more than the count.
            for (std::int64_t i = 0; i < n; ++i) {
                dst[i] = static_cast<float>(src[i]);
                changed += (zero_or_infinite(dst[i]) ? 1 : 0) - (zero_or_infinite(src[i]) ? 1 : 0);
            }
            return changed;
        }
        for (std::int64_t start = 0; start < n; start += kNarrowChunk) {
            const std::int64_t m = std::min(kNarrowChunk, n - start);
            if (narrow_float64_chunk(dst + start, src + start, m)) {
                for (std::int64_t i = start; i < start + m; ++i) {
                    changed +=
                        (zero_or_infinite(dst[i]) ? 1 : 0) - (zero_or_infinite(src[i]) ? 1 : 0);
                }
            }
        }
        return changed;
    } else if constexpr (std::is_same_v<From, std::int64_t> && std::is_same_v<To, std::int32_t>) {
        std::int64_t changed = 0;
        for (std::int64_t start = 0; start < n; start += kNarrowChunk) {
            const std::int64_t m = std::min(kNarrowChunk, n - start);
            if (narrow_int64_chunk(dst + start, src + start, m)) {
                for (std::int64_t i = start; i < start + m; ++i) {
                    changed += std::in_range<std::int32_t>(src[i]) ? 0 : 1;
                }
            }
        }
        return changed;
    } else {
        std::int64_t changed = 0;
        for (std::int64_t i = 0; i < n; ++i) {
            bool lossy = false;
            To r = convert<To>(src[i], lossy);
            changed += lossy ? 1 : 0;
            dst[i] = r;
        }
        return changed;
    }
}

template <class To, class From>
std::int64_t cast_kernel(char* dst, std::int64_t dst_step, const char* src, std::int64_t src_step,
                         std::int64_t n) {
    if (dst_step == sizeof(To) && src_step == sizeof(From)) {
        return cast_contiguous(reinterpret_cast<To*>(dst), reinterpret_cast<const From*>(src), n);
    }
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
constexpr CastLoop kernel_for() {
    return &cast_kernel<element_t<static_cast<DType>(To)>, element_t<static_cast<DType>(From)>>;
}

template <int To, std::size_t... From>
constexpr std::array<CastLoop, kNumeric> row(std::index_sequence<From...>) {
    return {kernel_for<To, static_cast<int>(From)>()...};
}

template <std::size_t... To>
constexpr std::array<std::array<CastLoop, kNumeric>, kNumeric> table(std::index_sequence<To...>) {
    return {row<static_cast<int>(To)>(std::make_index_sequence<kNumeric>{})...};
}

const auto kCastTable = table(std::make_index_sequence<kNumeric>{});

/** Whether `c` is white space in the C locale (all such characters are at most ' '). */
bool c_space(char c) {
    auto u = static_cast<unsigned char>(c);
    return u <= ' ' && std::isspace(u) != 0;
}

std::string_view trim(std::string_view t) {
    while (!t.empty() && c_space(t.front())) {
        t.remove_prefix(1);
    }
    while (!t.empty() && c_space(t.back())) {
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
    if (double v = 0; detail::parse_decimal(t, v)) {
        return v;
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

/**
 * Store integer `w`, read when `ok`, as an element of the integer dtype `to`; returns false when
 * it was not read or does not fit (0 is stored then).
 */
bool store_integer(std::int64_t w, bool ok, DType to, char* out) {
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
        return store_integer(v.value_or(0), v.has_value(), to, out);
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

/** The text of the number at `p` of dtype `d` in `out` (kRealText bytes or more); its length. */
std::size_t number_text(const char* p, DType d, char* out) {
    switch (d) {
    case DType::Float64: {
        double v;
        std::memcpy(&v, p, sizeof(v));
        return detail::format_real(v, out);
    }
    case DType::Float32: {
        float v;
        std::memcpy(&v, p, sizeof(v));
        return detail::format_real(v, out);
    }
    case DType::Int64:
    case DType::Int32:
    case DType::UInt8: {
        std::int64_t v = 0;
        if (d == DType::Int64) {
            std::memcpy(&v, p, sizeof(v));
        } else if (d == DType::Int32) {
            std::int32_t w;
            std::memcpy(&w, p, sizeof(w));
            v = w;
        } else {
            v = *reinterpret_cast<const std::uint8_t*>(p);
        }
        return static_cast<std::size_t>(std::to_chars(out, out + detail::kRealText, v).ptr - out);
    }
    default:
        break;
    }
    std::string t = format_number(p, d);
    std::memcpy(out, t.data(), t.size());
    return t.size();
}

/** Work per element of a cast to or from text, in the units of strided_loop. */
constexpr std::int64_t kTextCost = 64;

/**
 * Casts in which `source` or `target` is a string array, in parallel blocks. Strings made from
 * numbers are appended per block through a StringAppender, so the heap layout does not depend
 * on the thread count.
 */
void string_cast_into(const NDArray& source, const NDArray& target, WarningFlags& flags) {
    if (source.dtype() == DType::String && target.dtype() == DType::String) {
        copy_into(source, target);
        flags.total += target.size();
        return;
    }
    std::array<char*, 2> base{target.data(), source.data()};
    std::array<Shape, 2> strides{target.strides(), broadcast_strides(source, target.shape())};
    std::int64_t blocks = loop_blocks_upper_bound(target.shape(), kTextCost);
    if (target.dtype() == DType::String) {
        DType from = source.dtype();
        bool complex = info(from).kind == 'c';
        StringAppender out(*target.strings(), blocks);
        strided_loop<2>(
            target.shape(), base, strides,
            [&](std::int64_t block, std::array<char*, 2> p, std::array<std::int64_t, 2> s,
                std::int64_t n) {
                for (std::int64_t i = 0; i < n; ++i) {
                    const char* src = p[1] + i * s[1];
                    StringElement e;
                    if (complex) {
                        e = out.make(block, format_number(src, from));
                    } else {
                        char* w = out.scratch(block, detail::kRealText);
                        e = out.commit(block, number_text(src, from, w));
                    }
                    std::memcpy(p[0] + i * s[0], &e, sizeof(e));
                }
            },
            kTextCost);
        out.publish();
        flags.total += target.size();
        return;
    }
    const StringHeap* heap = source.strings().get();
    std::vector<std::int64_t> failed(static_cast<std::size_t>(blocks), 0);
    DType to = target.dtype();
    bool integral = to == DType::Int64 || to == DType::Int32 || to == DType::UInt8;
    strided_loop<2>(
        target.shape(), base, strides,
        [&](std::int64_t block, std::array<char*, 2> p, std::array<std::int64_t, 2> s,
            std::int64_t n) {
            // Locals, so that the stores of the results do not reload them.
            const char* from = p[1];
            char* to_bytes = p[0];
            const std::int64_t from_step = s[1], to_step = s[0];
            const DType type = to;
            const bool whole = integral;
            const bool real = to == DType::Float64 || to == DType::Float32;
            std::int64_t bad = 0;
            for (std::int64_t i = 0; i < n; ++i) {
                // The element is read in place: an inline string has 12 readable bytes there, a
                // heap string more than 12, as parse_short_integer needs.
                const auto* e = reinterpret_cast<const StringElement*>(from + i * from_step);
                std::string_view text = string_of(*e, heap);
                char* out = to_bytes + i * to_step;
                if (std::int64_t v = 0;
                    whole && detail::parse_short_integer(text.data(), text.size(), v)) {
                    bad += store_integer(v, true, type, out) ? 0 : 1;
                    continue;
                }
                // Plain decimals, as parse_real reads them first.
                if (double d = 0; real && detail::parse_decimal(text, d)) {
                    if (type == DType::Float64) {
                        store_value(out, d);
                    } else {
                        store_value(out, static_cast<float>(d));
                    }
                    continue;
                }
                bad += parse_into(text, type, out) ? 0 : 1;
            }
            failed[static_cast<std::size_t>(block)] += bad;
        },
        kTextCost);
    std::int64_t total_failed = 0;
    for (std::int64_t f : failed) {
        total_failed += f;
    }
    flags.add(Warning::Cast, total_failed);
    if (total_failed > 0) {
        note_cast_loss(flags, DType::String, target.dtype());
    }
    flags.total += target.size();
}

} // namespace

std::optional<CastLoss> cast_loss(DType from, DType to) {
    const char f = info(from).kind, t = info(to).kind;
    const bool to_int = t == 'u' || t == 'i';
    if (from == DType::String) {
        return to == DType::Bool ? CastLoss::TextFalse
               : to_int          ? CastLoss::TextZero
               : t == 'T'        ? std::nullopt
                                 : std::optional<CastLoss>(CastLoss::TextNan);
    }
    if (from == to || t == 'b' || t == 'T') {
        return std::nullopt;
    }
    if (f == 'c') {
        if (t == 'c') {
            return CastLoss::Range;
        }
        // Complex to a narrower real or to an integer loses in two ways at once.
        return t == 'f' && info(to).bits >= info(from).bits
                   ? std::optional<CastLoss>(CastLoss::Imaginary)
                   : std::nullopt;
    }
    if (f == 'f') {
        return to_int ? std::nullopt : std::optional<CastLoss>(CastLoss::Range);
    }
    return to_int ? CastLoss::Wrap : CastLoss::Precision;
}

void note_cast_loss(WarningFlags& flags, CastLoss loss) {
    flags.cast_losses |= static_cast<std::uint16_t>(1u << static_cast<unsigned>(loss));
}

void note_cast_loss(WarningFlags& flags, DType from, DType to) {
    if (std::optional<CastLoss> loss = cast_loss(from, to)) {
        note_cast_loss(flags, *loss);
    }
}

namespace {

template <class T>
std::uint16_t real_to_int_losses_typed(const char* data, std::int64_t n, std::int64_t stride,
                                       DType to) {
    // The integers of `to` are those t with low <= t < high, both powers of two (or zero), so
    // the bounds are exact in T.
    const int bits = static_cast<int>(info(to).bits);
    const bool is_signed = info(to).kind == 'i';
    const T low = is_signed ? -std::ldexp(T{1}, bits - 1) : T{0};
    const T high = std::ldexp(T{1}, is_signed ? bits - 1 : bits);
    constexpr auto bit = [](CastLoss loss) {
        return static_cast<std::uint16_t>(1u << static_cast<unsigned>(loss));
    };
    constexpr std::uint16_t all =
        bit(CastLoss::Fraction) | bit(CastLoss::Saturated) | bit(CastLoss::NonFinite);
    // Chunks without branches on the values, which stop once every kind has been seen. Once a
    // fraction has been seen, a chunk whose values all lie strictly between low - 1 and high
    // (nan does not) can add nothing, which one comparison per value shows.
    constexpr std::int64_t kChunk = 512;
    const T above = low - T{1};
    std::uint16_t found = 0;
    auto at = [&](std::int64_t i) {
        T v;
        std::memcpy(&v, data + i * stride, sizeof(T));
        return v;
    };
    auto scan = [&](auto value) {
        for (std::int64_t start = 0; start < n && found != all; start += kChunk) {
            const std::int64_t end = std::min(n, start + kChunk);
            if ((found & bit(CastLoss::Fraction)) != 0) {
                bool inside = true;
                for (std::int64_t i = start; i < end; ++i) {
                    const T v = value(i);
                    inside &= (v > above) & (v < high);
                }
                if (inside) {
                    continue;
                }
            }
            bool fraction = false, saturated = false, non_finite = false;
            for (std::int64_t i = start; i < end; ++i) {
                const T v = value(i);
                const bool finite = std::abs(v) <= std::numeric_limits<T>::max();
                const T t = std::trunc(v);
                const bool out = t < low || t >= high;
                non_finite |= !finite;
                saturated |= finite && out;
                fraction |= finite && !out && t != v;
            }
            found |= static_cast<std::uint16_t>((fraction ? bit(CastLoss::Fraction) : 0) |
                                                (saturated ? bit(CastLoss::Saturated) : 0) |
                                                (non_finite ? bit(CastLoss::NonFinite) : 0));
        }
    };
    if (stride == static_cast<std::int64_t>(sizeof(T))) {
        const auto* p = reinterpret_cast<const T*>(data);
        scan([p](std::int64_t i) { return p[i]; });
    } else {
        scan(at);
    }
    return found;
}

/**
 * Whether the `n` values at `data` (contiguous float64) all lie strictly between low - 1 and
 * high, the range bounds of the integer dtype `to` (powers of two or zero, exact in float64;
 * low - 1 may round to low, which only narrows the test). A value there that a cast changed lost
 * only its fractional part. One minimum and one maximum per lane; nan fails the final tests.
 */
bool fraction_only(const double* data, std::int64_t n, DType to) {
    const int bits = static_cast<int>(info(to).bits);
    const bool is_signed = info(to).kind == 'i';
    const double high = std::ldexp(1.0, is_signed ? bits - 1 : bits);
    const double above = (is_signed ? -high : 0.0) - 1.0;
    double lo = data[0], hi = data[0];
    std::int64_t i = 0;
    float64x2_t mn[4], mx[4];
    for (int k = 0; k < 4; ++k) {
        mn[k] = vdupq_n_f64(lo);
        mx[k] = vdupq_n_f64(hi);
    }
    for (; i + 8 <= n; i += 8) {
        for (int k = 0; k < 4; ++k) {
            const float64x2_t v = vld1q_f64(data + i + 2 * k);
            mn[k] = vminq_f64(mn[k], v);
            mx[k] = vmaxq_f64(mx[k], v);
        }
    }
    // vminq and vmaxq give nan when a lane holds it, so nan reaches the final tests.
    lo = vminvq_f64(vminq_f64(vminq_f64(mn[0], mn[1]), vminq_f64(mn[2], mn[3])));
    hi = vmaxvq_f64(vmaxq_f64(vmaxq_f64(mx[0], mx[1]), vmaxq_f64(mx[2], mx[3])));
    bool inside = lo > above && hi < high;
    for (; i < n; ++i) {
        inside = inside && data[i] > above && data[i] < high;
    }
    return inside;
}

} // namespace

std::uint16_t real_to_int_losses(const char* data, std::int64_t n, std::int64_t stride, DType from,
                                 DType to) {
    return from == DType::Float32 ? real_to_int_losses_typed<float>(data, n, stride, to)
                                  : real_to_int_losses_typed<double>(data, n, stride, to);
}

std::pair<const char*, const char*> cast_warning_text(const WarningFlags& flags) {
    constexpr auto bit = [](CastLoss loss) {
        return static_cast<unsigned>(1u << static_cast<unsigned>(loss));
    };
    constexpr unsigned fraction = bit(CastLoss::Fraction), saturated = bit(CastLoss::Saturated),
                       non_finite = bit(CastLoss::NonFinite);
    // Several kinds of a real-to-integer cast, named together.
    switch (flags.cast_losses) {
    case fraction | saturated:
        return {"values had a fractional part or were outside the range of the integer dtype",
                "and were truncated toward zero or saturated to its nearest bound"};
    case fraction | non_finite:
        return {"values had a fractional part or were nan or infinite",
                "and were truncated toward zero, or became 0 for nan and the nearest bound for "
                "inf"};
    case saturated | non_finite:
        return {"values were outside the range of the integer dtype or were nan or infinite",
                "and were saturated to its nearest bound, or became 0 for nan"};
    case fraction | saturated | non_finite:
        return {"values had a fractional part, were outside the range of the integer dtype or "
                "were nan or infinite",
                "and were truncated toward zero, saturated to its nearest bound, or became 0 for "
                "nan"};
    default:
        break;
    }
    if (std::popcount(flags.cast_losses) != 1) {
        return {kCastWhat, kCastHandled};
    }
    switch (static_cast<CastLoss>(std::countr_zero(flags.cast_losses))) {
    case CastLoss::Range:
        return {"values were outside the range of the narrower dtype",
                "and became infinite or zero"};
    case CastLoss::Precision:
        return {"integers had more digits than the floating-point dtype holds",
                "and were rounded to the nearest value"};
    case CastLoss::Fraction:
        return {"values had a fractional part", "and were truncated toward zero"};
    case CastLoss::Saturated:
        return {"values were outside the range of the integer dtype",
                "and were saturated to its nearest bound"};
    case CastLoss::NonFinite:
        return {"values were nan or infinite",
                "and became 0 for nan and the nearest bound for inf"};
    case CastLoss::Wrap:
        return {"values were out of range", "and wrapped around (two's complement)"};
    case CastLoss::Imaginary:
        return {"values had a nonzero imaginary part", "and it was dropped"};
    case CastLoss::TextNan:
        return {"texts could not be read as numbers", "and became nan"};
    case CastLoss::TextZero:
        return {"texts could not be read as integers in range", "and became 0"};
    case CastLoss::TextFalse:
        return {"texts were neither \"true\" nor \"false\"", "and became False"};
    }
    return {kCastWhat, kCastHandled};
}

CastLoop cast_loop(DType from, DType to) {
    return kCastTable[static_cast<std::size_t>(to)][static_cast<std::size_t>(from)];
}

namespace {

/**
 * Convert the elements at `source` with the byte strides `source_strides()` returns (shaped like
 * `target`) into `target` with `kernel`, adding the changed and converted counts to `flags`.
 * `contiguous` says that the source elements, of `itemsize` bytes, are adjacent in the target's
 * order; a single run then needs no strides. `from` is the source dtype when it is a pystat
 * dtype: a real source cast to an integer records its kinds of loss.
 */
template <class Strides>
void run_cast(CastLoop kernel, const NDArray& target, const char* source, std::int64_t itemsize,
              const Strides& source_strides, bool contiguous, WarningFlags& flags,
              DType from = DType::Int64) {
    const std::int64_t n = target.size();
    // A real-to-integer cast finds the kinds of loss of a run that changed values right after
    // converting it, while the run is in cache.
    const char to_kind = info(target.dtype()).kind;
    const bool kinds = info(from).kind == 'f' && (to_kind == 'i' || to_kind == 'u');
    auto losses_of = [&](const char* src, std::int64_t step, std::int64_t count) {
        if (!kinds) {
            return std::uint16_t{0};
        }
        // Commonly every changed value just had a fraction, which one pass of minima and
        // maxima shows.
        if (from == DType::Float64 && step == sizeof(double) &&
            fraction_only(reinterpret_cast<const double*>(src), count, target.dtype())) {
            return static_cast<std::uint16_t>(1u << static_cast<unsigned>(CastLoss::Fraction));
        }
        return real_to_int_losses(src, count, step, from, target.dtype());
    };
    if (n > 0 && runs_serially(plan_blocks(1, n, kCastCost), 1, n, kCastCost) && contiguous &&
        target.c_contiguous()) {
        // The runs strided_loop would walk on this thread, as one, without building the iteration.
        const std::int64_t changed = kernel(target.data(), target.itemsize(), source, itemsize, n);
        flags.add(Warning::Cast, changed);
        flags.total += n;
        if (changed > 0) {
            flags.cast_losses |= losses_of(source, itemsize, n);
        }
        return;
    }
    const auto blocks =
        static_cast<std::size_t>(loop_blocks_upper_bound(target.shape(), kCastCost));
    std::vector<std::int64_t> changed(blocks, 0);
    std::vector<std::uint16_t> losses(blocks, 0);
    std::array<char*, 2> base{target.data(), const_cast<char*>(source)};
    std::array<Shape, 2> strides{target.strides(), source_strides()};
    strided_loop<2>(
        target.shape(), base, strides,
        [&](std::int64_t block, std::array<char*, 2> p, std::array<std::int64_t, 2> s,
            std::int64_t n) {
            const std::int64_t here = kernel(p[0], s[0], p[1], s[1], n);
            changed[static_cast<std::size_t>(block)] += here;
            if (here > 0) {
                losses[static_cast<std::size_t>(block)] |= losses_of(p[1], s[1], n);
            }
        },
        kCastCost);
    std::int64_t total_changed = 0;
    for (std::size_t b = 0; b < blocks; ++b) {
        total_changed += changed[b];
        flags.cast_losses |= losses[b];
    }
    flags.add(Warning::Cast, total_changed);
    flags.total += n;
}

/**
 * The conversion of a foreign element type From to To: exact, except unsigned values above the
 * range of a signed To, which wrap and are counted.
 */
template <class From, class To>
std::int64_t foreign_loop(char* dst, std::int64_t dst_step, const char* src, std::int64_t src_step,
                          std::int64_t n) {
    std::int64_t changed = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        From x;
        std::memcpy(&x, src + i * src_step, sizeof(From));
        if constexpr (std::is_unsigned_v<From> && std::is_signed_v<To> &&
                      sizeof(From) == sizeof(To)) {
            changed += x > static_cast<From>(std::numeric_limits<To>::max()) ? 1 : 0;
        }
        const auto v = static_cast<To>(x);
        std::memcpy(dst + i * dst_step, &v, sizeof(To));
    }
    return changed;
}

} // namespace

DType foreign_target(ForeignType from) {
    switch (from) {
    case ForeignType::Int8:
    case ForeignType::Int16:
    case ForeignType::UInt16:
        return DType::Int32;
    case ForeignType::UInt32:
    case ForeignType::UInt64:
        return DType::Int64;
    case ForeignType::Float16:
        break;
    }
    return DType::Float32;
}

NDArray convert_foreign(ForeignType from, const char* data, const Shape& shape,
                        const Shape& strides, WarningFlags& flags) {
    CastLoop kernel = nullptr;
    std::int64_t itemsize = 0;
    switch (from) {
    case ForeignType::Int8:
        kernel = &foreign_loop<std::int8_t, std::int32_t>;
        itemsize = 1;
        break;
    case ForeignType::Int16:
        kernel = &foreign_loop<std::int16_t, std::int32_t>;
        itemsize = 2;
        break;
    case ForeignType::UInt16:
        kernel = &foreign_loop<std::uint16_t, std::int32_t>;
        itemsize = 2;
        break;
    case ForeignType::UInt32:
        kernel = &foreign_loop<std::uint32_t, std::int64_t>;
        itemsize = 4;
        break;
    case ForeignType::UInt64:
        kernel = &foreign_loop<std::uint64_t, std::int64_t>;
        itemsize = 8;
        break;
    case ForeignType::Float16:
        kernel = &foreign_loop<_Float16, float>;
        itemsize = 2;
        break;
    }
    NDArray out = NDArray::allocate(foreign_target(from), shape);
    const std::int64_t before = flags.count(Warning::Cast);
    run_cast(
        kernel, out, data, itemsize, [&] { return strides; },
        strides == contiguous_strides(shape, itemsize), flags);
    if (flags.count(Warning::Cast) > before) {
        note_cast_loss(flags, CastLoss::Wrap);
    }
    return out;
}

void cast_into(const NDArray& source, const NDArray& target, WarningFlags& flags) {
    if (source.dtype() == DType::String || target.dtype() == DType::String) {
        string_cast_into(source, target, flags);
        return;
    }
    const std::int64_t before = flags.count(Warning::Cast);
    run_cast(
        cast_loop(source.dtype(), target.dtype()), target, source.data(), source.itemsize(),
        [&] { return broadcast_strides(source, target.shape()); },
        source.shape() == target.shape() && source.c_contiguous(), flags, source.dtype());
    if (flags.count(Warning::Cast) > before) {
        note_cast_loss(flags, source.dtype(), target.dtype());
    }
}

NDArray cast(const NDArray& source, DType to, WarningFlags& flags) {
    NDArray out = NDArray::allocate(to, source.shape());
    cast_into(source, out, flags);
    return out;
}

} // namespace pyst
