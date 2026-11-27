// SPDX-License-Identifier: MIT
/**
 * @file
 * Element conversion kernels for every pair of numeric dtypes.
 */

#include "array/cast.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "array/iterate.hpp"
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
    if (from == DType::String || to == DType::String) {
        // TODO: string conversions arrive with the string dtype implementation in pyst.strings.
        throw TypeError("cast between string and other dtypes is not available yet");
    }
    return kCastTable[static_cast<std::size_t>(to)][static_cast<std::size_t>(from)];
}

} // namespace

void cast_into(const NDArray& source, const NDArray& target, WarningFlags& flags) {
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
