// SPDX-License-Identifier: MIT
/**
 * @file
 * The element types of arrays, their properties and the promotion rule.
 */

#pragma once

#include <array>
#include <complex>
#include <cstdint>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>

#include "base/assert.hpp"

namespace pyst {

/** Every element type an array can hold, in promotion order within each kind. */
enum class DType : std::uint8_t {
    Bool,
    UInt8,
    Int32,
    Int64,
    Float32,
    Float64,
    Complex64,
    Complex128,
    String,
};

inline constexpr int kNumDTypes = 9;

/**
 * One element of a string array: a 16-byte view. Strings of at most 12 bytes are stored inline
 * (`prefix` and the following 8 bytes); longer strings keep their first 4 bytes in `prefix` and
 * point to `offset` in data buffer number `buffer` of the array.
 */
struct StringElement {
    std::uint32_t length;
    char prefix[4];
    std::uint32_t buffer;
    std::uint32_t offset;
};
static_assert(sizeof(StringElement) == 16);

/** Static properties of a dtype. */
struct DTypeInfo {
    std::string_view name;
    char kind; ///< 'b' bool, 'u' unsigned, 'i' signed, 'f' real, 'c' complex, 'T' text.
    int bits;  ///< Bits of one element (of each part, for complex).
    int itemsize;
};

inline constexpr std::array<DTypeInfo, kNumDTypes> kDTypeInfo{{
    {"bool", 'b', 8, 1},
    {"uint8", 'u', 8, 1},
    {"int32", 'i', 32, 4},
    {"int64", 'i', 64, 8},
    {"float32", 'f', 32, 4},
    {"float64", 'f', 64, 8},
    {"complex64", 'c', 32, 8},
    {"complex128", 'c', 64, 16},
    {"string", 'T', 128, 16},
}};

/** Properties of `d`. */
constexpr const DTypeInfo& info(DType d) {
    return kDTypeInfo[static_cast<std::size_t>(d)];
}

/** The dtype named `name`, if there is one. */
constexpr std::optional<DType> dtype_from_name(std::string_view name) {
    for (int i = 0; i < kNumDTypes; ++i) {
        if (kDTypeInfo[static_cast<std::size_t>(i)].name == name) {
            return static_cast<DType>(i);
        }
    }
    return std::nullopt;
}

/** True for every dtype except bool and string. */
constexpr bool is_numeric(DType d) {
    return d != DType::Bool && d != DType::String;
}

/**
 * The dtype of an operation on `a` and `b` (conventions section 3), or nothing when numbers meet
 * strings.
 *
 * Rules: bool takes the other operand's type; integers widen among themselves; float32 meets
 * uint8 as float32 but meets int32 and int64 as float64, so that no integer loses precision
 * beyond what float64 loses; complex64 stays complex64 only with types float32 represents
 * exactly (bool, uint8, float32).
 */
constexpr std::optional<DType> promote(DType a, DType b) {
    if (a == b) {
        return a;
    }
    if (a == DType::String || b == DType::String) {
        return std::nullopt;
    }
    if (a == DType::Bool) {
        return b;
    }
    if (b == DType::Bool) {
        return a;
    }
    if (static_cast<int>(a) > static_cast<int>(b)) {
        DType t = a;
        a = b;
        b = t;
    }
    // Now a precedes b in the enumeration order.
    switch (b) {
    case DType::Int32:
    case DType::Int64:
    case DType::Float64:
    case DType::Complex128:
        return b;
    case DType::Float32:
        return a == DType::UInt8 ? DType::Float32 : DType::Float64;
    case DType::Complex64:
        return (a == DType::UInt8 || a == DType::Float32) ? DType::Complex64 : DType::Complex128;
    default:
        return b;
    }
}

/**
 * The dtype a Python scalar takes next to an array of dtype `array` (weak promotion, conventions
 * section 3). `scalar` is the scalar's own dtype: bool, int64, float64, complex128 or string.
 *
 * The kinds rank bool < integer < real < complex < string. A scalar whose kind does not rank
 * above the array's takes the array's dtype; otherwise it keeps its own dtype, except that a
 * complex scalar next to float32 becomes complex64, the complex dtype of float32's precision.
 */
constexpr DType weak_promote(DType scalar, DType array) {
    auto rank = [](DType d) {
        switch (info(d).kind) {
        case 'b':
            return 0;
        case 'u':
        case 'i':
            return 1;
        case 'f':
            return 2;
        case 'c':
            return 3;
        default:
            return 4;
        }
    };
    if (rank(scalar) <= rank(array)) {
        return array;
    }
    if (info(scalar).kind == 'c' && array == DType::Float32) {
        return DType::Complex64;
    }
    return scalar;
}

/** The C++ element type of each dtype. */
template <DType D>
struct Element;
template <>
struct Element<DType::Bool> {
    using type = bool;
};
template <>
struct Element<DType::UInt8> {
    using type = std::uint8_t;
};
template <>
struct Element<DType::Int32> {
    using type = std::int32_t;
};
template <>
struct Element<DType::Int64> {
    using type = std::int64_t;
};
template <>
struct Element<DType::Float32> {
    using type = float;
};
template <>
struct Element<DType::Float64> {
    using type = double;
};
template <>
struct Element<DType::Complex64> {
    using type = std::complex<float>;
};
template <>
struct Element<DType::Complex128> {
    using type = std::complex<double>;
};
template <>
struct Element<DType::String> {
    using type = StringElement;
};

template <DType D>
using element_t = typename Element<D>::type;

/** Whether T is std::complex of a real type. */
template <class T>
inline constexpr bool is_complex_v = false;
template <class T>
inline constexpr bool is_complex_v<std::complex<T>> = true;

/** The dtype whose elements have C++ type T (numeric dtypes). */
template <class T>
constexpr DType dtype_of() {
    if constexpr (std::is_same_v<T, bool>) {
        return DType::Bool;
    } else if constexpr (std::is_same_v<T, std::uint8_t>) {
        return DType::UInt8;
    } else if constexpr (std::is_same_v<T, std::int32_t>) {
        return DType::Int32;
    } else if constexpr (std::is_same_v<T, std::int64_t>) {
        return DType::Int64;
    } else if constexpr (std::is_same_v<T, float>) {
        return DType::Float32;
    } else if constexpr (std::is_same_v<T, double>) {
        return DType::Float64;
    } else if constexpr (std::is_same_v<T, std::complex<float>>) {
        return DType::Complex64;
    } else {
        static_assert(std::is_same_v<T, std::complex<double>>);
        return DType::Complex128;
    }
}

/**
 * v in the equal or wider element type B, part by part (a real v becomes a complex B with a zero
 * imaginary part).
 */
template <class B, class T>
B widen(T v) {
    if constexpr (is_complex_v<B>) {
        using R = typename B::value_type;
        if constexpr (is_complex_v<T>) {
            return B(static_cast<R>(v.real()), static_cast<R>(v.imag()));
        } else {
            return B(static_cast<R>(v), R(0));
        }
    } else {
        return static_cast<B>(v);
    }
}

/** A 16-byte element (complex128, string) as two words, moved as one unit. */
struct Word16 {
    std::uint64_t lo, hi;

    friend bool operator==(const Word16&, const Word16&) = default;
};

/**
 * The unsigned word type of an element of `Bytes` bytes (1, 4, 8 or 16; every itemsize of
 * kDTypeInfo), for code that moves elements without looking at them: copies keep every bit, and
 * the zero of every dtype is the zero word.
 */
template <int Bytes>
using item_word_t =
    std::conditional_t<Bytes == 1, std::uint8_t,
                       std::conditional_t<Bytes == 4, std::uint32_t,
                                          std::conditional_t<Bytes == 8, std::uint64_t, Word16>>>;

/**
 * Call f.template operator()<W>() with W = item_word_t<itemsize>, and return what it returns.
 *
 * @pre itemsize is 1, 4, 8 or 16.
 */
template <class F>
decltype(auto) with_item_word(std::int64_t itemsize, F&& f) {
    switch (itemsize) {
    case 1:
        return f.template operator()<std::uint8_t>();
    case 4:
        return f.template operator()<std::uint32_t>();
    case 8:
        return f.template operator()<std::uint64_t>();
    default:
        PYST_ASSERT(itemsize == 16);
        return f.template operator()<Word16>();
    }
}

/**
 * with_item_word for units of any `size` in bytes: W is the word of an element's size (1, 4, 8
 * or 16), and void for other sizes, whose units the caller copies as `size` bytes.
 */
template <class F>
decltype(auto) with_unit_word(std::int64_t size, F&& f) {
    if (size == 1 || size == 4 || size == 8 || size == 16) {
        return with_item_word(size, std::forward<F>(f));
    }
    return f.template operator()<void>();
}

// Visitors from a dtype to its C++ element type: each calls f.template operator()<T>() and
// returns what it returns.

/**
 * Visit the element type of a bool or numeric dtype.
 *
 * @pre d is not string (which would get complex128).
 */
template <class F>
decltype(auto) visit_numeric(DType d, F&& f) {
    switch (d) {
    case DType::Bool:
        return f.template operator()<bool>();
    case DType::UInt8:
        return f.template operator()<std::uint8_t>();
    case DType::Int32:
        return f.template operator()<std::int32_t>();
    case DType::Int64:
        return f.template operator()<std::int64_t>();
    case DType::Float32:
        return f.template operator()<float>();
    case DType::Float64:
        return f.template operator()<double>();
    case DType::Complex64:
        return f.template operator()<std::complex<float>>();
    case DType::Complex128:
    case DType::String:
        break;
    }
    return f.template operator()<std::complex<double>>();
}

/**
 * Visit the element type of a bool, integer or real dtype.
 *
 * @pre d is neither complex nor string (which would get double).
 */
template <class F>
decltype(auto) visit_real(DType d, F&& f) {
    switch (d) {
    case DType::Bool:
        return f.template operator()<bool>();
    case DType::UInt8:
        return f.template operator()<std::uint8_t>();
    case DType::Int32:
        return f.template operator()<std::int32_t>();
    case DType::Int64:
        return f.template operator()<std::int64_t>();
    case DType::Float32:
        return f.template operator()<float>();
    default:
        PYST_ASSERT(d == DType::Float64);
        return f.template operator()<double>();
    }
}

/**
 * Visit the element type of a floating dtype (float32, float64, complex64, complex128); every
 * other dtype gets double, the type its callers convert such input to first.
 */
template <class F>
decltype(auto) visit_float(DType d, F&& f) {
    switch (d) {
    case DType::Float32:
        return f.template operator()<float>();
    case DType::Complex64:
        return f.template operator()<std::complex<float>>();
    case DType::Complex128:
        return f.template operator()<std::complex<double>>();
    default:
        return f.template operator()<double>();
    }
}

} // namespace pyst
