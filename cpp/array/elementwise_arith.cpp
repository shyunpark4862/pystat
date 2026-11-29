// SPDX-License-Identifier: MIT
/**
 * @file
 * Loop tables of the arithmetic operators and of the real binary functions (atan2, hypot,
 * copysign, nextafter).
 */

#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "array/complex_elementary.hpp"
#include "array/complex_power.hpp"
#include "array/elementwise_ops.hpp"

namespace pyst::detail {

namespace {

/** Floor division with Python's rounding; the caller has excluded a zero divisor. */
template <class T>
T floor_div(T x, T y) {
    if constexpr (std::is_signed_v<T>) {
        if (x == std::numeric_limits<T>::min() && y == T(-1)) {
            return x; // the quotient wraps
        }
        T q = static_cast<T>(x / y);
        if ((x % y != 0) && ((x < 0) != (y < 0))) {
            q = static_cast<T>(q - 1);
        }
        return q;
    } else {
        return static_cast<T>(x / y);
    }
}

/** Remainder whose sign follows the divisor; the caller has excluded a zero divisor. */
template <class T>
T floor_mod(T x, T y) {
    if constexpr (std::is_signed_v<T>) {
        if (y == T(-1)) {
            return 0;
        }
        T r = static_cast<T>(x % y);
        if (r != 0 && ((r < 0) != (y < 0))) {
            r = static_cast<T>(r + y);
        }
        return r;
    } else {
        return static_cast<T>(x % y);
    }
}

template <class T>
T int_pow(T base, T exponent) {
    T result = 1;
    using U = std::make_unsigned_t<T>;
    U e = static_cast<U>(exponent);
    while (e != 0) {
        if ((e & 1U) != 0) {
            result = wrap_mul(result, base);
        }
        base = wrap_mul(base, base);
        e = static_cast<U>(e >> 1U);
    }
    return result;
}

// Floating-point floor division and remainder with Python's rules (sign of the divisor), and
// IEEE results instead of errors for a zero divisor.
template <class T>
T float_mod(T x, T y) {
    if (y == T(0)) {
        return std::numeric_limits<T>::quiet_NaN();
    }
    T m = std::fmod(x, y);
    if (m != T(0)) {
        if ((y < T(0)) != (m < T(0))) {
            m += y;
        }
    } else {
        m = std::copysign(T(0), y);
    }
    return m;
}

template <class T>
T float_floor_div(T x, T y) {
    if (y == T(0)) {
        return x / y;
    }
    T m = std::fmod(x, y);
    T d = (x - m) / y;
    if (m != T(0) && ((y < T(0)) != (m < T(0)))) {
        d -= T(1);
    }
    if (d != T(0)) {
        T f = std::floor(d);
        if (d - f > T(0.5)) {
            f += T(1);
        }
        return f;
    }
    return std::copysign(T(0), x / y);
}

struct Add {
    template <class T>
    T operator()(T x, T y) const {
        if constexpr (is_int_v<T>) {
            return wrap_add(x, y);
        } else {
            return x + y;
        }
    }
};

struct Subtract {
    template <class T>
    T operator()(T x, T y) const {
        if constexpr (is_int_v<T>) {
            return wrap_sub(x, y);
        } else {
            return x - y;
        }
    }
};

struct Multiply {
    template <class T>
    T operator()(T x, T y) const {
        if constexpr (is_int_v<T>) {
            return wrap_mul(x, y);
        } else {
            return x * y;
        }
    }
};

struct TrueDivide {
    template <class T>
    T operator()(T x, T y) const {
        if constexpr (is_complex_v<T>) {
            return complex_divide(x, y);
        } else {
            return x / y;
        }
    }
};

struct FloorDivide {
    template <class T>
    T operator()(T x, T y) const {
        if constexpr (is_int_v<T>) {
            return floor_div(x, y);
        } else {
            return float_floor_div(x, y);
        }
    }
};

struct Remainder {
    template <class T>
    T operator()(T x, T y) const {
        if constexpr (is_int_v<T>) {
            return floor_mod(x, y);
        } else {
            return float_mod(x, y);
        }
    }
};

struct Power {
    template <class T>
    T operator()(T x, T y) const {
        if constexpr (is_int_v<T>) {
            return int_pow(x, y);
        } else if constexpr (std::is_same_v<T, std::complex<float>>) {
            return complex_power::power_float(x, y);
        } else if constexpr (std::is_same_v<T, std::complex<double>>) {
            return complex_power::power(x, y);
        } else {
            return std::pow(x, y);
        }
    }

    /** The complex dtypes evaluate two elements at a time (complex_power::power_block). */
    template <class T>
        requires is_complex_v<T>
    void block(const T* a, std::int64_t a_step, const T* b, std::int64_t b_step, T* out,
               std::int64_t n) const {
        complex_power::power_block(a, a_step, b, b_step, out, n);
    }
};

struct Atan2 {
    template <class T>
    T operator()(T x, T y) const {
        return std::atan2(x, y);
    }
};

struct Hypot {
    template <class T>
    T operator()(T x, T y) const {
        return std::hypot(x, y);
    }
};

struct CopySign {
    template <class T>
    T operator()(T x, T y) const {
        return std::copysign(x, y);
    }
};

struct NextAfter {
    template <class T>
    T operator()(T x, T y) const {
        return std::nextafter(x, y);
    }
};

// Costs are work per element in units of one addition (iterate.hpp), measured roughly on the
// target machine; they only set block sizes and the serial threshold.

template <class C>
const BinaryLoop* arithmetic_for(Binary op) {
    if constexpr (is_complex_v<C>) {
        switch (op) {
        case Binary::Add:
            return &kBinaryLoop<C, C, Add, 1>;
        case Binary::Subtract:
            return &kBinaryLoop<C, C, Subtract, 1>;
        case Binary::Multiply:
            return &kBinaryLoop<C, C, Multiply, 2>;
        case Binary::TrueDivide:
            return &kBinaryLoop<C, C, TrueDivide, 32>;
        case Binary::Power:
            return &kBinaryLoop<C, C, Power, 128>;
        default:
            return nullptr;
        }
    } else if constexpr (std::is_floating_point_v<C>) {
        switch (op) {
        case Binary::Add:
            return &kBinaryLoop<C, C, Add, 1>;
        case Binary::Subtract:
            return &kBinaryLoop<C, C, Subtract, 1>;
        case Binary::Multiply:
            return &kBinaryLoop<C, C, Multiply, 1>;
        case Binary::TrueDivide:
            return &kBinaryLoop<C, C, TrueDivide, 1>;
        case Binary::FloorDivide:
            return &kBinaryLoop<C, C, FloorDivide, 32>;
        case Binary::Remainder:
            return &kBinaryLoop<C, C, Remainder, 32>;
        case Binary::Power:
            return &kBinaryLoop<C, C, Power, 32>;
        default:
            return nullptr;
        }
    } else if constexpr (is_int_v<C>) {
        switch (op) {
        case Binary::Add:
            return &kBinaryLoop<C, C, Add, 1>;
        case Binary::Subtract:
            return &kBinaryLoop<C, C, Subtract, 1>;
        case Binary::Multiply:
            return &kBinaryLoop<C, C, Multiply, 1>;
        case Binary::FloorDivide:
            return &kBinaryLoop<C, C, FloorDivide, 4>;
        case Binary::Remainder:
            return &kBinaryLoop<C, C, Remainder, 4>;
        case Binary::Power:
            return &kBinaryLoop<C, C, Power, 8>;
        default:
            return nullptr;
        }
    } else {
        return nullptr;
    }
}

template <class C>
const BinaryLoop* function_for(Binary op) {
    if constexpr (std::is_floating_point_v<C>) {
        switch (op) {
        case Binary::Atan2:
            return &kBinaryLoop<C, C, Atan2, 64>;
        case Binary::Hypot:
            return &kBinaryLoop<C, C, Hypot, 8>;
        case Binary::CopySign:
            return &kBinaryLoop<C, C, CopySign, 1>;
        case Binary::NextAfter:
            return &kBinaryLoop<C, C, NextAfter, 32>;
        default:
            return nullptr;
        }
    } else {
        return nullptr;
    }
}

} // namespace

const BinaryLoop* arithmetic_loop(Binary op, DType compute) {
    return visit(compute, [&]<class C>() { return arithmetic_for<C>(op); });
}

const BinaryLoop* function_loop(Binary op, DType compute) {
    return visit(compute, [&]<class C>() { return function_for<C>(op); });
}

} // namespace pyst::detail
