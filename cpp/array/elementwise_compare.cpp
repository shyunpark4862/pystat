// SPDX-License-Identifier: MIT
/**
 * @file
 * Loop tables of the comparisons, of Maximum and Minimum, and of the bitwise operators.
 */

#include <complex>
#include <cstdint>
#include <type_traits>

#include <arm_neon.h>

#include "array/elementwise_ops.hpp"

namespace pyst::detail {

namespace {

template <class T>
T shift_left(T x, T count) {
    if (count >= static_cast<T>(sizeof(T) * 8)) {
        return 0;
    }
    using U = std::make_unsigned_t<T>;
    return static_cast<T>(static_cast<U>(static_cast<U>(x) << static_cast<U>(count)));
}

template <class T>
T shift_right(T x, T count) {
    if (count >= static_cast<T>(sizeof(T) * 8)) {
        if constexpr (std::is_signed_v<T>) {
            return x < 0 ? T(-1) : T(0);
        } else {
            return 0;
        }
    }
    return static_cast<T>(x >> count);
}

/** Ordering used by Maximum and Minimum: complex values compare by real part, then imaginary. */
template <class T>
bool less(T x, T y) {
    if constexpr (is_complex_v<T>) {
        return x.real() < y.real() || (x.real() == y.real() && x.imag() < y.imag());
    } else {
        return x < y;
    }
}

struct Equal {
    template <class T>
    bool operator()(T x, T y) const {
        return x == y;
    }
};

struct NotEqual {
    template <class T>
    bool operator()(T x, T y) const {
        return x != y;
    }
};

// On bool, the order is false < true, written out as logic.

struct Less {
    template <class T>
    bool operator()(T x, T y) const {
        if constexpr (std::is_same_v<T, bool>) {
            return !x && y;
        } else {
            return x < y;
        }
    }
};

struct LessEqual {
    template <class T>
    bool operator()(T x, T y) const {
        if constexpr (std::is_same_v<T, bool>) {
            return !x || y;
        } else {
            return x <= y;
        }
    }
};

struct Greater {
    template <class T>
    bool operator()(T x, T y) const {
        if constexpr (std::is_same_v<T, bool>) {
            return x && !y;
        } else {
            return x > y;
        }
    }
};

struct GreaterEqual {
    template <class T>
    bool operator()(T x, T y) const {
        if constexpr (std::is_same_v<T, bool>) {
            return x || !y;
        } else {
            return x >= y;
        }
    }
};

/** Maximum or Minimum; nan propagates, or with `Omit` the other operand is taken. */
template <bool Maximum, bool Omit>
struct Extreme {
    template <class T>
    T operator()(T x, T y) const {
        if constexpr (std::is_floating_point_v<T>) {
            // The same choices as below as three selects, which vectorize without branches.
            T r = Maximum ? (x < y ? y : x) : (y < x ? y : x);
            r = y != y ? (Omit ? x : y) : r;
            return x != x ? (Omit ? y : x) : r;
        } else {
            if (is_nan(x) || is_nan(y)) {
                return Omit ? (is_nan(x) ? y : x) : (is_nan(x) ? x : y);
            }
            return Maximum ? (less(x, y) ? y : x) : (less(y, x) ? y : x);
        }
    }

    /**
     * The propagating float64 Maximum and Minimum in NEON lanes with one select: x is kept where
     * x >= y (x <= y for Minimum) or x is nan, which is operator() case by case (x < y gives y;
     * a nan x gives x; a nan y beside a number x gives y; equal values, signed zeros included,
     * give x).
     */
    void block(const double* a, std::int64_t a_step, const double* b, std::int64_t b_step,
               double* out, std::int64_t n) const
        requires(!Omit)
    {
        auto lanes = [](float64x2_t x, float64x2_t y) {
            const uint64x2_t keep = Maximum ? vcgeq_f64(x, y) : vcleq_f64(x, y);
            const uint64x2_t number = vceqq_f64(x, x);
            const uint64x2_t mask = vreinterpretq_u64_u32(
                vornq_u32(vreinterpretq_u32_u64(keep), vreinterpretq_u32_u64(number)));
            return vbslq_f64(mask, x, y);
        };
        auto load = [](const double* p, std::int64_t step, std::int64_t i) {
            return step != 0 ? vld1q_f64(p + i) : vdupq_n_f64(p[0]);
        };
        std::int64_t i = 0;
        for (; i + 4 <= n; i += 4) {
            const float64x2_t x0 = load(a, a_step, i), x1 = load(a, a_step, i + 2);
            const float64x2_t y0 = load(b, b_step, i), y1 = load(b, b_step, i + 2);
            vst1q_f64(out + i, lanes(x0, y0));
            vst1q_f64(out + i + 2, lanes(x1, y1));
        }
        for (; i < n; ++i) {
            out[i] = (*this)(a[i * a_step], b[i * b_step]);
        }
    }
};

struct BitAnd {
    template <class T>
    T operator()(T x, T y) const {
        if constexpr (std::is_same_v<T, bool>) {
            return x && y;
        } else {
            return static_cast<T>(x & y);
        }
    }
};

struct BitOr {
    template <class T>
    T operator()(T x, T y) const {
        if constexpr (std::is_same_v<T, bool>) {
            return x || y;
        } else {
            return static_cast<T>(x | y);
        }
    }
};

struct BitXor {
    template <class T>
    T operator()(T x, T y) const {
        if constexpr (std::is_same_v<T, bool>) {
            return x != y;
        } else {
            return static_cast<T>(x ^ y);
        }
    }
};

struct LeftShift {
    template <class T>
    T operator()(T x, T y) const {
        return shift_left(x, y);
    }
};

struct RightShift {
    template <class T>
    T operator()(T x, T y) const {
        return shift_right(x, y);
    }
};

template <class C, bool Maximum>
const BinaryLoop* extreme_for(NanPolicy nan) {
    constexpr std::int32_t cost = is_complex_v<C> ? 4 : 1;
    if (nan == NanPolicy::Omit) {
        return &kBinaryLoop<C, C, Extreme<Maximum, true>, cost>;
    }
    return &kBinaryLoop<C, C, Extreme<Maximum, false>, cost>;
}

template <class C>
const BinaryLoop* comparison_for(Binary op, NanPolicy nan) {
    constexpr std::int32_t cost = is_complex_v<C> ? 2 : 1;
    switch (op) {
    case Binary::Equal:
        return &kBinaryLoop<C, bool, Equal, cost>;
    case Binary::NotEqual:
        return &kBinaryLoop<C, bool, NotEqual, cost>;
    case Binary::Maximum:
        return extreme_for<C, true>(nan);
    case Binary::Minimum:
        return extreme_for<C, false>(nan);
    default:
        break;
    }
    if constexpr (is_complex_v<C>) {
        return nullptr;
    } else {
        switch (op) {
        case Binary::Less:
            return &kBinaryLoop<C, bool, Less, 1>;
        case Binary::LessEqual:
            return &kBinaryLoop<C, bool, LessEqual, 1>;
        case Binary::Greater:
            return &kBinaryLoop<C, bool, Greater, 1>;
        case Binary::GreaterEqual:
            return &kBinaryLoop<C, bool, GreaterEqual, 1>;
        default:
            break;
        }
        if constexpr (std::is_integral_v<C>) {
            switch (op) {
            case Binary::BitAnd:
                return &kBinaryLoop<C, C, BitAnd, 1>;
            case Binary::BitOr:
                return &kBinaryLoop<C, C, BitOr, 1>;
            case Binary::BitXor:
                return &kBinaryLoop<C, C, BitXor, 1>;
            default:
                break;
            }
        }
        if constexpr (is_int_v<C>) {
            switch (op) {
            case Binary::LeftShift:
                return &kBinaryLoop<C, C, LeftShift, 1>;
            case Binary::RightShift:
                return &kBinaryLoop<C, C, RightShift, 1>;
            default:
                break;
            }
        }
        return nullptr;
    }
}

} // namespace

const BinaryLoop* comparison_loop(Binary op, DType compute, NanPolicy nan) {
    return visit_numeric(compute, [&]<class C>() { return comparison_for<C>(op, nan); });
}

} // namespace pyst::detail
