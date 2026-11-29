// SPDX-License-Identifier: MIT
/**
 * @file
 * The element-wise operations: dtype rules, argument checks and dispatch to the loop tables of
 * the kernel families (elementwise_arith, elementwise_compare, elementwise_unary,
 * elementwise_unary_complex).
 */

#include "array/elementwise.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include <arm_neon.h>

#include "array/cast.hpp"
#include "array/elementwise_ops.hpp"
#include "array/iterate.hpp"
#include "array/loops.hpp"
#include "array/string_heap.hpp"
#include "array/string_kernels.hpp"
#include "base/error.hpp"

namespace pyst {

namespace {

using detail::is_int_v;
using detail::is_nan;

bool is_int_dtype(DType d) {
    return d == DType::UInt8 || d == DType::Int32 || d == DType::Int64;
}
bool is_float_dtype(DType d) {
    return d == DType::Float32 || d == DType::Float64;
}
bool is_complex_dtype(DType d) {
    return d == DType::Complex64 || d == DType::Complex128;
}

/**
 * The "; how to fix it" part for an operation not defined for dtype `d`: a conversion to a dtype
 * that the element-wise operations rejecting `d` accept. `binary` words it for two operands.
 */
std::string undefined_hint(DType d, bool binary) {
    if (d == DType::String) {
        return binary ? "; convert numbers stored as text with .astype(pyst.float64)"
                      : "; convert numbers stored as text with x.astype(pyst.float64)";
    }
    if (is_complex_dtype(d)) {
        return binary ? "; apply it to the real parts, for example pyst.real(a)"
                      : "; apply it to pyst.real(x) or abs(x)";
    }
    return binary ? "; convert the operands with .astype(pyst.int64)"
                  : "; convert with x.astype(pyst.int64)";
}

[[noreturn]] void undefined(const char* name, DType a) {
    std::string hint = undefined_hint(a, false);
    throw TypeError(std::string(name) + ": not defined for dtype " + std::string(info(a).name) +
                    hint);
}

[[noreturn]] void undefined(const char* name, DType a, DType b) {
    // The hint addresses the dtype the operation rejects: string, then complex, then the others.
    auto rank = [](DType d) {
        return d == DType::String ? 2 : is_complex_dtype(d) ? 1 : 0;
    };
    DType worst = rank(b) > rank(a) ? b : a;
    std::string hint = undefined_hint(worst, true);
    throw TypeError(std::string(name) + ": not defined for dtypes " + std::string(info(a).name) +
                    " and " + std::string(info(b).name) + hint);
}

/**
 * True when writing `out` element by element could change elements of `in` not yet read: the
 * byte ranges intersect and `in` (broadcast to the result shape) is not the very same view.
 */
bool unsafe_overlap(const NDArray& out, const NDArray& in) {
    if (!may_share_memory(out, in)) {
        return false;
    }
    return !(in.data() == out.data() && in.itemsize() == out.itemsize() &&
             broadcast_strides(in, out.shape()) == out.strides());
}

/** The loops of `op` for compute dtype `compute`, or null when the operation is not defined. */
const BinaryLoop* binary_loop(Binary op, DType compute, NanPolicy nan) {
    switch (op) {
    case Binary::Add:
    case Binary::Subtract:
    case Binary::Multiply:
    case Binary::TrueDivide:
    case Binary::FloorDivide:
    case Binary::Remainder:
    case Binary::Power:
        return detail::arithmetic_loop(op, compute);
    case Binary::Atan2:
    case Binary::Hypot:
    case Binary::CopySign:
    case Binary::NextAfter:
        return detail::function_loop(op, compute);
    case Binary::Equal:
    case Binary::NotEqual:
    case Binary::Less:
    case Binary::LessEqual:
    case Binary::Greater:
    case Binary::GreaterEqual:
    case Binary::BitAnd:
    case Binary::BitOr:
    case Binary::BitXor:
    case Binary::LeftShift:
    case Binary::RightShift:
    case Binary::Maximum:
    case Binary::Minimum:
        return detail::comparison_loop(op, compute, nan);
    }
    return nullptr;
}

/**
 * The loops of unary `op` for input of dtype `x`.
 *
 * @throws TypeError naming `name` when the operation is not defined for `x`.
 */
const UnaryLoop& find_unary_loop(Unary op, DType x, const char* name) {
    DType compute, result;
    unary_dtypes(op, x, name, compute, result);
    const UnaryLoop* loop = is_complex_dtype(compute) ? detail::complex_unary_loop(op, compute)
                                                      : detail::real_unary_loop(op, compute);
    if (loop == nullptr || loop->result != result) {
        undefined(name, x);
    }
    return *loop;
}

/**
 * The checks that precede a numeric binary kernel: integer division by zero, negative integer
 * powers and shift counts, and nan under nan="raise".
 */
void check_operands(Binary op, DType compute, const NDArray& a, const NDArray& b, const char* name,
                    NanPolicy nan) {
    if (is_int_dtype(compute)) {
        if (op == Binary::FloorDivide || op == Binary::Remainder) {
            if (detail::any_element(b, [](auto v) { return v == decltype(v){}; })) {
                throw ZeroDivisionError(
                    std::string(name) +
                    ": integer division by zero; convert to a float dtype for inf and nan results");
            }
        }
        if (compute != DType::UInt8) {
            auto negative = [](auto v) {
                if constexpr (std::is_signed_v<decltype(v)>) {
                    return v < 0;
                } else {
                    return false;
                }
            };
            if (op == Binary::Power && detail::any_element(b, negative)) {
                throw ValueError(std::string(name) +
                                 ": integers to negative integer powers are not "
                                 "integers; convert to a float dtype first");
            }
            if ((op == Binary::LeftShift || op == Binary::RightShift) &&
                detail::any_element(b, negative)) {
                throw ValueError(std::string(name) + ": shift counts must be non-negative; shift "
                                                     "the other way for a negative count");
            }
        }
    }
    if (nan == NanPolicy::Raise && (op == Binary::Maximum || op == Binary::Minimum)) {
        auto has_nan = [](auto v) {
            return is_nan(v);
        };
        if (detail::any_element(a, has_nan) || detail::any_element(b, has_nan)) {
            throw ValueError(
                std::string(name) +
                ": the input contains nan and nan=\"raise\"; remove the nan values or pass "
                "nan=\"propagate\" or nan=\"omit\"");
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------------------------
// dtype rules

void binary_dtypes(Binary op, DType a, DType b, const char* name, DType& compute, DType& result) {
    auto joint = promote(a, b);
    if (!joint) {
        undefined(name, a, b);
    }
    DType c = *joint;
    if (c == DType::String) {
        // Strings only compare (UTF-8 byte order, which is code point order).
        bool comparison = op == Binary::Equal || op == Binary::NotEqual || op == Binary::Less ||
                          op == Binary::LessEqual || op == Binary::Greater ||
                          op == Binary::GreaterEqual;
        if (!comparison) {
            throw TypeError(std::string(name) +
                            ": not defined for strings; pyst.strings.concat joins them");
        }
        compute = DType::String;
        result = DType::Bool;
        return;
    }
    bool both_bool = a == DType::Bool && b == DType::Bool;
    switch (op) {
    case Binary::Add:
    case Binary::Subtract:
    case Binary::Multiply:
    case Binary::Power:
        compute = result = both_bool ? DType::Int64 : c;
        return;
    case Binary::TrueDivide:
        compute = result = (c == DType::Bool || is_int_dtype(c)) ? DType::Float64 : c;
        return;
    case Binary::FloorDivide:
    case Binary::Remainder:
        if (is_complex_dtype(c)) {
            undefined(name, a, b);
        }
        compute = result = both_bool ? DType::Int64 : c;
        return;
    case Binary::Equal:
    case Binary::NotEqual:
        compute = c;
        result = DType::Bool;
        return;
    case Binary::Less:
    case Binary::LessEqual:
    case Binary::Greater:
    case Binary::GreaterEqual:
        if (is_complex_dtype(c)) {
            throw TypeError(std::string(name) +
                            ": complex numbers have no order; compare real or imag parts");
        }
        compute = c;
        result = DType::Bool;
        return;
    case Binary::BitAnd:
    case Binary::BitOr:
    case Binary::BitXor:
        if (!(c == DType::Bool || is_int_dtype(c))) {
            undefined(name, a, b);
        }
        compute = result = c;
        return;
    case Binary::LeftShift:
    case Binary::RightShift:
        if (!is_int_dtype(c)) {
            undefined(name, a, b);
        }
        compute = result = c;
        return;
    case Binary::Maximum:
    case Binary::Minimum:
        compute = result = c;
        return;
    case Binary::Atan2:
    case Binary::Hypot:
    case Binary::CopySign:
    case Binary::NextAfter:
        if (is_complex_dtype(c)) {
            undefined(name, a, b);
        }
        compute = result = is_float_dtype(c) ? c : DType::Float64;
        return;
    }
}

void unary_dtypes(Unary op, DType x, const char* name, DType& compute, DType& result) {
    if (x == DType::String) {
        undefined(name, x);
    }
    if (x == DType::Bool && op != Unary::Invert && op != Unary::IsNan && op != Unary::IsInf &&
        op != Unary::IsFinite) {
        // Apart from ~ and the tests of floating-point classes, unary functions read bool as the
        // integers 0 and 1 (conventions section 3): integer-valued ones give int64, real-valued
        // ones float64. The loops convert the bool input on load.
        x = DType::Int64;
    }
    DType real_of = x == DType::Complex64 ? DType::Float32 : DType::Float64;
    DType floating = (x == DType::Bool || is_int_dtype(x)) ? DType::Float64 : x;
    switch (op) {
    case Unary::Negative:
        compute = result = x;
        return;
    case Unary::Absolute:
        compute = x;
        result = is_complex_dtype(x) ? real_of : x;
        return;
    case Unary::Invert:
        if (!(x == DType::Bool || is_int_dtype(x))) {
            undefined(name, x);
        }
        compute = result = x;
        return;
    case Unary::Exp:
    case Unary::Log:
    case Unary::Log10:
    case Unary::Sqrt:
    case Unary::Sin:
    case Unary::Cos:
    case Unary::Tan:
    case Unary::Asin:
    case Unary::Acos:
    case Unary::Atan:
    case Unary::Sinh:
    case Unary::Cosh:
    case Unary::Tanh:
    case Unary::Asinh:
    case Unary::Acosh:
    case Unary::Atanh:
        compute = result = floating;
        return;
    case Unary::Expm1:
    case Unary::Log1p:
    case Unary::Log2:
    case Unary::Cbrt:
        if (is_complex_dtype(x)) {
            undefined(name, x);
        }
        compute = result = floating;
        return;
    case Unary::Floor:
    case Unary::Ceil:
    case Unary::Trunc:
    case Unary::Rint:
        if (is_complex_dtype(x)) {
            undefined(name, x);
        }
        compute = result = x;
        return;
    case Unary::Sign:
        compute = result = x;
        return;
    case Unary::IsNan:
    case Unary::IsInf:
    case Unary::IsFinite:
        compute = x;
        result = DType::Bool;
        return;
    case Unary::Real:
    case Unary::Imag:
    case Unary::Angle:
        // angle of integer input works on its float64 value, like the other real functions of
        // integers.
        compute = op == Unary::Angle && !is_complex_dtype(x) ? floating : x;
        result = is_complex_dtype(x) ? real_of : (op == Unary::Angle ? floating : x);
        return;
    case Unary::Conj:
        compute = result = x;
        return;
    case Unary::BitCount:
        if (!is_int_dtype(x)) {
            undefined(name, x);
        }
        compute = result = x;
        return;
    }
}

// ---------------------------------------------------------------------------------------------
// Binary operations

NDArray binary(Binary op, const NDArray& a, const NDArray& b, const NDArray* out, const char* name,
               NanPolicy nan) {
    if (out != nullptr && (unsafe_overlap(*out, a) || unsafe_overlap(*out, b))) {
        // An out that overlaps an input: compute into a separate array, then copy.
        NDArray r = binary(op, a, b, nullptr, name, nan);
        prepare_out(r.shape(), r.dtype(), out, name);
        WarningFlags ignored;
        cast_into(r, *out, ignored);
        return *out;
    }
    DType compute, result;
    binary_dtypes(op, a.dtype(), b.dtype(), name, compute, result);
    Shape shape = broadcast_shapes(a.shape(), b.shape(), name);
    NDArray r = prepare_out(shape, result, out, name);
    if (compute == DType::String) {
        string_kernels().compare(op, a, b, r);
        return r;
    }
    check_operands(op, compute, a, b, name, nan);
    const BinaryLoop* loop = binary_loop(op, compute, nan);
    if (loop == nullptr) {
        undefined(name, a.dtype(), b.dtype());
    }
    // Inputs of another dtype are converted on load inside the loop.
    run_binary(*loop, a, b, r);
    return r;
}

void binary_assign(Binary op, const NDArray& target, const NDArray& other, const char* name,
                   WarningFlags& flags) {
    require_writeable(target, name);
    DType compute, result;
    binary_dtypes(op, target.dtype(), other.dtype(), name, compute, result);
    if (result == target.dtype() &&
        broadcast_shapes(target.shape(), other.shape(), name) == target.shape()) {
        // The result fits the target exactly: write it in place, without a temporary. binary
        // copes with an `other` that overlaps the target.
        binary(op, target, other, &target, name);
        flags.total += target.size();
        return;
    }
    NDArray r = binary(op, target, other, nullptr, name);
    if (r.shape() != target.shape()) {
        throw ValueError(std::string(name) +
                         ": the result does not fit the array's shape; assign the result "
                         "to a new name instead");
    }
    cast_into(r, target, flags);
}

namespace {

/** Elements of the compute dtype, for an input converted on load. */
struct Converted {
    alignas(16) char bytes[16];
};

/**
 * The element at `p` of dtype `from` as the loops read it in dtype `to`: the conversion that
 * run_binary and run_unary apply to a broadcast (zero-step) input.
 */
const char* load_as(DType from, DType to, const void* p, Converted& buffer) {
    if (from == to) {
        return static_cast<const char*>(p);
    }
    cast_loop(from, to)(buffer.bytes, info(to).itemsize, static_cast<const char*>(p), 0, 1);
    return buffer.bytes;
}

} // namespace

DType binary_element(Binary op, DType a, const void* pa, DType b, const void* pb, void* out,
                     const char* name, NanPolicy nan) {
    DType compute, result;
    binary_dtypes(op, a, b, name, compute, result);
    check_operands(op, compute, NDArray::borrowed_scalar(const_cast<void*>(pa), a),
                   NDArray::borrowed_scalar(const_cast<void*>(pb), b), name, nan);
    const BinaryLoop* loop = binary_loop(op, compute, nan);
    if (loop == nullptr) {
        undefined(name, a, b);
    }
    Converted ca, cb;
    // A zero-dimensional operation runs the strided loop on one element with zero steps.
    loop->strided(load_as(a, loop->compute, pa, ca), 0, load_as(b, loop->compute, pb, cb), 0,
                  static_cast<char*>(out), 0, 1);
    return result;
}

DType unary_element(Unary op, DType x, const void* in, void* out, const char* name) {
    const UnaryLoop& loop = find_unary_loop(op, x, name);
    Converted c;
    loop.strided(load_as(x, loop.compute, in, c), 0, static_cast<char*>(out), 0, 1);
    return loop.result;
}

// ---------------------------------------------------------------------------------------------
// Unary operations

NDArray unary(Unary op, const NDArray& x, const NDArray* out, const char* name) {
    if (out != nullptr && unsafe_overlap(*out, x)) {
        NDArray r = unary(op, x, nullptr, name);
        prepare_out(r.shape(), r.dtype(), out, name);
        WarningFlags ignored;
        cast_into(r, *out, ignored);
        return *out;
    }
    const UnaryLoop& loop = find_unary_loop(op, x.dtype(), name);
    NDArray r = prepare_out(x.shape(), loop.result, out, name);
    run_unary(loop, x, r);
    return r;
}

const UnaryLoop* unary_loop(Unary op, DType d) {
    try {
        const UnaryLoop& loop = find_unary_loop(op, d, "");
        return loop.compute == d && loop.result == d ? &loop : nullptr;
    } catch (const TypeError&) {
        return nullptr;
    }
}

const BinaryLoop* float64_binary_loop(Binary op) {
    DType compute, result;
    try {
        binary_dtypes(op, DType::Float64, DType::Float64, "", compute, result);
    } catch (const TypeError&) {
        return nullptr;
    }
    if (compute != DType::Float64 || result != DType::Float64) {
        return nullptr;
    }
    const BinaryLoop* loop = binary_loop(op, compute, NanPolicy::Propagate);
    return loop != nullptr && loop->result == result ? loop : nullptr;
}

NDArray isclose(const NDArray& a, const NDArray& b, double rtol, double atol, bool equal_nan,
                const NDArray* out, const char* function, bool& every) {
    auto joint = promote(a.dtype(), b.dtype());
    if (!joint) {
        throw TypeError(std::string(function) +
                        ": strings and numbers cannot be compared; convert one with astype so "
                        "that both hold strings or both numbers");
    }
    const DType c = is_complex_dtype(*joint) ? DType::Complex128 : DType::Float64;
    WarningFlags ignored;
    Shape shape = broadcast_shapes(a.shape(), b.shape(), function);
    // The operands are converted into buffers of their own before anything is written, so an out
    // that overlaps them is safe.
    NDArray xb = NDArray::allocate(c, shape), yb = NDArray::allocate(c, shape);
    cast_into(a, xb, ignored);
    cast_into(b, yb, ignored);
    NDArray target = prepare_out(shape, DType::Bool, out, function);
    NDArray r = target.c_contiguous() ? target : NDArray::allocate(DType::Bool, shape);
    bool* o = reinterpret_cast<bool*>(r.data());
    every = true;
    auto run = [&]<class T>() {
        const T* p = reinterpret_cast<const T*>(xb.data());
        const T* q = reinterpret_cast<const T*>(yb.data());
        for (std::int64_t i = 0; i < r.size(); ++i) {
            bool close;
            if (detail::is_nan(p[i]) || detail::is_nan(q[i])) {
                close = equal_nan && detail::is_nan(p[i]) && detail::is_nan(q[i]);
            } else if (p[i] == q[i]) {
                close = true;
            } else {
                double diff = std::abs(p[i] - q[i]);
                double scale = std::max(std::abs(p[i]), std::abs(q[i]));
                close = std::isfinite(diff) && diff <= std::max(rtol * scale, atol);
            }
            o[i] = close;
            every = every && close;
        }
    };
    if (c == DType::Complex128) {
        run.template operator()<std::complex<double>>();
    } else {
        run.template operator()<double>();
    }
    if (r.data() != target.data()) {
        copy_into(r, target);
    }
    return target;
}

namespace {

NDArray converted(const NDArray& a, DType d) {
    if (a.dtype() == d) {
        return a;
    }
    WarningFlags ignored;
    return cast(a, d, ignored);
}

/** where of contiguous runs: `o[i] = c[i] ? u[i] : v[i]` over n elements of word type W. */
template <class W>
void select_run(W* o, const std::uint8_t* c, const W* u, const W* v, std::int64_t n) {
    std::int64_t start = 0;
    if constexpr (sizeof(W) == 8) {
        // Eight flags widen to eight 64-bit masks that pick lanes with NEON bit selects.
        const auto* uq = reinterpret_cast<const std::uint64_t*>(u);
        const auto* vq = reinterpret_cast<const std::uint64_t*>(v);
        auto* oq = reinterpret_cast<std::uint64_t*>(o);
        for (; start + 8 <= n; start += 8) {
            uint16x8_t f16 = vmovl_u8(vld1_u8(c + start));
            uint32x4_t f32[2] = {vmovl_u16(vget_low_u16(f16)), vmovl_u16(vget_high_u16(f16))};
            for (int h = 0; h < 4; ++h) {
                uint32x2_t f = h % 2 == 0 ? vget_low_u32(f32[h / 2]) : vget_high_u32(f32[h / 2]);
                uint64x2_t m =
                    vreinterpretq_u64_s64(vnegq_s64(vreinterpretq_s64_u64(vmovl_u32(f))));
                const std::int64_t at = start + 2 * h;
                vst1q_u64(oq + at, vbslq_u64(m, vld1q_u64(uq + at), vld1q_u64(vq + at)));
            }
        }
    }
    if constexpr (std::is_integral_v<W>) {
        for (std::int64_t i = start; i < n; ++i) {
            const W m = static_cast<W>(W{0} - static_cast<W>(c[i]));
            o[i] = static_cast<W>((u[i] & m) | (v[i] & static_cast<W>(~m)));
        }
    } else {
        for (std::int64_t i = 0; i < n; ++i) {
            o[i] = c[i] ? u[i] : v[i];
        }
    }
}

} // namespace

NDArray where(const NDArray& condition, const NDArray& a, const NDArray& b, const NDArray* out) {
    if (condition.dtype() != DType::Bool) {
        throw TypeError("where: condition must be a bool array; compare explicitly, e.g. x != 0");
    }
    auto joint = promote(a.dtype(), b.dtype());
    if (!joint) {
        throw TypeError("where: strings and numbers cannot be combined; convert one of a and b "
                        "with astype first");
    }
    if (out != nullptr && *joint == DType::String) {
        throw TypeError("where: out is not available for string results, whose lengths are not "
                        "known in advance; leave out out");
    }
    if (out != nullptr &&
        (unsafe_overlap(*out, condition) || unsafe_overlap(*out, a) || unsafe_overlap(*out, b))) {
        NDArray r = where(condition, a, b, nullptr);
        prepare_out(r.shape(), r.dtype(), out, "where");
        copy_into(r, *out);
        return *out;
    }
    Shape shape = broadcast_shapes(broadcast_shapes(condition.shape(), a.shape(), "where"),
                                   b.shape(), "where");
    NDArray x = converted(a, *joint), y = converted(b, *joint);
    if (*joint == DType::String && x.strings() != y.strings()) {
        // Rebuild y's strings in x's heap so that elements of both can be copied directly.
        NDArray z = NDArray::allocate(DType::String, y.shape());
        z.share_strings(x);
        copy_into(y, z);
        y = z;
    }
    NDArray r = prepare_out(shape, *joint, out, "where");
    if (out == nullptr) {
        r.share_strings(x);
    }
    std::array<char*, 4> base{r.data(), condition.data(), x.data(), y.data()};
    std::array<Shape, 4> strides{r.strides(), broadcast_strides(condition, shape),
                                 broadcast_strides(x, shape), broadcast_strides(y, shape)};
    with_item_word(r.itemsize(), [&]<class W>() {
        constexpr auto w = static_cast<std::int64_t>(sizeof(W));
        strided_loop<4>(
            shape, base, strides,
            [](std::int64_t, std::array<char*, 4> p, std::array<std::int64_t, 4> s,
               std::int64_t n) {
                const auto* c = reinterpret_cast<const std::uint8_t*>(p[1]);
                if (s[0] == w && s[1] == 1 && s[2] == w && s[3] == w) {
                    select_run(reinterpret_cast<W*>(p[0]), c, reinterpret_cast<const W*>(p[2]),
                               reinterpret_cast<const W*>(p[3]), n);
                    return;
                }
                for (std::int64_t i = 0; i < n; ++i) {
                    const char* from = c[i * s[1]] ? p[2] + i * s[2] : p[3] + i * s[3];
                    std::memcpy(p[0] + i * s[0], from, sizeof(W));
                }
            },
            2);
    });
    return r;
}

} // namespace pyst
