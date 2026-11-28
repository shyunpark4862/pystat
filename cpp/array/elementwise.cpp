// SPDX-License-Identifier: MIT
/**
 * @file
 * The element-wise operations: dtype rules, argument checks and dispatch to the loop tables of
 * the kernel families (elementwise_arith, elementwise_compare, elementwise_unary,
 * elementwise_unary_complex).
 */

#include "array/elementwise.hpp"

#include <array>
#include <cstring>
#include <type_traits>
#include <vector>

#include "array/cast.hpp"
#include "array/elementwise_ops.hpp"
#include "array/iterate.hpp"
#include "array/loops.hpp"
#include "array/string_heap.hpp"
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

/** Byte range [lo, hi) that a view touches. */
std::pair<const char*, const char*> byte_range(const NDArray& a) {
    const char* lo = a.data();
    const char* hi = a.data() + a.itemsize();
    for (std::size_t d = 0; d < a.shape().size(); ++d) {
        if (a.shape()[d] == 0) {
            return {a.data(), a.data()};
        }
        std::int64_t span = a.strides()[d] * (a.shape()[d] - 1);
        (span < 0 ? lo : hi) += span;
    }
    return {lo, hi};
}

/**
 * True when writing `out` element by element could change elements of `in` not yet read: the
 * byte ranges intersect and `in` (broadcast to the result shape) is not the very same view.
 */
bool unsafe_overlap(const NDArray& out, const NDArray& in) {
    auto [olo, ohi] = byte_range(out);
    auto [ilo, ihi] = byte_range(in);
    if (olo == ohi || ilo == ihi || ohi <= ilo || ihi <= olo) {
        return false;
    }
    return !(in.data() == out.data() && in.itemsize() == out.itemsize() &&
             broadcast_strides(in, out.shape()) == out.strides());
}

NDArray prepare_out(const Shape& shape, DType dtype, const NDArray* out, const char* name) {
    if (out == nullptr) {
        return NDArray::allocate(dtype, shape);
    }
    if (out->shape() != shape || out->dtype() != dtype) {
        throw ValueError(std::string(name) + ": out must have the result's shape and dtype " +
                         std::string(info(dtype).name) +
                         "; pass an array of exactly that shape and dtype, or out=None");
    }
    if (!out->writeable()) {
        throw ValueError(std::string(name) + ": out is read-only; pass a writeable array");
    }
    return *out;
}

template <class T>
T load(const char* p) {
    T v;
    std::memcpy(&v, p, sizeof(T));
    return v;
}

/**
 * True when some element of `a` satisfies `pred`, called with the element in the C++ type of
 * `a`'s own dtype. The checks below ask questions (zero, negative, nan) whose answer the
 * widening to the compute dtype does not change.
 */
template <class Pred>
bool any_of(const NDArray& a, Pred pred) {
    return detail::visit(a.dtype(), [&]<class T>() {
        constexpr std::int64_t kCost = 1;
        std::vector<char> found(static_cast<std::size_t>(loop_blocks_upper_bound(a.shape(), kCost)),
                                0);
        std::array<char*, 1> base{a.data()};
        std::array<Shape, 1> strides{a.strides()};
        strided_loop<1>(
            a.shape(), base, strides,
            [&](std::int64_t block, const std::array<char*, 1>& p,
                const std::array<std::int64_t, 1>& s, std::int64_t n) {
                for (std::int64_t i = 0; i < n; ++i) {
                    if (pred(load<T>(p[0] + i * s[0]))) {
                        found[static_cast<std::size_t>(block)] = 1;
                        return;
                    }
                }
            },
            kCost);
        for (char f : found) {
            if (f != 0) {
                return true;
            }
        }
        return false;
    });
}

/** The comparison of two string arrays, on one thread (the heaps are read in place). */
void compare_strings(Binary op, const NDArray& a, const NDArray& b, const NDArray& r) {
    const StringHeap* ha = a.strings().get();
    const StringHeap* hb = b.strings().get();
    std::array<char*, 3> base{r.data(), a.data(), b.data()};
    std::array<Shape, 3> strides{r.strides(), broadcast_strides(a, r.shape()),
                                 broadcast_strides(b, r.shape())};
    strided_loop<3>(r.shape(), base, strides,
                    [&](std::int64_t, const std::array<char*, 3>& p,
                        const std::array<std::int64_t, 3>& s, std::int64_t n) {
                        for (std::int64_t i = 0; i < n; ++i) {
                            int c =
                                string_of(load<StringElement>(p[1] + i * s[1]), ha)
                                    .compare(string_of(load<StringElement>(p[2] + i * s[2]), hb));
                            bool v = false;
                            switch (op) {
                            case Binary::Equal:
                                v = c == 0;
                                break;
                            case Binary::NotEqual:
                                v = c != 0;
                                break;
                            case Binary::Less:
                                v = c < 0;
                                break;
                            case Binary::LessEqual:
                                v = c <= 0;
                                break;
                            case Binary::Greater:
                                v = c > 0;
                                break;
                            default:
                                v = c >= 0;
                                break;
                            }
                            std::memcpy(p[0] + i * s[0], &v, sizeof(v));
                        }
                    });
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
 * The checks that precede a numeric binary kernel: integer division by zero, negative integer
 * powers and shift counts, and nan under nan="raise".
 */
void check_operands(Binary op, DType compute, const NDArray& a, const NDArray& b, const char* name,
                    NanPolicy nan) {
    if (is_int_dtype(compute)) {
        if (op == Binary::FloorDivide || op == Binary::Remainder) {
            if (any_of(b, [](auto v) { return v == decltype(v){}; })) {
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
            if (op == Binary::Power && any_of(b, negative)) {
                throw ValueError(std::string(name) +
                                 ": integers to negative integer powers are not "
                                 "integers; convert to a float dtype first");
            }
            if ((op == Binary::LeftShift || op == Binary::RightShift) && any_of(b, negative)) {
                throw ValueError(std::string(name) + ": shift counts must be non-negative; shift "
                                                     "the other way for a negative count");
            }
        }
    }
    if (nan == NanPolicy::Raise && (op == Binary::Maximum || op == Binary::Minimum)) {
        auto has_nan = [](auto v) {
            return is_nan(v);
        };
        if (any_of(a, has_nan) || any_of(b, has_nan)) {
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
    DType real_of = x == DType::Complex64 ? DType::Float32 : DType::Float64;
    DType floating = (x == DType::Bool || is_int_dtype(x)) ? DType::Float64 : x;
    switch (op) {
    case Unary::Negative:
        compute = result = x == DType::Bool ? DType::Int64 : x;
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
        if (is_complex_dtype(x) || x == DType::Bool) {
            undefined(name, x);
        }
        compute = result = x;
        return;
    case Unary::Sign:
        if (x == DType::Bool) {
            undefined(name, x);
        }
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
        // angle of bool or integer input works on its float64 value, like the other real
        // functions of integers.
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
        compare_strings(op, a, b, r);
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
    if (!target.writeable()) {
        throw ValueError(std::string(name) +
                         ": the array is read-only; assign to a writeable copy, x.copy()");
    }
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
    DType compute, result;
    unary_dtypes(op, x, name, compute, result);
    const UnaryLoop* loop = is_complex_dtype(compute) ? detail::complex_unary_loop(op, compute)
                                                      : detail::real_unary_loop(op, compute);
    if (loop == nullptr || loop->result != result) {
        undefined(name, x);
    }
    Converted c;
    loop->strided(load_as(x, loop->compute, in, c), 0, static_cast<char*>(out), 0, 1);
    return result;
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
    DType compute, result;
    unary_dtypes(op, x.dtype(), name, compute, result);
    NDArray r = prepare_out(x.shape(), result, out, name);
    const UnaryLoop* loop = is_complex_dtype(compute) ? detail::complex_unary_loop(op, compute)
                                                      : detail::real_unary_loop(op, compute);
    if (loop == nullptr || loop->result != result) {
        undefined(name, x.dtype());
    }
    run_unary(*loop, x, r);
    return r;
}

} // namespace pyst
