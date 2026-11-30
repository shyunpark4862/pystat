// SPDX-License-Identifier: MIT
/**
 * @file
 * Element-wise operations: the arithmetic, comparison and bitwise operators, and the element-wise
 * mathematical functions of the top level (conventions sections 2 and 3).
 */

#pragma once

#include <string>

#include "array/ndarray.hpp"
#include "base/warnings.hpp"

namespace pyst {

/** Operations with two operands. */
enum class Binary {
    Add,
    Subtract,
    Multiply,
    TrueDivide,
    FloorDivide,
    Remainder,
    Power,
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    BitAnd,
    BitOr,
    BitXor,
    LeftShift,
    RightShift,
    Maximum,
    Minimum,
    Atan2,
    Hypot,
    CopySign,
    NextAfter,
};

/** Operations with one operand. */
enum class Unary {
    Negative,
    Absolute,
    Invert,
    Exp,
    Expm1,
    Log,
    Log1p,
    Log2,
    Log10,
    Sqrt,
    Cbrt,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Asinh,
    Acosh,
    Atanh,
    Floor,
    Ceil,
    Trunc,
    Rint,
    Sign,
    IsNan,
    IsInf,
    IsFinite,
    Real,
    Imag,
    Conj,
    Angle,
    BitCount,
};

/**
 * The `nan=` option: how nan inputs are treated by the element-wise `Maximum` and `Minimum`, the
 * reductions and the cumulative operations. Propagate gives nan, Omit skips nan inputs, Raise
 * throws ValueError when one is present.
 */
enum class NanPolicy { Propagate, Omit, Raise };

/**
 * The dtype in which `op` computes for operands of dtypes `a` and `b`, and the dtype of its
 * result.
 *
 * @throws TypeError naming `name` when the operation is not defined for these dtypes.
 */
void binary_dtypes(Binary op, DType a, DType b, const char* name, DType& compute, DType& result);

/** The compute and result dtypes of `op` for an operand of dtype `x`. */
void unary_dtypes(Unary op, DType x, const char* name, DType& compute, DType& result);

struct UnaryLoop;
struct BinaryLoop;

/**
 * The loops of unary `op` when input of dtype `d` computes in `d` and gives `d`, otherwise null:
 * what a Python scalar of dtype `d` runs (unary_element), for call paths that look the loop up
 * once.
 */
const UnaryLoop* unary_loop(Unary op, DType d);

/**
 * The loops of binary `op` when two float64 operands compute and give float64 under
 * nan="propagate", otherwise null.
 */
const BinaryLoop* float64_binary_loop(Binary op);

/**
 * Apply `op` to `a` and `b` with broadcasting.
 *
 * @param out   When not null, the array that receives the result; it must have the broadcast shape
 *              and the result dtype exactly.
 * @param nan   The nan policy of Maximum and Minimum; ignored by other operations.
 * @throws ZeroDivisionError for integer division or remainder by zero.
 * @throws ValueError for integer powers with negative exponents and negative shift counts.
 */
NDArray binary(Binary op, const NDArray& a, const NDArray& b, const NDArray* out, const char* name,
               NanPolicy nan = NanPolicy::Propagate);

/**
 * The augmented assignment `target op= other`: apply `op` to `target` and `other` and store the
 * result into `target` by the casting rules (conventions section 4).
 *
 * When the result has `target`'s dtype and shape, it is written into `target` directly, without a
 * temporary; otherwise it is computed into a temporary and cast into `target`.
 *
 * @param flags  Receives the cast counts of the store and the number of elements stored, as
 *               cast_into does.
 * @throws ValueError when `target` is read-only or the broadcast result does not have its shape;
 *         the errors of binary otherwise.
 */
void binary_assign(Binary op, const NDArray& target, const NDArray& other, const char* name,
                   WarningFlags& flags);

/** Apply `op` to every element of `x`; `out` as for binary. */
NDArray unary(Unary op, const NDArray& x, const NDArray* out, const char* name);

/**
 * Apply `op` to one element: the computation, the result and the errors of unary on a
 * zero-dimensional array of dtype `x`, without allocating.
 *
 * @param in   The element, of dtype `x` (numeric).
 * @param out  Receives the result element (at most 16 bytes, aligned to 16).
 * @return The dtype of the result.
 */
DType unary_element(Unary op, DType x, const void* in, void* out, const char* name);

/**
 * Apply `op` to one element of dtype `a` and one of dtype `b` (numeric): the computation, the
 * result and the errors of binary on zero-dimensional arrays, without allocating.
 *
 * @param out  Receives the result element (at most 16 bytes, aligned to 16).
 * @return The dtype of the result.
 */
DType binary_element(Binary op, DType a, const void* pa, DType b, const void* pb, void* out,
                     const char* name, NanPolicy nan = NanPolicy::Propagate);

/**
 * Per element pair of `a` and `b` (broadcast), whether |a - b| <= max(rtol max(|a|, |b|), atol),
 * computed in float64 or complex128: a test symmetric in a and b. Equal values are close, nan is
 * close to nan only with `equal_nan`, and infinite differences are not close. `out` as for
 * binary (a bool array). Float64 runs are tested with NEON, large arrays in parallel blocks.
 *
 * @throws TypeError naming `function` when strings meet numbers.
 */
NDArray isclose(const NDArray& a, const NDArray& b, double rtol, double atol, bool equal_nan,
                const NDArray* out, const char* function);

/**
 * Whether every pair of isclose(a, b, ...) is close, without storing the flags: once a block finds
 * a pair that is not, the blocks that start later skip their elements.
 *
 * @throws TypeError naming `function` when strings meet numbers.
 */
bool allclose(const NDArray& a, const NDArray& b, double rtol, double atol, bool equal_nan,
              const char* function);

/**
 * Per element of the broadcast of `condition`, `a` and `b`, the element of `a` where the
 * condition is true and of `b` elsewhere, in the promotion of their dtypes. `out` as for binary;
 * string results take none.
 *
 * @throws TypeError when the condition is not bool, when strings meet numbers, and for `out`
 *         with string results.
 */
NDArray where(const NDArray& condition, const NDArray& a, const NDArray& b, const NDArray* out);

} // namespace pyst
