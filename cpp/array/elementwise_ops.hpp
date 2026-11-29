// SPDX-License-Identifier: MIT
/**
 * @file
 * The lookup functions of the loop tables of the element-wise kernel families, with the element
 * semantics they share (element.hpp). Internal to cpp/array.
 */

#pragma once

#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "array/element.hpp"
#include "array/elementwise.hpp"
#include "array/loops.hpp"

namespace pyst::detail {

// ---------------------------------------------------------------------------------------------
// Loop tables of the kernel families, one translation unit each. A null result means that the
// operation is not defined for the compute dtype.

/** Add, Subtract, Multiply, TrueDivide, FloorDivide, Remainder and Power (elementwise_arith). */
const BinaryLoop* arithmetic_loop(Binary op, DType compute);

/** Atan2, Hypot, CopySign and NextAfter (elementwise_arith). */
const BinaryLoop* function_loop(Binary op, DType compute);

/** The comparisons, Maximum and Minimum, and the bitwise operations (elementwise_compare). */
const BinaryLoop* comparison_loop(Binary op, DType compute, NanPolicy nan);

/** Unary operations on bool, integer and real dtypes (elementwise_unary). */
const UnaryLoop* real_unary_loop(Unary op, DType compute);

/** Unary operations on complex dtypes (elementwise_unary_complex). */
const UnaryLoop* complex_unary_loop(Unary op, DType compute);

} // namespace pyst::detail
