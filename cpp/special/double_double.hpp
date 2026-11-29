// SPDX-License-Identifier: MIT
/**
 * @file
 * exp and log in double-double arithmetic (base/double_double.hpp), from the tables of
 * special/approx.inc.
 */

#pragma once

#include "base/double_double.hpp"

namespace pyst::special {

/** exp(a) as a double-double; overflow gives inf and underflow 0. */
DD exp_dd(DD a);

/** exp(a) - 1 as a double-double, with its relative accuracy for small |a|. */
DD expm1_dd(DD a);

/** log(x) as a double-double for x > 0. */
DD log_dd(double x);

/** log(a) as a double-double for a > 0. */
DD log_dd(DD a);

} // namespace pyst::special
