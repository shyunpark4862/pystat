// SPDX-License-Identifier: MIT
/**
 * @file
 * Declarations of the infrastructure probe kernel.
 */

#pragma once

namespace pyst::probe {

/**
 * Evaluate the error function with the platform's libm.
 *
 * @param x  Argument.
 * @return   erf(x).
 */
double erf(double x);

} // namespace pyst::probe
