// SPDX-License-Identifier: MIT
/**
 * @file
 * A probe kernel that exercises the infrastructure (references, accuracy, benchmarks, goldens)
 * before any library module exists. It is internal and is removed once real modules cover the
 * same paths.
 */

#include "probe/probe.hpp"

#include <cmath>

namespace pyst::probe {

double erf(double x) {
    return std::erf(x);
}

} // namespace pyst::probe
