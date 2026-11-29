// SPDX-License-Identifier: MIT
/**
 * @file
 * The table of the string kernels (string_kernels.hpp).
 */

#include "array/string_kernels.hpp"

#include "base/assert.hpp"

namespace pyst {

namespace {

/** Constant-initialized, so it is empty before any dynamic initialization registers into it. */
constinit StringKernels g_kernels{};

} // namespace

void register_string_kernels(const StringKernels& kernels) {
    g_kernels = kernels;
}

const StringKernels& string_kernels() {
    PYST_ASSERT(g_kernels.concat != nullptr);
    return g_kernels;
}

} // namespace pyst
