// SPDX-License-Identifier: MIT
/**
 * @file
 * Assertions of internal invariants: conditions that no argument can break, unlike the checks
 * that throw the errors of the conventions.
 */

#pragma once

#include <cstdio>
#include <cstdlib>

namespace pyst::detail {

/** Report the failed assertion `condition` at `file`:`line` on stderr and abort. */
[[noreturn]] inline void assertion_failed(const char* condition, const char* file, int line) {
    std::fprintf(stderr, "pystat: internal assertion failed: %s (%s:%d)\n", condition, file, line);
    std::abort();
}

} // namespace pyst::detail

/**
 * Check the internal invariant `condition` in debug builds, where a violation aborts with its
 * place; release builds (NDEBUG) do not evaluate it (it stays an unevaluated operand, so the
 * variables it names count as used). Code after a failed assertion stays well defined, so
 * release builds of an unreachable branch still return a value.
 */
#ifdef NDEBUG
#define PYST_ASSERT(condition) static_cast<void>(sizeof(condition))
#else
#define PYST_ASSERT(condition)                                                                     \
    ((condition) ? static_cast<void>(0)                                                            \
                 : ::pyst::detail::assertion_failed(#condition, __FILE__, __LINE__))
#endif
