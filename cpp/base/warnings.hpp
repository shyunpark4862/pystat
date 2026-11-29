// SPDX-License-Identifier: MIT
/**
 * @file
 * Warning counts reported by kernels. Kernels never call into Python; the bindings turn the
 * counts into at most one warning per class after the kernel returns.
 */

#pragma once

#include <array>
#include <cstdint>

namespace pyst {

/** The warning classes of pystat.warnings, in a fixed order. */
enum class Warning : std::uint8_t { Cast, Convergence, Conditioning, Accuracy, Data };

inline constexpr int kNumWarnings = 5;

/**
 * Counts of affected elements per warning class, and the number of elements examined.
 *
 * Counts from separate blocks are merged with `merge`, which keeps the result independent of how
 * work was split across threads.
 */
struct WarningFlags {
    std::array<std::int64_t, kNumWarnings> counts{};
    std::int64_t total = 0;
    /** The kinds of loss behind the Cast count, one bit per CastLoss (array/cast.hpp), when
     * the code that counted them knows the kind; the message names a single kind. */
    std::uint8_t cast_losses = 0;

    /** Add `n` affected elements to class `w`. */
    void add(Warning w, std::int64_t n = 1) { counts[static_cast<std::size_t>(w)] += n; }

    /** The number of affected elements of class `w`. */
    std::int64_t count(Warning w) const { return counts[static_cast<std::size_t>(w)]; }

    /** Fold the counts of another block into these. */
    void merge(const WarningFlags& other) {
        for (std::size_t i = 0; i < counts.size(); ++i) {
            counts[i] += other.counts[i];
        }
        total += other.total;
        cast_losses |= other.cast_losses;
    }

    /** True when some class has a nonzero count. */
    bool any() const {
        for (std::int64_t c : counts) {
            if (c != 0) {
                return true;
            }
        }
        return false;
    }
};

} // namespace pyst
