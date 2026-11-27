// SPDX-License-Identifier: MIT
/**
 * @file
 * Storage of the bytes of long strings (conventions section 9).
 *
 * A string element is a 16-byte view. Strings of at most 12 bytes live inside the element; longer
 * ones keep their first 4 bytes in the element and point into a block of a StringHeap. Blocks are
 * never modified after bytes are written, so arrays derived from one another share a heap, and
 * appending new strings never disturbs existing elements.
 */

#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string_view>
#include <vector>

#include "base/buffer.hpp"
#include "base/dtype.hpp"

namespace pyst {

/** Longest string stored inside its element. */
inline constexpr std::uint32_t kInlineBytes = 12;

/** An append-only list of byte blocks shared by string arrays. */
class StringHeap {
public:
    /** An element holding `text`, appending its bytes to this heap when it is long. */
    StringElement make(std::string_view text);

    /** The bytes of `e`; valid while this heap is alive. */
    std::string_view view(const StringElement& e) const;

    /** Number of blocks; element buffer indices of another heap shift by this when merged. */
    std::uint32_t blocks() const;

    /** Append the blocks of `other` (shared, not copied); returns the index of its first block. */
    std::uint32_t adopt(const StringHeap& other);

private:
    mutable std::mutex mutex_;
    std::vector<std::shared_ptr<Buffer>> blocks_;
    std::size_t used_ = 0; ///< Bytes used in the last block.
};

/** The bytes of an element of `heap` (inline strings need no heap). */
std::string_view string_of(const StringElement& e, const StringHeap* heap);

} // namespace pyst
