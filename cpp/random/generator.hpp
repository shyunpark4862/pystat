// SPDX-License-Identifier: MIT
/**
 * @file
 * The random-number generator: a Philox key and an atomically reserved position.
 */

#pragma once

#include <atomic>
#include <cstdint>
#include <vector>

#include "random/philox.hpp"

namespace pyst::random {

/** A Philox generator. Reserving positions is thread-safe. */
class Generator {
public:
    /** A generator with key `key` at `position`. */
    Generator(Key key, std::uint64_t position) : key_(key), position_(position) {}

    Generator(const Generator& other)
        : key_(other.key_), position_(other.position_.load(std::memory_order_relaxed)) {}

    Generator& operator=(const Generator& other) {
        key_ = other.key_;
        position_.store(other.position_.load(std::memory_order_relaxed), std::memory_order_relaxed);
        return *this;
    }

    /** The draws of a new call on stream 0; the position is reserved for that call only. */
    Draws reserve() { return {key_, position_.fetch_add(1, std::memory_order_relaxed), 0}; }

    [[nodiscard]] Key key() const { return key_; }

    [[nodiscard]] std::uint64_t position() const {
        return position_.load(std::memory_order_relaxed);
    }

    /** `n` independent generators derived from this one (one position is reserved). */
    std::vector<Generator> spawn(std::uint64_t n);

private:
    Key key_;
    std::atomic<std::uint64_t> position_;
};

/** The key absorbed from seed words: `kind` separates an int seed (0) from a sequence (1). */
Key key_from_words(const std::vector<std::uint64_t>& words, std::uint64_t kind);

/** A key from 128 bits of operating-system entropy. */
Key entropy_key();

/** The process-wide default generator. */
Generator& default_generator();

} // namespace pyst::random
