// SPDX-License-Identifier: MIT
/**
 * @file
 * Seeding, entropy and spawning of generators.
 */

#include "random/generator.hpp"

#include <sys/random.h>

#include "base/error.hpp"

namespace pyst::random {

std::vector<Generator> Generator::spawn(std::uint64_t n) {
    Draws d = reserve();
    std::vector<Generator> out;
    out.reserve(n);
    for (std::uint64_t j = 0; j < n; ++j) {
        Block b = d.block(j, 0);
        out.emplace_back(Key{b[0], b[1]}, 0);
    }
    return out;
}

Key key_from_words(const std::vector<std::uint64_t>& words, std::uint64_t kind) {
    // The fractional digits of pi, so that the empty sequence also has an arbitrary key.
    Key k{0x243F6A8885A308D3ULL, 0x13198A2E03707344ULL};
    auto count = static_cast<std::uint64_t>(words.size());
    if (words.empty()) {
        Block b = philox({0, 0, kind, 0}, k);
        return {b[0], b[1]};
    }
    for (std::uint64_t i = 0; i < count; ++i) {
        Block b = philox({words[i], i, kind, count}, k);
        k = {b[0] ^ k[0], b[1] ^ k[1]};
    }
    return k;
}

Key entropy_key() {
    Key k{};
    if (getentropy(k.data(), sizeof(k)) != 0) {
        throw ValueError("random: the operating system did not provide entropy for a generator "
                         "without a seed; pass a seed, for example rng=pyst.random.Generator(0)");
    }
    return k;
}

Generator& default_generator() {
    static Generator g(entropy_key(), 0);
    return g;
}

} // namespace pyst::random
