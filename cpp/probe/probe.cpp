// SPDX-License-Identifier: MIT
/**
 * @file
 * A probe kernel that exercises the infrastructure (references, accuracy, benchmarks, goldens)
 * before any library module exists. It is internal and is removed once real modules cover the
 * same paths.
 */

#include "probe/probe.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "base/thread_pool.hpp"

namespace pyst::probe {

double erf(double x) {
    return std::erf(x);
}

} // namespace pyst::probe

namespace pyst::probe {

double parallel_sum(std::int64_t n, std::int64_t block) {
    std::int64_t n_blocks = (n + block - 1) / block;
    std::vector<double> sums(static_cast<std::size_t>(n_blocks));
    parallel_for(n_blocks, [&](std::int64_t b) {
        double s = 0.0;
        std::int64_t end = std::min(n, (b + 1) * block);
        for (std::int64_t i = b * block; i < end; ++i) {
            s += std::sin(static_cast<double>(i));
        }
        sums[static_cast<std::size_t>(b)] = s;
    });
    double total = 0.0;
    for (double s : sums) {
        total += s;
    }
    return total;
}

void parallel_raise(std::int64_t n_blocks, std::int64_t failing) {
    parallel_for(n_blocks, [&](std::int64_t b) {
        if (b == failing) {
            throw ValueError("block " + std::to_string(b) + " failed");
        }
    });
}

} // namespace pyst::probe
