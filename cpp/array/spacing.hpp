// SPDX-License-Identifier: MIT
/**
 * @file
 * Evenly spaced float64 values: the points of linspace (also the edges of equal-width histogram
 * bins) and the length of a float arange.
 */

#pragma once

#include <cmath>
#include <cstdint>

namespace pyst {

/**
 * `num` evenly spaced values from start to stop into out, stop itself included when `endpoint`
 * (num - 1 intervals) and left out otherwise (num intervals). With step = (stop - start) / div,
 * points in the first half are start + i step and those in the second half stop - (div - i) step,
 * so that the errors of both halves are alike, the first point is exactly start and, with
 * `endpoint`, the last one exactly stop. Each point is within about eps max(|start|, |stop|) of
 * its exact value (contracts/array.toml, linspace).
 */
inline void linspace_fill(double start, double stop, std::int64_t num, bool endpoint, double* out) {
    std::int64_t div = endpoint ? num - 1 : num;
    if (div <= 0) {
        if (num == 1) {
            out[0] = start;
        }
        return;
    }
    double step = (stop - start) / static_cast<double>(div);
    for (std::int64_t i = 0; i < num; ++i) {
        out[i] = 2 * i < div ? std::fma(static_cast<double>(i), step, start)
                             : std::fma(-static_cast<double>(div - i), step, stop);
    }
    if (endpoint) {
        out[num - 1] = stop;
    }
}

/**
 * The number of values of a float arange: the count of the integers k >= 0 whose value
 * fl(start + k step), rounded once, lies below stop (above it for step < 0). The values are
 * monotone in k, so the count is the first k whose value reaches stop; the quotient
 * (stop - start) / step gives it to within one or two, and the values themselves settle the end.
 * Every value then lies in [start, stop) as rounded. Returns -1 when the count exceeds 2^52 (or
 * is infinite). With a bound or the step not finite the count is that of the quotient, 0 for nan.
 */
inline std::int64_t arange_count(double start, double stop, double step) {
    double estimate = std::ceil((stop - start) / step);
    if (estimate > 0x1p52) {
        return -1;
    }
    double n = estimate > 0 ? estimate : 0.0;
    if (!std::isfinite(start) || !std::isfinite(stop) || !std::isfinite(step)) {
        return static_cast<std::int64_t>(n);
    }
    auto inside = [&](double k) {
        double value = std::fma(k, step, start);
        return step > 0 ? value < stop : value > stop;
    };
    while (n > 0 && !inside(n - 1)) {
        n -= 1;
    }
    while (inside(n)) {
        n += 1;
    }
    return static_cast<std::int64_t>(n);
}

} // namespace pyst
