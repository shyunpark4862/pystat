// SPDX-License-Identifier: MIT
/**
 * @file
 * Counting: bincount and histograms.
 */

#include "array/histogram.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>

#include "array/cast.hpp"
#include "array/spacing.hpp"
#include "base/error.hpp"
#include "base/thread_pool.hpp"

namespace pyst {

namespace {

/**
 * Check that the n values are non-negative and below `bins`, or with `grow` set `bins` to the
 * largest value plus one. The extremes come from one pass without branches on the values.
 */
template <class T>
void check_bins(const T* p, std::int64_t n, std::int64_t& bins, bool grow) {
    if (n == 0) {
        return;
    }
    constexpr std::int64_t kBlock = std::int64_t{1} << 16;
    const std::int64_t blocks = (n + kBlock - 1) / kBlock;
    std::vector<T> lows(static_cast<std::size_t>(blocks)), highs(static_cast<std::size_t>(blocks));
    auto extremes = [&](std::int64_t b) {
        T lo = std::numeric_limits<T>::max(), hi = std::numeric_limits<T>::min();
        const std::int64_t last = std::min(n, (b + 1) * kBlock);
        for (std::int64_t i = b * kBlock; i < last; ++i) {
            lo = p[i] < lo ? p[i] : lo;
            hi = p[i] > hi ? p[i] : hi;
        }
        lows[static_cast<std::size_t>(b)] = lo;
        highs[static_cast<std::size_t>(b)] = hi;
    };
    if (n >= (std::int64_t{1} << 17)) {
        parallel_for(blocks, extremes);
    } else {
        extremes(0);
    }
    const T low = *std::min_element(lows.begin(), lows.end());
    const T high = *std::max_element(highs.begin(), highs.end());
    if (low < 0) {
        throw ValueError("bincount: x must be non-negative; shift the values, "
                         "for example x - pyst.min(x)");
    }
    const auto top = static_cast<std::int64_t>(high);
    if (grow) {
        bins = std::max(bins, top + 1);
    } else if (top >= bins) {
        throw ValueError("bincount: the value " + std::to_string(top) +
                         " is not below length; pass length=" + std::to_string(top + 1) +
                         " or more, or None for max(x) + 1");
    }
}

/**
 * Occurrences of each value of the contiguous integer array `a` in `bins` bins. Large inputs
 * count into one histogram per part in parallel and add them; the counts are exact integers, so
 * the parts may follow the thread count.
 */
NDArray count_values(const NDArray& a, std::int64_t bins, bool grow) {
    NDArray out;
    auto run = [&]<class T>() {
        const T* p = reinterpret_cast<const T*>(a.data());
        const std::int64_t n = a.size();
        check_bins(p, n, bins, grow);
        out = NDArray::allocate(DType::Int64, {bins}, true);
        auto* o = reinterpret_cast<std::int64_t*>(out.data());
        const std::int64_t parts =
            std::min<std::int64_t>(independent_blocks(1), n / (std::int64_t{1} << 16));
        // A histogram per part pays off only while the parts are much longer than the bins.
        if (parts < 2 || bins * 16 > n / std::max<std::int64_t>(parts, 1)) {
            for (std::int64_t i = 0; i < n; ++i) {
                ++o[p[i]];
            }
            return;
        }
        std::vector<std::vector<std::int64_t>> partial(static_cast<std::size_t>(parts));
        parallel_for(parts, [&](std::int64_t part) {
            auto& h = partial[static_cast<std::size_t>(part)];
            h.assign(static_cast<std::size_t>(bins), 0);
            const std::int64_t first = n * part / parts, last = n * (part + 1) / parts;
            for (std::int64_t i = first; i < last; ++i) {
                ++h[static_cast<std::size_t>(p[i])];
            }
        });
        const std::int64_t chunks = (bins + 4095) / 4096;
        parallel_for(chunks, [&](std::int64_t chunk) {
            const std::int64_t last = std::min(bins, (chunk + 1) * 4096);
            for (const auto& h : partial) {
                for (std::int64_t b = chunk * 4096; b < last; ++b) {
                    o[b] += h[static_cast<std::size_t>(b)];
                }
            }
        });
    };
    switch (a.dtype()) {
    case DType::UInt8:
        run.template operator()<std::uint8_t>();
        break;
    case DType::Int32:
        run.template operator()<std::int32_t>();
        break;
    default:
        run.template operator()<std::int64_t>();
        break;
    }
    return out;
}

} // namespace

NDArray bincount(const NDArray& x, const NDArray* weights, std::int64_t length, bool grow) {
    std::int64_t bins = length;
    if (weights == nullptr) {
        return count_values(x.c_contiguous() ? x : x.copy(), bins, grow);
    }
    WarningFlags ignored;
    NDArray idx = cast(x, DType::Int64, ignored);
    const auto* p = reinterpret_cast<const std::int64_t*>(idx.data());
    check_bins(p, idx.size(), bins, grow);
    NDArray wf = cast(*weights, DType::Float64, ignored);
    const std::int64_t k = weights->ndim() == 2 ? weights->shape()[1] : 1;
    Shape shape = weights->ndim() == 2 ? Shape{bins, k} : Shape{bins};
    NDArray out = NDArray::allocate(DType::Float64, shape, true);
    auto* o = reinterpret_cast<double*>(out.data());
    const auto* q = reinterpret_cast<const double*>(wf.data());
    // A single pass in input order: the sums do not depend on any thread count.
    for (std::int64_t i = 0; i < idx.size(); ++i) {
        for (std::int64_t c = 0; c < k; ++c) {
            o[p[i] * k + c] += q[i * k + c];
        }
    }
    return out;
}

std::vector<double> histogram_edges(const NDArray& column, std::int64_t count,
                                    const double* range) {
    double lo = 0, hi = 0;
    if (range != nullptr) {
        lo = range[0];
        hi = range[1];
    } else {
        const double* p = reinterpret_cast<const double*>(column.data());
        bool first = true;
        for (std::int64_t i = 0; i < column.size(); ++i) {
            if (std::isnan(p[i])) {
                continue;
            }
            lo = first ? p[i] : std::min(lo, p[i]);
            hi = first ? p[i] : std::max(hi, p[i]);
            first = false;
        }
    }
    if (!std::isfinite(lo) || !std::isfinite(hi) || !std::isfinite(hi - lo)) {
        throw ValueError("histogram: the data span inf or more than the float64 range, "
                         "so equal-width bins do not exist; give a finite range or bin "
                         "edges");
    }
    if (lo == hi) {
        lo -= 0.5;
        hi += 0.5;
    }
    // The points of linspace(lo, hi, count + 1).
    std::vector<double> edges(static_cast<std::size_t>(count) + 1);
    linspace_fill(lo, hi, count + 1, true, edges.data());
    return edges;
}

NDArray histogram(std::span<const NDArray> columns, const std::vector<std::vector<double>>& edges,
                  const double* weights, bool density) {
    const std::size_t dims = columns.size();
    const std::int64_t n = columns.front().size();
    Shape shape;
    for (const auto& e : edges) {
        shape.push_back(static_cast<std::int64_t>(e.size()) - 1);
    }
    std::int64_t cells = shape_size(shape, "histogram");
    std::vector<double> counts(static_cast<std::size_t>(cells), 0.0);
    for (std::int64_t i = 0; i < n; ++i) {
        std::int64_t cell = 0;
        bool inside = true;
        for (std::size_t d = 0; d < dims; ++d) {
            double v = reinterpret_cast<const double*>(columns[d].data())[i];
            const auto& e = edges[d];
            if (std::isnan(v) || v < e.front() || v > e.back()) {
                inside = false;
                break;
            }
            // Bins are half-open [a, b) except the last, which includes its right edge.
            auto pos = std::upper_bound(e.begin(), e.end(), v) - e.begin() - 1;
            pos = std::min<std::int64_t>(pos, static_cast<std::int64_t>(e.size()) - 2);
            cell = cell * shape[d] + pos;
        }
        if (inside) {
            counts[static_cast<std::size_t>(cell)] += weights != nullptr ? weights[i] : 1.0;
        }
    }
    NDArray hist;
    if (density) {
        double total = std::accumulate(counts.begin(), counts.end(), 0.0);
        hist = NDArray::allocate(DType::Float64, shape);
        auto* o = reinterpret_cast<double*>(hist.data());
        Shape index(dims, 0);
        for (std::int64_t c = 0; c < cells; ++c) {
            double volume = 1;
            for (std::size_t d = 0; d < dims; ++d) {
                volume *= edges[d][static_cast<std::size_t>(index[d]) + 1] -
                          edges[d][static_cast<std::size_t>(index[d])];
            }
            o[c] = counts[static_cast<std::size_t>(c)] / (total * volume);
            for (std::size_t d = dims; d-- > 0;) {
                if (++index[d] < shape[d]) {
                    break;
                }
                index[d] = 0;
            }
        }
    } else if (weights != nullptr) {
        hist = NDArray::allocate(DType::Float64, shape);
        std::memcpy(hist.data(), counts.data(), counts.size() * sizeof(double));
    } else {
        hist = NDArray::allocate(DType::Int64, shape);
        auto* o = reinterpret_cast<std::int64_t*>(hist.data());
        for (std::int64_t c = 0; c < cells; ++c) {
            o[c] = static_cast<std::int64_t>(counts[static_cast<std::size_t>(c)]);
        }
    }
    return hist;
}

} // namespace pyst
