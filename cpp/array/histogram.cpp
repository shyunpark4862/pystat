// SPDX-License-Identifier: MIT
/**
 * @file
 * Counting: bincount and histograms.
 */

#include "array/histogram.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <numbers>
#include <numeric>
#include <string>

#include <arm_neon.h>

#include "array/cast.hpp"
#include "array/quantile.hpp"
#include "array/reduce.hpp"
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
    // Operands of the dtype and layout the loop reads are read in place.
    const NDArray idx =
        x.dtype() == DType::Int64 && x.c_contiguous() ? x : cast(x, DType::Int64, ignored);
    const auto* p = reinterpret_cast<const std::int64_t*>(idx.data());
    check_bins(p, idx.size(), bins, grow);
    const NDArray wf = weights->dtype() == DType::Float64 && weights->c_contiguous()
                           ? *weights
                           : cast(*weights, DType::Float64, ignored);
    const std::int64_t k = weights->ndim() == 2 ? weights->shape()[1] : 1;
    Shape shape = weights->ndim() == 2 ? Shape{bins, k} : Shape{bins};
    NDArray out = NDArray::allocate(DType::Float64, shape, true);
    auto* o = reinterpret_cast<double*>(out.data());
    const auto* q = reinterpret_cast<const double*>(wf.data());
    // A single pass in input order: the sums do not depend on any thread count.
    if (k == 1) {
        for (std::int64_t i = 0; i < idx.size(); ++i) {
            o[p[i]] += q[i];
        }
        return out;
    }
    for (std::int64_t i = 0; i < idx.size(); ++i) {
        for (std::int64_t c = 0; c < k; ++c) {
            o[p[i] * k + c] += q[i * k + c];
        }
    }
    return out;
}

namespace {

/**
 * The smallest and largest values of `p` that are not nan; false when every value is nan. A nan
 * fails both comparisons and so changes neither extreme; blocks run in parallel, and extremes
 * combine exactly.
 */
bool extremes(const double* p, std::int64_t n, double& lo, double& hi) {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    const std::int64_t blocks = (n + kBlockElements - 1) / kBlockElements;
    std::vector<double> lows(static_cast<std::size_t>(blocks), kInf);
    std::vector<double> highs(static_cast<std::size_t>(blocks), -kInf);
    parallel_blocks(n, kBlockElements, [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
        // Four running extremes of two lanes, so that the operations do not wait on each other;
        // the number-preferring minimum and maximum pass over nan.
        float64x2_t l[4], h[4];
        for (int k = 0; k < 4; ++k) {
            l[k] = vdupq_n_f64(kInf);
            h[k] = vdupq_n_f64(-kInf);
        }
        std::int64_t i = begin;
        for (; i + 8 <= end; i += 8) {
            for (int k = 0; k < 4; ++k) {
                const float64x2_t v = vld1q_f64(p + i + 2 * k);
                l[k] = vminnmq_f64(l[k], v);
                h[k] = vmaxnmq_f64(h[k], v);
            }
        }
        double lw = vminnmvq_f64(vminnmq_f64(vminnmq_f64(l[0], l[1]), vminnmq_f64(l[2], l[3])));
        double hg = vmaxnmvq_f64(vmaxnmq_f64(vmaxnmq_f64(h[0], h[1]), vmaxnmq_f64(h[2], h[3])));
        for (; i < end; ++i) {
            lw = p[i] < lw ? p[i] : lw;
            hg = p[i] > hg ? p[i] : hg;
        }
        lows[static_cast<std::size_t>(b)] = lw;
        highs[static_cast<std::size_t>(b)] = hg;
    });
    double l = kInf, h = -kInf;
    for (std::size_t b = 0; b < lows.size(); ++b) {
        l = std::min(l, lows[b]);
        h = std::max(h, highs[b]);
    }
    // Values of only infinities of one sign leave l > h only when there are none at all.
    bool any = l <= h;
    if (!any) {
        for (std::int64_t i = 0; i < n && !any; ++i) {
            any = !std::isnan(p[i]);
        }
        if (any) {
            l = h = l == kInf ? kInf : -kInf;
        }
    }
    if (any) {
        lo = l;
        hi = h;
    }
    return any;
}

/**
 * The bin of a value between the first and last of `bins` + 1 sorted edges: the last edge at or
 * below it, the last bin for the last edge. A guess from the position of the value between the
 * outer edges is corrected against the edges themselves, so the bin is that of a binary search
 * for any edges; edges whose spacing departs much from equal spacing are searched instead.
 */
class BinLocator {
public:
    BinLocator(const std::vector<double>& edges)
        : e_(edges.data()), bins_(static_cast<std::int64_t>(edges.size()) - 1) {
        const double lo = edges.front(), hi = edges.back();
        scale_ = static_cast<double>(bins_) / (hi - lo);
        lo_ = lo;
        equal_ = std::isfinite(scale_) && scale_ > 0;
        // Equal enough when every edge lies within a quarter bin of its equal-spacing place, so
        // a guess is at most one bin off.
        double deviation = 0;
        for (std::int64_t i = 0; equal_ && i <= bins_; ++i) {
            const double d = std::abs((e_[i] - lo) * scale_ - static_cast<double>(i));
            equal_ = d < 0.25;
            deviation = std::max(deviation, d);
        }
        // A position (v - lo) scale whose fraction lies more than `margin` from a whole number
        // is in the bin of its integer part: the edges lie within `deviation` of their places,
        // and the rounding of the position and of that deviation stays within the second term.
        const double eps = std::numeric_limits<double>::epsilon();
        margin_ =
            deviation +
            16 * eps * (std::max(std::abs(lo), std::abs(hi)) * scale_ + static_cast<double>(bins_));
        clear_ = equal_ && margin_ < 0.25;
    }

    /** Whether positions away from the edges give their bin without the edges (clear_bins). */
    bool clear() const { return clear_; }

    /**
     * The bins of the n values `v` into `at`, and true; or false when some value is outside the
     * edges, nan, or too near an edge for its position alone, and `at` is then incomplete.
     */
    bool clear_bins(const double* v, std::int64_t n, std::int64_t* at) const {
        const float64x2_t lo = vdupq_n_f64(lo_), scale = vdupq_n_f64(scale_);
        const float64x2_t low = vdupq_n_f64(margin_), high = vdupq_n_f64(1.0 - margin_);
        const float64x2_t top = vdupq_n_f64(static_cast<double>(bins_));
        uint64x2_t near = vdupq_n_u64(0);
        std::int64_t j = 0;
        for (; j + 2 <= n; j += 2) {
            const float64x2_t t = vmulq_f64(vsubq_f64(vld1q_f64(v + j), lo), scale);
            const float64x2_t g = vrndq_f64(t);
            const float64x2_t f = vsubq_f64(t, g);
            // Comparisons with nan fail, so nan is flagged by the range test.
            const uint64x2_t inside = vandq_u64(vcgeq_f64(t, vdupq_n_f64(0.0)), vcltq_f64(t, top));
            const uint64x2_t clear = vandq_u64(vcgtq_f64(f, low), vcltq_f64(f, high));
            near = vorrq_u64(near, vreinterpretq_u64_u32(
                                       vmvnq_u32(vreinterpretq_u32_u64(vandq_u64(inside, clear)))));
            vst1q_s64(at + j, vcvtq_s64_f64(g));
        }
        bool ok = (vgetq_lane_u64(near, 0) | vgetq_lane_u64(near, 1)) == 0;
        for (; j < n && ok; ++j) {
            const double t = (v[j] - lo_) * scale_;
            const double g = std::trunc(t);
            const double f = t - g;
            ok = t >= 0 && t < static_cast<double>(bins_) && f > margin_ && f < 1.0 - margin_;
            // Converted only when in range, which nan and the infinities are not.
            at[j] = ok ? static_cast<std::int64_t>(g) : 0;
        }
        return ok;
    }

    std::int64_t operator()(double v) const {
        if (!equal_) {
            const auto pos = std::upper_bound(e_, e_ + bins_ + 1, v) - e_ - 1;
            return std::min<std::int64_t>(pos, bins_ - 1);
        }
        auto g = static_cast<std::int64_t>((v - lo_) * scale_);
        g = std::clamp<std::int64_t>(g, 0, bins_ - 1);
        g -= static_cast<std::int64_t>(g > 0 && v < e_[g]);
        g += static_cast<std::int64_t>(g < bins_ - 1 && v >= e_[g + 1]);
        return g;
    }

private:
    const double* e_;
    std::int64_t bins_;
    double lo_ = 0, scale_ = 0, margin_ = 1;
    bool equal_ = false, clear_ = false;
};

/** Values per part, at least, of a count split over threads. */
constexpr std::int64_t kSplitCount = std::int64_t{1} << 14;

/**
 * Unweighted counts of the n values `p` in the bins of `edges`. Large inputs count into one
 * histogram per part in parallel and add them; the counts are exact integers, so the parts may
 * follow the thread count.
 */
void count_bins(const double* p, std::int64_t n, const std::vector<double>& edges,
                std::vector<double>& counts) {
    const BinLocator bin(edges);
    const double first = edges.front(), last = edges.back();
    const auto bins = static_cast<std::int64_t>(counts.size());
    // Each part counts into bins + 1 slots, the last for values outside the edges and nan, in
    // batches: the bins of a batch first, without branches, then the increments.
    auto count = [&, bin](std::int64_t begin, std::int64_t end, std::int64_t* h) {
        constexpr std::int64_t kBatch = 256;
        std::array<std::int64_t, kBatch> at;
        // Alternate elements count into a second histogram when it is short beside the values,
        // so that increments of one bin do not wait on each other.
        const bool twice = 16 * (bins + 1) <= end - begin;
        std::vector<std::int64_t> second(twice ? static_cast<std::size_t>(bins + 1) : 0, 0);
        std::int64_t* h2 = twice ? second.data() : h;
        for (std::int64_t i = begin; i < end; i += kBatch) {
            const std::int64_t m = std::min(kBatch, end - i);
            // Most batches are placed by position alone; the others value by value.
            if (!bin.clear() || !bin.clear_bins(p + i, m, at.data())) {
                for (std::int64_t j = 0; j < m; ++j) {
                    const double v = p[i + j];
                    const bool inside = v >= first && v <= last; // false for nan
                    at[static_cast<std::size_t>(j)] = inside ? bin(inside ? v : first) : bins;
                }
            }
            std::int64_t j = 0;
            for (; j + 2 <= m; j += 2) {
                ++h[at[static_cast<std::size_t>(j)]];
                ++h2[at[static_cast<std::size_t>(j + 1)]];
            }
            for (; j < m; ++j) {
                ++h[at[static_cast<std::size_t>(j)]];
            }
        }
        if (twice) {
            for (std::int64_t b = 0; b <= bins; ++b) {
                h[b] += second[static_cast<std::size_t>(b)];
            }
        }
    };
    // Slots of a part's counts, a whole number of cache lines apart.
    const std::int64_t stride = (bins + 1 + 15) / 16 * 16;
    const std::int64_t parts = std::min<std::int64_t>(independent_blocks(1), n / kSplitCount);
    std::vector<std::int64_t> total(static_cast<std::size_t>(stride), 0);
    if (parts < 2 || bins * 16 > n / std::max<std::int64_t>(parts, 1)) {
        count(0, n, total.data());
    } else {
        std::vector<std::int64_t> partial(static_cast<std::size_t>(parts * stride), 0);
        parallel_for(parts, [&](std::int64_t part) {
            count(n * part / parts, n * (part + 1) / parts, partial.data() + part * stride);
        });
        for (std::int64_t part = 0; part < parts; ++part) {
            for (std::int64_t b = 0; b < bins; ++b) {
                total[static_cast<std::size_t>(b)] +=
                    partial[static_cast<std::size_t>(part * stride + b)];
            }
        }
    }
    for (std::int64_t b = 0; b < bins; ++b) {
        counts[static_cast<std::size_t>(b)] =
            static_cast<double>(total[static_cast<std::size_t>(b)]);
    }
}

/**
 * The outer edges of equal-width bins: `range`, or the extremes of `column`; a span of one value
 * is widened by 0.5 on each side.
 */
void outer_edges(const NDArray& column, const double* range, double& lo, double& hi) {
    lo = 0;
    hi = 0;
    if (range != nullptr) {
        lo = range[0];
        hi = range[1];
    } else {
        extremes(reinterpret_cast<const double*>(column.data()), column.size(), lo, hi);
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
}

/** The points of linspace(lo, hi, count + 1). */
std::vector<double> equal_edges(double lo, double hi, std::int64_t count) {
    std::vector<double> edges(static_cast<std::size_t>(count) + 1);
    linspace_fill(lo, hi, count + 1, true, edges.data());
    return edges;
}

/** The bin width of `rule` for the n values `s` (not nan, n > 0). */
double rule_width(BinRule rule, const NDArray& values) {
    const auto n = static_cast<double>(values.size());
    switch (rule) {
    case BinRule::Sturges: {
        double lo = 0, hi = 0;
        extremes(reinterpret_cast<const double*>(values.data()), values.size(), lo, hi);
        return (hi - lo) / (std::log2(n) + 1.0);
    }
    case BinRule::Scott: {
        ReduceOptions o;
        NDArray sd = reduce(Reduce::Std, values, o, "histogram");
        return std::pow(24.0 * std::sqrt(std::numbers::pi) / n, 1.0 / 3.0) *
               *reinterpret_cast<const double*>(sd.data());
    }
    case BinRule::FreedmanDiaconis:
        break;
    }
    const double ps[2] = {0.25, 0.75};
    const int all[1] = {0};
    Shape two;
    two.push_back(2);
    NDArray q = quantile(values, ps, two, all, 7, nullptr, false, NanPolicy::Propagate, nullptr,
                         "histogram");
    const double* qp = reinterpret_cast<const double*>(q.data());
    return 2.0 * (qp[1] - qp[0]) * std::pow(n, -1.0 / 3.0);
}

} // namespace

std::vector<double> histogram_edges(const NDArray& column, std::int64_t count,
                                    const double* range) {
    double lo, hi;
    outer_edges(column, range, lo, hi);
    return equal_edges(lo, hi, count);
}

std::vector<double> histogram_rule_edges(const NDArray& column, BinRule rule, const double* range) {
    double lo, hi;
    outer_edges(column, range, lo, hi);
    // The sample the rule sees: the values that are not nan, and inside range when it is given.
    const double* p = reinterpret_cast<const double*>(column.data());
    const std::int64_t n = column.size();
    const double low = range == nullptr ? -std::numeric_limits<double>::infinity() : range[0];
    const double high = range == nullptr ? std::numeric_limits<double>::infinity() : range[1];
    // Whether every value belongs to the sample (a nan fails both comparisons), checked in
    // parallel blocks; the column itself is the sample then.
    const std::int64_t blocks = (n + kBlockElements - 1) / kBlockElements;
    std::vector<char> outside(static_cast<std::size_t>(blocks), 0);
    parallel_blocks(n, kBlockElements, [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
        bool all = true;
        for (std::int64_t i = begin; i < end; ++i) {
            all &= p[i] >= low && p[i] <= high;
        }
        outside[static_cast<std::size_t>(b)] = all ? 0 : 1;
    });
    NDArray sample = column;
    if (std::find(outside.begin(), outside.end(), 1) != outside.end()) {
        NDArray kept = NDArray::allocate(DType::Float64, {n});
        auto* q = reinterpret_cast<double*>(kept.data());
        std::int64_t m = 0;
        for (std::int64_t i = 0; i < n; ++i) {
            q[m] = p[i];
            m += p[i] >= low && p[i] <= high ? 1 : 0;
        }
        sample = kept.with_geometry(kept.offset(), Shape{m}, kept.strides());
    }
    std::int64_t count = 1;
    double width = sample.size() == 0 ? 0.0 : rule_width(rule, sample);
    // A width of zero (all values equal, or a zero spread) leaves one bin.
    if (width > 0) {
        double bins = std::ceil((hi - lo) / width);
        if (!(bins <= 0x1p53)) {
            throw ValueError("histogram: the bin rule gives too many bins for the data span; "
                             "pass a bin count or bin edges instead");
        }
        count = std::max<std::int64_t>(1, static_cast<std::int64_t>(bins));
    }
    std::vector<double> edges = equal_edges(lo, hi, count);
    if (std::adjacent_find(edges.begin(), edges.end(), std::greater_equal<double>()) !=
        edges.end()) {
        throw ValueError("histogram: the bin rule gives " + std::to_string(count) +
                         " bins, more than the data span can separate in float64; pass a bin "
                         "count or bin edges instead");
    }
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
    if (dims == 1 && weights == nullptr) {
        count_bins(reinterpret_cast<const double*>(columns.front().data()), n, edges.front(),
                   counts);
    } else {
        std::vector<BinLocator> locate(edges.begin(), edges.end());
        // Weighted sums run in input order on one thread, so they do not depend on threads.
        for (std::int64_t i = 0; i < n; ++i) {
            std::int64_t cell = 0;
            bool inside = true;
            for (std::size_t d = 0; d < dims; ++d) {
                const double v = reinterpret_cast<const double*>(columns[d].data())[i];
                // Also false for nan.
                if (!(v >= edges[d].front() && v <= edges[d].back())) {
                    inside = false;
                    break;
                }
                cell = cell * shape[d] + locate[d](v);
            }
            if (inside) {
                counts[static_cast<std::size_t>(cell)] += weights != nullptr ? weights[i] : 1.0;
            }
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
