// SPDX-License-Identifier: MIT
/**
 * @file
 * Loops of the batched kernels over contiguous float64 runs, with the domain count fused in.
 * Included by the kernel files only, so that the scalar kernel of each loop can be inlined.
 */

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <utility>

#include "special/domains.hpp"
#include "special/special.hpp"

namespace pyst::special::detail {

/**
 * y[i] = f(x[0][i], ..., x[N - 1][i]) for i < n, counting the elements outside `domain` (an array
 * of boxes or a BoxIndex). The arguments of an element are read before its result is written, so
 * y may alias an argument.
 */
template <std::size_t N, class Domain, class F>
inline void batch(const Domain& domain, F f, const std::array<const double*, N>& x, double* y,
                  std::int64_t n, DomainCount& count) {
    std::int64_t outside = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        std::array<double, N> a;
        for (std::size_t k = 0; k < N; ++k) {
            a[k] = x[k][i];
        }
        double v = std::apply(f, a);
        y[i] = v;
        outside += counts_outside(domain, a, v) ? 1 : 0;
    }
    count.outside += outside;
}

/**
 * batch for a float32 kernel of one argument: y[i] = f(x[i]) with the count of the elements
 * outside `Domain` fused in, f and the count free of branches and calls so that the loop
 * vectorizes. Where `rare(x)` holds (arguments outside the part of the line that f covers), the
 * element is evaluated again by `fallback`, in a second loop over the block that branches only
 * where such elements occur. The results of a block go through a buffer of their own, which no
 * argument aliases, so y may alias x.
 */
template <const auto& Domain, class F, class Rare, class Fallback>
inline void batch_float(F f, Rare rare, Fallback fallback, const float* x, float* y, std::int64_t n,
                        DomainCount& count) {
    static constexpr auto& domain = kFloatDomain<Domain>;
    constexpr std::int64_t kBlock = 256;
    std::array<float, kBlock> v;
    std::int64_t outside = 0;
    for (std::int64_t start = 0; start < n; start += kBlock) {
        const std::int64_t m = std::min(kBlock, n - start);
        const float* xs = x + start;
        int block_outside = 0;
        int block_rare = 0;
        for (std::int64_t i = 0; i < m; ++i) {
            float r = f(xs[i]);
            v[static_cast<std::size_t>(i)] = r;
            block_outside += counts_outside_float(domain, xs[i], r);
            block_rare += static_cast<int>(rare(xs[i]));
        }
        if (block_rare != 0) {
            for (std::int64_t i = 0; i < m; ++i) {
                if (rare(xs[i])) {
                    float& r = v[static_cast<std::size_t>(i)];
                    block_outside -= counts_outside_float(domain, xs[i], r);
                    r = fallback(xs[i]);
                    block_outside += counts_outside_float(domain, xs[i], r);
                }
            }
        }
        outside += block_outside;
        std::copy_n(v.data(), m, y + start);
    }
    count.outside += outside;
}

/** batch_float for a kernel that covers the whole line. */
template <const auto& Domain, class F>
inline void batch_float(F f, const float* x, float* y, std::int64_t n, DomainCount& count) {
    batch_float<Domain>(f, [](float) { return false; }, [](float a) { return a; }, x, y, n, count);
}

/**
 * batch for a kernel whose branches depend on the argument: `group(x...)`, cheap and free of
 * branches, returns the branch of an element (0 to G - 1), the elements are sorted by it, and f
 * runs over each group in a loop of its own. The branches inside f are then predicted, and
 * consecutive elements overlap instead of waiting for a mispredicted branch: with random
 * arguments that costs about the whole latency of the kernel per element. Results do not depend
 * on the grouping.
 */
template <std::size_t G, std::size_t N, class Domain, class Group, class F>
inline void batch_grouped(const Domain& domain, Group group, F f,
                          const std::array<const double*, N>& x, double* y, std::int64_t n,
                          DomainCount& count) {
    constexpr std::int64_t kBlock = 256;
    std::array<std::uint16_t, kBlock> order;
    std::array<std::uint8_t, kBlock> which;
    std::int64_t outside = 0;
    for (std::int64_t start = 0; start < n; start += kBlock) {
        const std::int64_t m = std::min(kBlock, n - start);
        std::array<std::int64_t, G + 1> first{};
        for (std::int64_t i = 0; i < m; ++i) {
            std::array<double, N> a;
            for (std::size_t k = 0; k < N; ++k) {
                a[k] = x[k][start + i];
            }
            auto g = static_cast<std::uint8_t>(std::apply(group, a));
            which[static_cast<std::size_t>(i)] = g;
            ++first[g + 1];
        }
        for (std::size_t g = 1; g <= G; ++g) {
            first[g] += first[g - 1];
        }
        std::array<std::int64_t, G> next{};
        for (std::size_t g = 0; g < G; ++g) {
            next[g] = first[g];
        }
        for (std::int64_t i = 0; i < m; ++i) {
            order[static_cast<std::size_t>(next[which[static_cast<std::size_t>(i)]]++)] =
                static_cast<std::uint16_t>(i);
        }
        for (std::int64_t j = 0; j < m; ++j) {
            const std::int64_t i = start + order[static_cast<std::size_t>(j)];
            std::array<double, N> a;
            for (std::size_t k = 0; k < N; ++k) {
                a[k] = x[k][i];
            }
            double v = std::apply(f, a);
            y[i] = v;
            outside += counts_outside(domain, a, v) ? 1 : 0;
        }
    }
    count.outside += outside;
}

/**
 * batch in two passes over blocks of B elements: `plan(x...)` forms a state for every element of
 * a block, then `finish(args, state)` turns each state into the result. The long dependency
 * chains of the two passes overlap across the elements of a block, and a library call in finish
 * (which clobbers most vector registers) does not reload the constants of plan's polynomials for
 * every element. The arguments of an element are read again before its result is written, so y
 * may alias an argument.
 */
template <std::size_t B, std::size_t N, class Domain, class Plan, class Finish>
inline void batch_two_pass(const Domain& domain, Plan plan, Finish finish,
                           const std::array<const double*, N>& x, double* y, std::int64_t n,
                           DomainCount& count) {
    constexpr auto kBlock = static_cast<std::int64_t>(B);
    auto load = [&](std::int64_t i) {
        std::array<double, N> a;
        for (std::size_t k = 0; k < N; ++k) {
            a[k] = x[k][i];
        }
        return a;
    };
    std::array<decltype(std::apply(plan, std::array<double, N>{})), B> state;
    std::int64_t outside = 0;
    for (std::int64_t start = 0; start < n; start += kBlock) {
        const std::int64_t m = std::min(kBlock, n - start);
        for (std::int64_t i = 0; i < m; ++i) {
            state[static_cast<std::size_t>(i)] = std::apply(plan, load(start + i));
        }
        for (std::int64_t i = 0; i < m; ++i) {
            std::array<double, N> a = load(start + i);
            double v = finish(a, state[static_cast<std::size_t>(i)]);
            y[start + i] = v;
            outside += counts_outside(domain, a, v) ? 1 : 0;
        }
    }
    count.outside += outside;
}

/**
 * batch for a kernel of K results: `f(x...)` returns all of them, y[k] receives result k, and an
 * element counts once when any result k lies outside domains[k] (results beyond the domains given
 * are not counted).
 */
template <std::size_t K, std::size_t N, class... Domains, class F>
inline void batch_multi(const std::tuple<const Domains&...>& domains, F f,
                        const std::array<const double*, N>& x, const std::array<double*, K>& y,
                        std::int64_t n, DomainCount& count) {
    static_assert(sizeof...(Domains) <= K);
    std::int64_t outside = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        std::array<double, N> a;
        for (std::size_t k = 0; k < N; ++k) {
            a[k] = x[k][i];
        }
        std::array<double, K> v = std::apply(f, a);
        for (std::size_t k = 0; k < K; ++k) {
            y[k][i] = v[k];
        }
        bool out = [&]<std::size_t... I>(std::index_sequence<I...>) {
            return (counts_outside(std::get<I>(domains), a, v[I]) || ...);
        }(std::index_sequence_for<Domains...>{});
        outside += out ? 1 : 0;
    }
    count.outside += outside;
}

/** The same for a complex kernel; the domain holds boxes over (real part, imaginary part). */
template <std::size_t M, class F>
inline void batch_complex(const std::array<Box<2>, M>& domain, F f, const Complex* z, Complex* w,
                          std::int64_t n, DomainCount& count) {
    std::int64_t outside = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        Complex a = z[i];
        Complex v = f(a);
        w[i] = v;
        // A nan in either part marks the outside of the mathematical domain.
        double result = std::isnan(v.real()) ? v.real() : v.imag();
        outside += counts_outside(domain, {a.real(), a.imag()}, result) ? 1 : 0;
    }
    count.outside += outside;
}

} // namespace pyst::special::detail
