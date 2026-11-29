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
 * batch for a kernel of one argument whose work runs around one call of a library function g
 * (such as std::exp): pre(x) returns the argument of g and a state, post(x, state, g(argument))
 * the result. A block of elements runs through pre first and through g and post afterwards:
 * the call clobbers most vector registers, so interleaved with pre it would reload every
 * constant of pre's polynomials for each element.
 */
template <class Domain, class Pre, class G, class Post>
inline void batch_around(const Domain& domain, Pre pre, G g, Post post, const double* x, double* y,
                         std::int64_t n, DomainCount& count) {
    constexpr std::int64_t kBlock = 64;
    using State = decltype(pre(0.0).second);
    std::array<double, kBlock> arg;
    std::array<State, kBlock> state;
    std::int64_t outside = 0;
    for (std::int64_t start = 0; start < n; start += kBlock) {
        const std::int64_t m = std::min(kBlock, n - start);
        for (std::int64_t i = 0; i < m; ++i) {
            auto [a, s] = pre(x[start + i]);
            arg[static_cast<std::size_t>(i)] = a;
            state[static_cast<std::size_t>(i)] = s;
        }
        for (std::int64_t i = 0; i < m; ++i) {
            double xi = x[start + i];
            auto k = static_cast<std::size_t>(i);
            double v = post(xi, state[k], g(arg[k]));
            y[start + i] = v;
            outside += counts_outside(domain, std::array<double, 1>{xi}, v) ? 1 : 0;
        }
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
