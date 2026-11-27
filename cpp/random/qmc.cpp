// SPDX-License-Identifier: MIT
/**
 * @file
 * Halton points, Latin hypercube samples and L2 discrepancies.
 */

#include "random/qmc.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "random/sample.hpp"

namespace pyst::random {

namespace {

/** The first `count` primes. */
std::vector<std::uint64_t> primes(std::int64_t count) {
    std::vector<std::uint64_t> out;
    std::size_t limit = 16;
    while (true) {
        std::vector<bool> composite(limit + 1, false);
        out.clear();
        for (std::size_t p = 2; p <= limit && static_cast<std::int64_t>(out.size()) < count; ++p) {
            if (composite[p]) {
                continue;
            }
            out.push_back(p);
            for (std::size_t q = p * p; q <= limit; q += p) {
                composite[q] = true;
            }
        }
        if (static_cast<std::int64_t>(out.size()) == count) {
            return out;
        }
        limit *= 2;
    }
}

/** The largest double below one. */
constexpr double kBelowOne = 1.0 - 0x1.0p-53;

/** Neumaier's compensated sum of `v` in index order. */
double compensated_sum(const std::vector<double>& v) {
    double sum = 0;
    double carry = 0;
    for (double x : v) {
        double t = sum + x;
        carry += std::fabs(sum) >= std::fabs(x) ? (sum - t) + x : (x - t) + sum;
        sum = t;
    }
    return sum + carry;
}

/** The correctly rounded value of r / p for 0 <= r < p < 2^74. */
double ratio(unsigned __int128 r, unsigned __int128 p) {
    if (r == 0) {
        return 0.0;
    }
    int shift = 0;
    while (2 * r < p) {
        r *= 2;
        ++shift;
    }
    // Now r / p is in [1/2, 1): 53 quotient bits, rounded to nearest even by the remainder.
    unsigned __int128 scaled = r << 53U;
    unsigned __int128 m = scaled / p;
    unsigned __int128 rest = scaled - m * p;
    if (2 * rest > p || (2 * rest == p && (m & 1U) != 0)) {
        ++m;
    }
    return std::ldexp(static_cast<double>(m), -53 - shift);
}

/** Rows handled by one parallel task of the discrepancy's double sum. */
constexpr std::int64_t kRowsPerTask = 16;

} // namespace

void halton(std::int64_t n, std::int64_t dim, std::int64_t start, const Draws* draws, double* out) {
    using U128 = unsigned __int128;
    std::vector<std::uint64_t> base = primes(dim);
    // Digit positions per dimension: the smallest J with b^J >= 2^53.
    std::vector<std::vector<U128>> power(static_cast<std::size_t>(dim));
    std::vector<std::vector<std::uint32_t>> perm(static_cast<std::size_t>(dim));
    std::uint64_t element = 0;
    for (std::int64_t d = 0; d < dim; ++d) {
        auto ud = static_cast<std::size_t>(d);
        std::uint64_t b = base[ud];
        std::vector<U128>& pw = power[ud];
        pw.push_back(1);
        while (pw.back() < (U128{1} << 53U)) {
            pw.push_back(pw.back() * b);
        }
        std::size_t digits = pw.size() - 1;
        if (draws != nullptr) {
            perm[ud].resize(digits * b);
            std::vector<std::int64_t> order(b);
            for (std::size_t j = 0; j < digits; ++j) {
                random_order(*draws, element, static_cast<std::int64_t>(b), order.data());
                element += b;
                for (std::size_t v = 0; v < b; ++v) {
                    perm[ud][j * b + v] = static_cast<std::uint32_t>(order[v]);
                }
            }
        }
    }
    for_blocks(n * dim, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t e = begin; e < end; ++e) {
            std::int64_t i = e / dim;
            auto ud = static_cast<std::size_t>(e % dim);
            std::uint64_t b = base[ud];
            const std::vector<U128>& pw = power[ud];
            std::size_t digits = pw.size() - 1;
            auto k = static_cast<std::uint64_t>(start + i);
            U128 r = 0;
            for (std::size_t j = 0; j < digits; ++j) {
                std::uint64_t a = k % b;
                k /= b;
                std::uint64_t digit = draws != nullptr ? perm[ud][j * b + a] : a;
                r += static_cast<U128>(digit) * pw[digits - 1 - j];
                if (k == 0 && draws == nullptr) {
                    break;
                }
            }
            double x = pw[digits] < (U128{1} << 74U)
                           ? ratio(r, pw[digits])
                           : static_cast<double>(r) / static_cast<double>(pw[digits]);
            out[e] = std::min(x, kBelowOne);
        }
    });
}

void latin_hypercube(std::int64_t n, std::int64_t dim, bool centered, const Draws& draws,
                     double* out) {
    Draws offsets = draws;
    offsets.stream = 1;
    std::vector<std::int64_t> order(static_cast<std::size_t>(n));
    for (std::int64_t d = 0; d < dim; ++d) {
        auto first = static_cast<std::uint64_t>(d * n);
        random_order(draws, first, n, order.data());
        for_blocks(n, [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                double u = centered
                               ? 0.5
                               : unit_double(offsets.first(first + static_cast<std::uint64_t>(i)));
                double x = (static_cast<double>(order[static_cast<std::size_t>(i)]) + u) /
                           static_cast<double>(n);
                out[i * dim + d] = std::min(x, kBelowOne);
            }
        });
    }
}

double discrepancy(const double* x, std::int64_t n, std::int64_t dim, Discrepancy method) {
    auto ud = static_cast<double>(dim);
    auto dn = static_cast<double>(n);
    // Single sum over points and the constant term.
    std::vector<double> single(static_cast<std::size_t>(n), 0.0);
    double constant = 0;
    double single_weight = 0;
    switch (method) {
    case Discrepancy::Centered:
        constant = std::pow(13.0 / 12.0, ud);
        single_weight = -2.0 / dn;
        break;
    case Discrepancy::WrapAround:
        constant = -std::pow(4.0 / 3.0, ud);
        break;
    case Discrepancy::Mixture:
        constant = std::pow(19.0 / 12.0, ud);
        single_weight = -2.0 / dn;
        break;
    case Discrepancy::L2Star:
        constant = std::pow(3.0, -ud);
        single_weight = -std::pow(2.0, 1.0 - ud) / dn;
        break;
    }
    if (single_weight != 0) {
        for (std::int64_t i = 0; i < n; ++i) {
            double prod = 1;
            for (std::int64_t k = 0; k < dim; ++k) {
                double v = x[i * dim + k];
                double a = std::fabs(v - 0.5);
                switch (method) {
                case Discrepancy::Centered:
                    prod *= 1.0 + 0.5 * a - 0.5 * a * a;
                    break;
                case Discrepancy::Mixture:
                    prod *= 5.0 / 3.0 - 0.25 * a - 0.25 * a * a;
                    break;
                default:
                    prod *= 1.0 - v * v;
                    break;
                }
            }
            single[static_cast<std::size_t>(i)] = prod;
        }
    }
    auto pair = [&](std::int64_t i, std::int64_t j) {
        double prod = 1;
        for (std::int64_t k = 0; k < dim; ++k) {
            double xi = x[i * dim + k];
            double xj = x[j * dim + k];
            double delta = std::fabs(xi - xj);
            switch (method) {
            case Discrepancy::Centered:
                prod *= 1.0 + 0.5 * std::fabs(xi - 0.5) + 0.5 * std::fabs(xj - 0.5) - 0.5 * delta;
                break;
            case Discrepancy::WrapAround:
                prod *= 1.5 - delta * (1.0 - delta);
                break;
            case Discrepancy::Mixture:
                prod *= 15.0 / 8.0 - 0.25 * std::fabs(xi - 0.5) - 0.25 * std::fabs(xj - 0.5) -
                        0.75 * delta + 0.5 * delta * delta;
                break;
            case Discrepancy::L2Star:
                prod *= 1.0 - std::max(xi, xj);
                break;
            }
        }
        return prod;
    };
    // Row i holds f(i, i) + 2 * sum over j > i; rows are summed compensated, then in row order.
    std::vector<double> rows(static_cast<std::size_t>(n), 0.0);
    parallel_for((n + kRowsPerTask - 1) / kRowsPerTask, [&](std::int64_t t) {
        std::vector<double> terms;
        std::int64_t last = std::min(n, (t + 1) * kRowsPerTask);
        for (std::int64_t i = t * kRowsPerTask; i < last; ++i) {
            terms.assign(1, pair(i, i));
            for (std::int64_t j = i + 1; j < n; ++j) {
                terms.push_back(2.0 * pair(i, j));
            }
            rows[static_cast<std::size_t>(i)] = compensated_sum(terms);
        }
    });
    double squared =
        constant + single_weight * compensated_sum(single) + compensated_sum(rows) / (dn * dn);
    return std::sqrt(std::max(0.0, squared));
}

} // namespace pyst::random
