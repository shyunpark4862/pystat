// SPDX-License-Identifier: MIT
/**
 * @file
 * Halton points, Latin hypercube samples and L2 discrepancies.
 */

#include "random/qmc.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#include "random/sample.hpp"

namespace pyst::random {

namespace {

#include "random/sobol_table.inc"

/** The 64 direction numbers of every dimension below `dim`, as 64-bit fractions. */
std::vector<std::array<std::uint64_t, 64>> sobol_directions(std::int64_t dim) {
    std::vector<std::array<std::uint64_t, 64>> v(static_cast<std::size_t>(dim));
    for (std::size_t k = 0; k < 64; ++k) {
        v[0][k] = std::uint64_t{1} << (63 - k);
    }
    std::size_t offset = 0;
    for (std::size_t d = 1; d < static_cast<std::size_t>(dim); ++d) {
        std::uint32_t poly = kSobolPolynomials[d - 1];
        std::size_t s = poly >> 20U;
        std::uint32_t a = poly & ((1U << 20U) - 1);
        std::array<std::uint64_t, 64>& w = v[d];
        for (std::size_t k = 0; k < s && k < 64; ++k) {
            w[k] = static_cast<std::uint64_t>(kSobolInitial[offset + k]) << (63 - k);
        }
        offset += s;
        for (std::size_t k = s; k < 64; ++k) {
            std::uint64_t x = w[k - s] ^ (w[k - s] >> s);
            for (std::size_t j = 1; j < s; ++j) {
                if (((a >> (s - 1 - j)) & 1U) != 0) {
                    x ^= w[k - j];
                }
            }
            w[k] = x;
        }
    }
    return v;
}

/** Rounds of the nested scrambling hash. */
constexpr std::size_t kScrambleRounds = 4;

/**
 * Nested (Owen-type) scrambling of a 64-bit fraction: in bit-reversed order, adding a constant
 * and `x ^= x * m` with m even change each bit by a function of the bits below it only, which in
 * the original order is a flip decided by the more significant bits: the structure of a nested
 * scramble. The constants are random per dimension.
 */
std::uint64_t scramble(std::uint64_t x, const std::array<std::uint64_t, 2 * kScrambleRounds>& s) {
    x = __builtin_bitreverse64(x);
    for (std::size_t r = 0; r < kScrambleRounds; ++r) {
        x += s[2 * r];
        x ^= x * (s[2 * r + 1] & ~std::uint64_t{1});
    }
    return __builtin_bitreverse64(x);
}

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

std::int64_t sobol_max_dim() {
    return static_cast<std::int64_t>(kSobolTableDimensions);
}

void sobol(std::int64_t n, std::int64_t dim, std::int64_t start, const Draws* draws, double* out) {
    std::vector<std::array<std::uint64_t, 64>> v = sobol_directions(dim);
    std::vector<std::array<std::uint64_t, 2 * kScrambleRounds>> seeds(
        static_cast<std::size_t>(dim));
    if (draws != nullptr) {
        for (std::int64_t d = 0; d < dim; ++d) {
            auto ud = static_cast<std::uint64_t>(d);
            ElementWords words(*draws, ud, draws->first(ud));
            for (std::uint64_t& w : seeds[static_cast<std::size_t>(d)]) {
                w = words.next();
            }
        }
    }
    // Points in blocks: the first point of a block directly from the Gray code of its index,
    // the others by one direction number each (Antonov and Saleev).
    for_blocks(n * dim, [&](std::int64_t begin, std::int64_t end) {
        std::int64_t first = begin / dim;
        std::int64_t last = (end + dim - 1) / dim;
        for (std::int64_t d = 0; d < dim; ++d) {
            const std::array<std::uint64_t, 64>& w = v[static_cast<std::size_t>(d)];
            auto k = static_cast<std::uint64_t>(start + first);
            std::uint64_t gray = k ^ (k >> 1U);
            std::uint64_t x = 0;
            for (std::size_t bit = 0; gray != 0; ++bit, gray >>= 1U) {
                if ((gray & 1U) != 0) {
                    x ^= w[bit];
                }
            }
            for (std::int64_t i = first; i < last; ++i) {
                std::int64_t e = i * dim + d;
                if (e >= begin && e < end) {
                    std::uint64_t y =
                        draws != nullptr ? scramble(x, seeds[static_cast<std::size_t>(d)]) : x;
                    out[e] = unit_double(y);
                }
                auto next = static_cast<std::uint64_t>(start + i + 1);
                x ^= w[static_cast<std::size_t>(__builtin_ctzll(next))];
            }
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
