// SPDX-License-Identifier: MIT
/**
 * @file
 * Halton and Sobol points, Latin hypercube samples and L2 discrepancies.
 */

#include "random/qmc.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <vector>

#include "array/iterate.hpp"
#include "base/thread_pool.hpp"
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
 * Nested (Owen-type) scrambling of a 64-bit fraction given in bit-reversed order (`r`, the bits
 * of x reversed): adding a constant and `r ^= r * m` with m even change each bit by a function
 * of the bits below it only, which in the original order is a flip decided by the more
 * significant bits: the structure of a nested scramble. The constants are random per dimension;
 * `s` holds them, the multipliers made even. Returns the scrambled x in the original order.
 */
inline std::uint64_t scramble_reversed(std::uint64_t r,
                                       const std::array<std::uint64_t, 2 * kScrambleRounds>& s) {
    for (std::size_t k = 0; k < kScrambleRounds; ++k) {
        r += s[2 * k];
        r ^= r * s[2 * k + 1];
    }
    return __builtin_bitreverse64(r);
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

/** The correctly rounded value of r / p for 0 <= r < p < 2^126. */
double ratio(unsigned __int128 r, unsigned __int128 p) {
    using U128 = unsigned __int128;
    if (r == 0) {
        return 0.0;
    }
    int shift = 0;
    while (2 * r < p) {
        r *= 2;
        ++shift;
    }
    // Now r / p is in [1/2, 1): 53 quotient bits, rounded to nearest even by the remainder. Below
    // 2^75, r 2^53 fits 128 bits and one division gives them; above, long division bit by bit
    // keeps the remainder below p.
    U128 m = 0;
    U128 rest = 0;
    if (p < (U128{1} << 75U)) {
        U128 scaled = r << 53U;
        m = scaled / p;
        rest = scaled - m * p;
    } else {
        rest = r;
        for (int bit = 0; bit < 53; ++bit) {
            rest <<= 1U;
            m <<= 1U;
            if (rest >= p) {
                rest -= p;
                m |= 1U;
            }
        }
    }
    if (2 * rest > p || (2 * rest == p && (m & 1U) != 0)) {
        ++m;
    }
    return std::ldexp(static_cast<double>(m), -53 - shift);
}

/**
 * The correctly rounded value of r / p for 0 < r < p < 2^74, as ratio(r, p), from an
 * approximate quotient corrected by the exact remainder: with the candidate M 2^e
 * (2^52 <= M < 2^53), D = r 2^-e - M p is exact in 128 bits (|D| is a few p, M p < 2^127), and
 * M moves to the nearest multiple, ties to even. `inverse` is 1 / p rounded; the quotient
 * r · inverse from r split into two doubles is within a few units of the last place. A
 * candidate that would leave its binade, or a quotient below 2^-74, takes the exact division.
 */
double ratio_fast(unsigned __int128 r, unsigned __int128 p, double inverse) {
    using I128 = __int128;
    double rd = static_cast<double>(static_cast<std::uint64_t>(r >> 64U)) * 0x1.0p64 +
                static_cast<double>(static_cast<std::uint64_t>(r));
    auto bits = std::bit_cast<std::uint64_t>(rd * inverse);
    auto biased = static_cast<int>(bits >> 52U);
    // q = M 2^e with e = biased - 1075; 53 <= -e <= 126 keeps r 2^-e below 2^128.
    int shift = 1075 - biased;
    if (shift < 53 || shift > 126) {
        return ratio(r, p);
    }
    std::uint64_t m = (bits & ((std::uint64_t{1} << 52U) - 1)) | (std::uint64_t{1} << 52U);
    I128 d = static_cast<I128>(r << static_cast<unsigned>(shift)) - static_cast<I128>(m * p);
    auto ip = static_cast<I128>(p);
    for (int step = 0; step < 4; ++step) {
        if (2 * d > ip || (2 * d == ip && (m & 1U) != 0)) {
            ++m;
            d -= ip;
        } else if (2 * d < -ip || (2 * d == -ip && (m & 1U) != 0)) {
            --m;
            d += ip;
        } else {
            if (m < (std::uint64_t{1} << 52U) || m >= (std::uint64_t{1} << 53U)) {
                return ratio(r, p);
            }
            return std::bit_cast<double>((static_cast<std::uint64_t>(biased) << 52U) |
                                         (m & ((std::uint64_t{1} << 52U) - 1)));
        }
    }
    return ratio(r, p);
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
    // contribution[d][j b + v]: the value of digit v at position j, as the integer
    // pi_{d,j}(v) b^(J - 1 - j); a point's numerator is the sum over its digits.
    std::vector<std::vector<U128>> contribution(static_cast<std::size_t>(dim));
    for (std::int64_t d = 0; d < dim; ++d) {
        auto ud = static_cast<std::size_t>(d);
        std::uint64_t b = base[ud];
        const std::vector<U128>& pw = power[ud];
        std::size_t digits = pw.size() - 1;
        contribution[ud].resize(digits * b);
        for (std::size_t j = 0; j < digits; ++j) {
            for (std::uint64_t v = 0; v < b; ++v) {
                std::uint64_t digit = draws != nullptr ? perm[ud][j * b + v] : v;
                contribution[ud][j * b + v] = static_cast<U128>(digit) * pw[digits - 1 - j];
            }
        }
    }
    // Blocks of consecutive points: the digits of a block's first index are taken by division,
    // later points add one to them as an odometer (a carry into position j has probability
    // b^-j) and update the numerator by the changed contributions only. The numerator is exact,
    // so the split into blocks does not change any value.
    std::int64_t per = std::max<std::int64_t>(1, kBlockElements / std::max<std::int64_t>(dim, 1));
    auto block = [&](std::int64_t, std::int64_t i0, std::int64_t i1) {
        std::vector<std::uint64_t> a;
        for (std::int64_t d = 0; d < dim; ++d) {
            auto ud = static_cast<std::size_t>(d);
            std::uint64_t b = base[ud];
            const std::vector<U128>& pw = power[ud];
            const U128* c = contribution[ud].data();
            std::size_t digits = pw.size() - 1;
            U128 p = pw[digits];
            // ratio_fast needs p < 2^74; larger p (bases above 2^24) take the exact division.
            bool fast = p < (U128{1} << 74U);
            double inverse = 1.0 / static_cast<double>(p);
            a.assign(digits, 0);
            auto k = static_cast<std::uint64_t>(start + i0);
            U128 r = 0;
            for (std::size_t j = 0; j < digits; ++j) {
                a[j] = k % b;
                k /= b;
                r += c[j * b + a[j]];
            }
            for (std::int64_t i = i0; i < i1; ++i) {
                double x = r == 0 ? 0.0 : fast ? ratio_fast(r, p, inverse) : ratio(r, p);
                out[i * dim + d] = std::min(x, kBelowOne);
                // Indices past b^J wrap, as the digits beyond position J are not read.
                for (std::size_t j = 0; j < digits; ++j) {
                    std::uint64_t v = a[j] + 1;
                    if (v < b) {
                        r += c[j * b + v] - c[j * b + v - 1];
                        a[j] = v;
                        break;
                    }
                    r += c[j * b] - c[j * b + b - 1];
                    a[j] = 0;
                }
            }
        }
    };
    // A block of per points holds kBlockElements values, so fewer than kSerialElements values
    // make one block, which parallel_for runs on the calling thread.
    parallel_blocks(n, per, block, 0);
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
            // The multipliers of scramble_reversed() are even.
            for (std::size_t r = 0; r < kScrambleRounds; ++r) {
                seeds[static_cast<std::size_t>(d)][2 * r + 1] &= ~std::uint64_t{1};
            }
        }
    }
    // Scrambled points are kept with their bits reversed, the order in which the scramble
    // works, so that their direction numbers are reversed once here instead of every point.
    if (draws != nullptr) {
        for (auto& row : v) {
            for (std::uint64_t& w : row) {
                w = __builtin_bitreverse64(w);
            }
        }
    }
    // Points in blocks: the first point of a block directly from the Gray code of its index,
    // the others by one direction number per dimension (Antonov and Saleev). Within a block,
    // chunks of points run one dimension at a time, with that dimension's constants in registers.
    constexpr std::int64_t kChunk = 256;
    auto ud = static_cast<std::size_t>(dim);
    std::int64_t per = std::max<std::int64_t>(1, kBlockElements / dim);
    parallel_blocks(
        n, per,
        [&](std::int64_t, std::int64_t begin, std::int64_t end) {
            std::vector<std::uint64_t> x(ud, 0);
            auto k = static_cast<std::uint64_t>(start + begin);
            std::uint64_t gray = k ^ (k >> 1U);
            for (std::size_t bit = 0; gray != 0; ++bit, gray >>= 1U) {
                if ((gray & 1U) != 0) {
                    for (std::size_t d = 0; d < ud; ++d) {
                        x[d] ^= v[d][bit];
                    }
                }
            }
            for (std::int64_t c0 = begin; c0 < end; c0 += kChunk) {
                const std::int64_t c1 = std::min(end, c0 + kChunk);
                for (std::size_t d = 0; d < ud; ++d) {
                    const std::uint64_t* dir = v[d].data();
                    std::uint64_t xd = x[d];
                    double* o = out + c0 * dim + static_cast<std::int64_t>(d);
                    if (draws != nullptr) {
                        const std::array<std::uint64_t, 2 * kScrambleRounds> s = seeds[d];
                        for (std::int64_t i = c0; i < c1; ++i, o += dim) {
                            *o = unit_double(scramble_reversed(xd, s));
                            xd ^= dir[__builtin_ctzll(static_cast<std::uint64_t>(start + i + 1))];
                        }
                    } else {
                        for (std::int64_t i = c0; i < c1; ++i, o += dim) {
                            *o = unit_double(xd);
                            xd ^= dir[__builtin_ctzll(static_cast<std::uint64_t>(start + i + 1))];
                        }
                    }
                    x[d] = xd;
                }
            }
        },
        std::max<std::int64_t>(1, kSerialElements / dim));
}

void latin_hypercube(std::int64_t n, std::int64_t dim, bool centered, const Draws& draws,
                     double* out) {
    Draws offsets = draws;
    offsets.stream = 1;
    std::vector<std::int64_t> order(static_cast<std::size_t>(n));
    for (std::int64_t d = 0; d < dim; ++d) {
        auto first = static_cast<std::uint64_t>(d * n);
        random_order(draws, first, n, order.data());
        auto point = [&](std::int64_t i, double u) {
            double x = (static_cast<double>(order[static_cast<std::size_t>(i)]) + u) /
                       static_cast<double>(n);
            out[i * dim + d] = std::min(x, kBelowOne);
        };
        if (centered) {
            parallel_blocks(n, kBlockElements,
                            [&](std::int64_t, std::int64_t begin, std::int64_t end) {
                                for (std::int64_t i = begin; i < end; ++i) {
                                    point(i, 0.5);
                                }
                            });
        } else {
            each_element(offsets, first, n,
                         [&](std::int64_t i, std::uint64_t w) { point(i, unit_double(w)); });
        }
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
    auto task = [&](std::int64_t t) {
        std::vector<double> terms;
        std::int64_t last = std::min(n, (t + 1) * kRowsPerTask);
        for (std::int64_t i = t * kRowsPerTask; i < last; ++i) {
            terms.assign(1, pair(i, i));
            for (std::int64_t j = i + 1; j < n; ++j) {
                terms.push_back(2.0 * pair(i, j));
            }
            rows[static_cast<std::size_t>(i)] = compensated_sum(terms.data(), terms.size());
        }
    };
    std::int64_t tasks = (n + kRowsPerTask - 1) / kRowsPerTask;
    // Every row is summed on its own, so the split does not change the result; a sum of fewer
    // pairs than kSerialElements stays on the calling thread, which waking the pool would slow.
    if (n * n / 2 < kSerialElements) {
        for (std::int64_t t = 0; t < tasks; ++t) {
            task(t);
        }
    } else {
        parallel_for(tasks, task);
    }
    double squared = constant + single_weight * compensated_sum(single.data(), single.size()) +
                     compensated_sum(rows.data(), rows.size()) / (dn * dn);
    return std::sqrt(std::max(0.0, squared));
}

} // namespace pyst::random
