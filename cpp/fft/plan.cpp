// SPDX-License-Identifier: MIT
/**
 * @file
 * Complex FFT plans: factorization, twiddle tables, the Stockham stages and Bluestein's
 * algorithm (docs/design/fft.md section 2).
 */

#include "fft/plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <type_traits>
#include <utility>

#include "base/double_double.hpp"
#include "base/thread_pool.hpp"
#include "fft/common.hpp"
#include "fft/fft.hpp"

namespace pyst::fft {

namespace {

// Rows of at least this many values run in two passes over blocks of groups (section 2, Long
// transforms): below it a row stays in the core's cache and the passes only cost the pool.
constexpr std::int64_t kSplitLength = std::int64_t{1} << 15;

/** Groups per block of a pass of a long row: as many as `cap` (wider blocks read and write longer
 * runs of each strided line) and few enough for about four blocks per thread, down to 2 (rows
 * short enough to need narrow blocks stay in the caches, where short runs cost little: 2^15
 * points at ten threads take 49 instead of 75 us with 8 at least). The blocks only distribute
 * the work. */
std::int64_t split_width(std::int64_t groups, std::int64_t cap) {
    std::int64_t want = independent_blocks(4);
    std::int64_t w = cap;
    while (w > 2 && (groups + w - 1) / w < want) {
        w /= 2;
    }
    return w;
}

/** Workspace slots of the plans, after kFftSlots: the callers' workspaces hold slots 0 to 3. */
constexpr int kPlanSlot = 4;

// The largest prime radix of a generic stage. A prime factor from 17 on takes a generic stage
// (up to this one) or a stage of Bluestein plans, and the whole length may instead take
// Bluestein's algorithm, whichever is estimated cheaper (Plan::Plan).
constexpr std::int64_t kLargestRadix = 127;

// The largest prime radix of a stage of Bluestein plans; a larger prime factor sends the whole
// length to Bluestein's algorithm.
constexpr std::int64_t kLargestSubRadix = std::int64_t{1} << 16;

/** The radices of n: powers of two grouped as below, then the odd primes in increasing order
 * (any size). */
std::vector<std::int64_t> factorize(std::int64_t n) {
    std::vector<std::int64_t> f;
    // 2^e as 8s and then a 4 or a 2, except that 8 · 2 becomes 4 · 4 with one radix-4 stage
    // first: 4 · 8^(e/3 - 1) · 4 runs 7 to 16 percent faster than 8^(e/3) · 2 (measured from
    // 16 to 2^22 points, complex and real, rows and single long rows).
    int e = 0;
    while (n % 2 == 0) {
        ++e;
        n /= 2;
    }
    bool two_fours = e % 3 == 1 && e > 1;
    if (two_fours) {
        f.push_back(4);
    }
    for (int k = 0; k < (two_fours ? e / 3 - 1 : e / 3); ++k) {
        f.push_back(8);
    }
    if (two_fours || e % 3 == 2) {
        f.push_back(4);
    } else if (e % 3 == 1) {
        f.push_back(2);
    }
    for (std::int64_t p = 3; p * p <= n; p += 2) {
        while (n % p == 0) {
            f.push_back(p);
            n /= p;
        }
    }
    if (n > 1) {
        f.push_back(n);
    }
    return f;
}

/** Estimated cost of a Stockham transform of length m with factors 2, 3 and 5 only (relative
 * time per point of each radix pass, measured on the reference machine), or -1 otherwise. */
double stockham_cost(std::int64_t m) {
    double cost = 0;
    while (m % 8 == 0) {
        cost += 2.0;
        m /= 8;
    }
    while (m % 4 == 0) {
        cost += 1.3;
        m /= 4;
    }
    while (m % 2 == 0) {
        cost += 1.0;
        m /= 2;
    }
    while (m % 3 == 0) {
        cost += 1.4;
        m /= 3;
    }
    while (m % 5 == 0) {
        cost += 2.0;
        m /= 5;
    }
    return m == 1 ? cost : -1;
}

/** The convolution length of Bluestein's algorithm: of the lengths >= n with factors 2, 3 and
 * 5, the one of least estimated cost, with the power of two at or above n bounding the search.
 * From 2^16 points on, where the transforms leave the core's cache, the time per point varies
 * less with the factors than the estimate says (a power of two among the slowest), so the
 * shortest length with factors 2, 3, 5 and 7 is taken: Bluestein's algorithm for 1398101
 * points takes 48 ms at one thread with 2799360, against 58 ms with 3 2^20. */
std::int64_t smooth_length(std::int64_t n) {
    if (n >= (std::int64_t{1} << 16)) {
        return next_fast_len(n, false);
    }
    std::int64_t best = 1;
    while (best < n) {
        best *= 2;
    }
    double best_cost = static_cast<double>(best) * stockham_cost(best);
    for (std::int64_t m = n; m < best; ++m) {
        double c = stockham_cost(m);
        if (c > 0 && static_cast<double>(m) * c < best_cost) {
            best_cost = static_cast<double>(m) * c;
            best = m;
        }
    }
    return best;
}

/** The estimated cost of Bluestein's algorithm for length n, per point, in the units of
 * stockham_cost (the time per point of a radix-2 pass): its two transforms of length m and about
 * 1.3 per point of each of its five elementwise passes (three over m points, two over n). Lengths
 * m from 2^18 on leave the caches, where a pass costs about 1.5 times the estimate. */
double bluestein_cost(std::int64_t n) {
    std::int64_t m = smooth_length(2 * n - 1);
    auto md = static_cast<double>(m);
    auto nd = static_cast<double>(n);
    double memory = m >= (std::int64_t{1} << 18) ? 1.5 : 1.0;
    return (2 * md * stockham_cost(m) * memory + 1.3 * (3 * md + 2 * nd)) / nd;
}

/** The estimated cost per point of a stage of prime radix r from 7 on: a generic stage costs
 * about r / 4 (measured at 31 to 127 on the reference machine), a stage of Bluestein plans
 * bluestein_cost(r); `sub` says which is cheaper. */
double prime_stage_cost(std::int64_t r, bool& sub) {
    double generic = r <= kLargestRadix ? 0.25 * static_cast<double>(r) : -1;
    sub = false;
    if (r <= 13) {
        return generic;
    }
    double blue = bluestein_cost(r);
    if (generic < 0 || blue < generic) {
        sub = true;
        return blue;
    }
    return generic;
}

template <class T>
std::complex<T> narrow(std::complex<double> z) {
    return {static_cast<T>(z.real()), static_cast<T>(z.imag())};
}

/** Complex product without the inf/nan recovery of the library operator, which compiles to a
 * call; FFT data is finite or its result is meaningless anyway. */
template <class C>
inline C mul(C a, C b) {
    return C(a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real());
}

template <class T, int N>
struct Ext;
template <>
struct Ext<float, 2> {
    typedef float type __attribute__((ext_vector_type(2)));
};
template <>
struct Ext<float, 4> {
    typedef float type __attribute__((ext_vector_type(4)));
};
template <>
struct Ext<double, 2> {
    typedef double type __attribute__((ext_vector_type(2)));
};

/**
 * L complex values of precision T in one vector register, interleaved (re, im, re, im ...): the
 * stages run on L consecutive q at once. Every operation acts lane by lane.
 */
template <class T, int L>
struct Pack {
    using E = typename Ext<T, 2 * L>::type;
    static constexpr int lanes = L;
    E v;

    static Pack load(const std::complex<T>* p) {
        Pack r;
        std::memcpy(&r.v, p, sizeof(E));
        return r;
    }
    /** (-1, 1, -1, 1 ...). */
    static E alternate() {
        if constexpr (L == 1) {
            return E{T(-1), T(1)};
        } else {
            return E{T(-1), T(1), T(-1), T(1)};
        }
    }
    E swapped() const {
        if constexpr (L == 1) {
            return __builtin_shufflevector(v, v, 1, 0);
        } else {
            return __builtin_shufflevector(v, v, 1, 0, 3, 2);
        }
    }
    friend Pack operator+(Pack a, Pack b) { return {a.v + b.v}; }
    friend Pack operator-(Pack a, Pack b) { return {a.v - b.v}; }
    friend Pack operator*(Pack a, T c) { return {a.v * c}; }
    Pack& operator+=(Pack b) {
        v += b.v;
        return *this;
    }
};

template <class T, int L>
inline void store(std::complex<T>* p, Pack<T, L> x) {
    std::memcpy(p, &x.v, sizeof(x.v));
}

/** i z (sign +1) or -i z (sign -1). */
template <class T, int L>
inline Pack<T, L> rotate(Pack<T, L> z, T sign) {
    return {z.swapped() * (Pack<T, L>::alternate() * sign)};
}

/** A twiddle factor w broadcast to the lanes: (re w, re w ...) and (-im w, im w ...). */
template <class T, int L>
struct Twiddle {
    using E = typename Pack<T, L>::E;
    E re;
    E im;
    Twiddle() = default;
    explicit Twiddle(std::complex<T> w)
        : re(E{} + w.real()), im(Pack<T, L>::alternate() * w.imag()) {}
};

/** z times the twiddle w, or z itself in a stage whose twiddles are all 1 (the last). */
template <bool Tw, class T, int L>
inline Pack<T, L> twiddle(Pack<T, L> z, const Twiddle<T, L>& w) {
    if constexpr (Tw) {
        return {z.v * w.re + z.swapped() * w.im};
    } else {
        return z;
    }
}

/** An output of a stage: z times the twiddle w, and in the last stage of a scaled transform
 * (Sc) times the scale c, the one rounding of a pass over the result. */
template <bool Tw, bool Sc, class T, int L>
inline Pack<T, L> output(Pack<T, L> z, const Twiddle<T, L>& w, T c) {
    if constexpr (Sc) {
        return z * c;
    } else {
        return twiddle<Tw>(z, w);
    }
}

/** The output without a twiddle (u = 0), times the scale c in the last stage of a scaled
 * transform. */
template <bool Sc, class T, int L>
inline Pack<T, L> output(Pack<T, L> z, T c) {
    if constexpr (Sc) {
        return z * c;
    } else {
        return z;
    }
}

/**
 * Complex values of `L` rows at once, one row per vector lane, real and imaginary parts apart
 * (structure of arrays). Every operation below is, on each part, the operation the interleaved
 * kernels perform on that part, so a row in a lane gets the bits of its transform alone.
 */
template <class T>
struct Split {
    static constexpr int L = 16 / static_cast<int>(sizeof(T));
    using E = typename Ext<T, L>::type;
    E re;
    E im;
    friend Split operator+(Split a, Split b) { return {a.re + b.re, a.im + b.im}; }
    friend Split operator-(Split a, Split b) { return {a.re - b.re, a.im - b.im}; }
    friend Split operator*(Split a, T c) { return {a.re * c, a.im * c}; }
};

/** i z (Inverse) or -i z, as rotate. */
template <bool Inverse, class T>
inline Split<T> rotate(Split<T> z) {
    if constexpr (Inverse) {
        return {-z.im, z.re};
    } else {
        return {z.im, -z.re};
    }
}

/** z w with the roundings of twiddle: each part fuses its first product. */
template <class T>
inline Split<T> twiddle(Split<T> z, std::complex<T> w) {
    using E = typename Split<T>::E;
    E wr = E{} + w.real();
    E second_re = z.im * -w.imag();
    E second_im = z.re * w.imag();
    return {__builtin_elementwise_fma(z.re, wr, second_re),
            __builtin_elementwise_fma(z.im, wr, second_im)};
}

/**
 * One Stockham stage of radix R (2, 4 or 8) on one row per lane, of stride S and remaining
 * length M: for p < M, q < S the R values src[(p + t M) S + q] are transformed and written,
 * times the twiddles w^(p u), to dst[(R p + u) S + q], as stage_small and stage8 do for one
 * row (the last stage, M = 1, has no twiddles).
 */
template <bool Inverse, int R, std::int64_t S, std::int64_t M, class T>
inline void split_stage(const Split<T>* __restrict src, Split<T>* __restrict dst,
                        const std::complex<T>* tw) {
    using V = Split<T>;
    constexpr bool Tw = M != 1;
    auto out = [&](V z, int u, std::int64_t p) {
        if constexpr (Tw) {
            return u == 0 ? z : twiddle(z, tw[p * (R - 1) + (u - 1)]);
        } else {
            return z;
        }
    };
    for (std::int64_t p = 0; p < M; ++p) {
        for (std::int64_t q = 0; q < S; ++q) {
            const V* in = src + p * S + q;
            V* to = dst + R * p * S + q;
            if constexpr (R == 2) {
                V a0 = in[0];
                V a1 = in[M * S];
                to[0] = a0 + a1;
                to[S] = out(a0 - a1, 1, p);
            } else if constexpr (R == 4) {
                V a0 = in[0];
                V a1 = in[M * S];
                V a2 = in[2 * M * S];
                V a3 = in[3 * M * S];
                V t0 = a0 + a2;
                V t1 = a0 - a2;
                V t2 = a1 + a3;
                V t3 = rotate<Inverse>(a1 - a3);
                to[0] = t0 + t2;
                to[S] = out(t1 + t3, 1, p);
                to[2 * S] = out(t0 - t2, 2, p);
                to[3 * S] = out(t1 - t3, 3, p);
            } else {
                static_assert(R == 8);
                const T h = static_cast<T>(0.70710678118654752440); // 1 / √2
                auto dft4 = [](V& b0, V& b1, V& b2, V& b3) {
                    V t0 = b0 + b2;
                    V t1 = b0 - b2;
                    V t2 = b1 + b3;
                    V t3 = rotate<Inverse>(b1 - b3);
                    b0 = t0 + t2;
                    b1 = t1 + t3;
                    b2 = t0 - t2;
                    b3 = t1 - t3;
                };
                V e0 = in[0];
                V o0 = in[M * S];
                V e1 = in[2 * M * S];
                V o1 = in[3 * M * S];
                V e2 = in[4 * M * S];
                V o2 = in[5 * M * S];
                V e3 = in[6 * M * S];
                V o3 = in[7 * M * S];
                dft4(e0, e1, e2, e3);
                dft4(o0, o1, o2, o3);
                o1 = (o1 + rotate<Inverse>(o1)) * h;
                o2 = rotate<Inverse>(o2);
                o3 = (rotate<Inverse>(o3) - o3) * h;
                to[0] = e0 + o0;
                to[S] = out(e1 + o1, 1, p);
                to[2 * S] = out(e2 + o2, 2, p);
                to[3 * S] = out(e3 + o3, 3, p);
                to[4 * S] = out(e0 - o0, 4, p);
                to[5 * S] = out(e1 - o1, 5, p);
                to[6 * S] = out(e2 - o2, 6, p);
                to[7 * S] = out(e3 - o3, 7, p);
            }
        }
    }
}

/**
 * Where a stage finds its values: for the Stockham index i = q + s (p + t m) of the stage
 * stride s, lane l < w of value i is src[i ls + l], and likewise dst[i ld + l] for the output
 * index. A single row runs with s = 1 and w = ls = ld = the stage stride (every q is a lane);
 * `count` interleaved columns run the same way with w = ls = ld = stride count; the first and
 * last stages of strided columns keep s and use the array strides as ls and ld.
 */
struct Geo {
    std::int64_t s;
    std::int64_t w;
    std::int64_t ls;
    std::int64_t ld;
    // A part of a stage (Part): p0 <= p < p1, inputs `dist` p apart instead of m.
    std::int64_t p0;
    std::int64_t p1;
    std::int64_t dist;
    double scale; // the scale of the last stage (Sc)
};

/**
 * One Stockham stage of radix R (2, 3, 4 or 5): for p < m, q < s, the R values
 * src[q + s (p + t m)] are transformed and written, times the twiddles w^(p u), to
 * dst[q + s (R p + u)], each value being g.w lanes placed as Geo describes. `sign` is -1
 * forward, +1 inverse.
 */
template <class V, bool Tw, bool Part, bool Sc, int R, class C, class T>
void stage_small(const C* __restrict src, C* __restrict dst, std::int64_t m, const Geo& g,
                 const C* tw, T sign) {
    const std::int64_t s = g.s;
    const std::int64_t sm = s * (Part ? g.dist : m) * g.ls;
    const std::int64_t so = s * g.ld;
    const auto sc = static_cast<T>(g.scale);
    const std::int64_t p_end = Part ? g.p1 : m;
    for (std::int64_t p = Part ? g.p0 : 0; p < p_end; ++p) {
        Twiddle<T, V::lanes> w[R > 1 ? R - 1 : 1];
        for (int u = 1; u < R; ++u) {
            w[u - 1] = Twiddle<T, V::lanes>(tw[p * (R - 1) + (u - 1)]);
        }
        for (std::int64_t q0 = 0; q0 < s; ++q0) {
            const C* in = src + (s * p + q0) * g.ls;
            C* out = dst + (s * R * p + q0) * g.ld;
            for (std::int64_t q = 0; q < g.w; q += V::lanes) {
                if constexpr (R == 2) {
                    V a0 = V::load(in + q);
                    V a1 = V::load(in + q + sm);
                    store(out + q, output<Sc>(a0 + a1, sc));
                    store(out + q + so, output<Tw, Sc>(a0 - a1, w[0], sc));
                } else if constexpr (R == 3) {
                    const T h = static_cast<T>(0.86602540378443864676); // √3 / 2
                    V a0 = V::load(in + q);
                    V a1 = V::load(in + q + sm);
                    V a2 = V::load(in + q + 2 * sm);
                    V t1 = a1 + a2;
                    V m1 = a0 - t1 * T(0.5);
                    V m2 = rotate(a1 - a2, sign) * h;
                    store(out + q, output<Sc>(a0 + t1, sc));
                    store(out + q + so, output<Tw, Sc>(m1 + m2, w[0], sc));
                    store(out + q + 2 * so, output<Tw, Sc>(m1 - m2, w[1], sc));
                } else if constexpr (R == 4) {
                    V a0 = V::load(in + q);
                    V a1 = V::load(in + q + sm);
                    V a2 = V::load(in + q + 2 * sm);
                    V a3 = V::load(in + q + 3 * sm);
                    V t0 = a0 + a2;
                    V t1 = a0 - a2;
                    V t2 = a1 + a3;
                    V t3 = rotate(a1 - a3, sign);
                    store(out + q, output<Sc>(t0 + t2, sc));
                    store(out + q + so, output<Tw, Sc>(t1 + t3, w[0], sc));
                    store(out + q + 2 * so, output<Tw, Sc>(t0 - t2, w[1], sc));
                    store(out + q + 3 * so, output<Tw, Sc>(t1 - t3, w[2], sc));
                } else {
                    const T c1 = static_cast<T>(0.30901699437494742410);  // cos 2π/5
                    const T c2 = static_cast<T>(-0.80901699437494742410); // cos 4π/5
                    const T s1 = static_cast<T>(0.95105651629515357212);  // sin 2π/5
                    const T s2 = static_cast<T>(0.58778525229247312917);  // sin 4π/5
                    V a0 = V::load(in + q);
                    V a1 = V::load(in + q + sm);
                    V a2 = V::load(in + q + 2 * sm);
                    V a3 = V::load(in + q + 3 * sm);
                    V a4 = V::load(in + q + 4 * sm);
                    V t1 = a1 + a4;
                    V t2 = a2 + a3;
                    V t3 = a1 - a4;
                    V t4 = a2 - a3;
                    V m1 = a0 + t1 * c1 + t2 * c2;
                    V m2 = a0 + t1 * c2 + t2 * c1;
                    V n1 = rotate(t3 * s1 + t4 * s2, sign);
                    V n2 = rotate(t3 * s2 - t4 * s1, sign);
                    store(out + q, output<Sc>(a0 + t1 + t2, sc));
                    store(out + q + so, output<Tw, Sc>(m1 + n1, w[0], sc));
                    store(out + q + 2 * so, output<Tw, Sc>(m2 + n2, w[1], sc));
                    store(out + q + 3 * so, output<Tw, Sc>(m2 - n2, w[2], sc));
                    store(out + q + 4 * so, output<Tw, Sc>(m1 - n1, w[3], sc));
                }
            }
        }
    }
}

/** The DFT of 4 values in place (sign -1 forward, +1 inverse). */
template <class V, class T>
inline void dft4(V& a0, V& a1, V& a2, V& a3, T sign) {
    V t0 = a0 + a2;
    V t1 = a0 - a2;
    V t2 = a1 + a3;
    V t3 = rotate(a1 - a3, sign);
    a0 = t0 + t2;
    a1 = t1 + t3;
    a2 = t0 - t2;
    a3 = t1 - t3;
}

/** A Stockham stage of radix 8: two DFTs of 4 points joined by the eighth roots of unity. */
template <class V, bool Tw, bool Part, bool Sc, class C, class T>
void stage8(const C* __restrict src, C* __restrict dst, std::int64_t m, const Geo& g, const C* tw,
            T sign) {
    const std::int64_t s = g.s;
    const std::int64_t sm = s * (Part ? g.dist : m) * g.ls;
    const std::int64_t so = s * g.ld;
    const auto sc = static_cast<T>(g.scale);
    const T h = static_cast<T>(0.70710678118654752440); // 1 / √2
    const std::int64_t p_end = Part ? g.p1 : m;
    for (std::int64_t p = Part ? g.p0 : 0; p < p_end; ++p) {
        Twiddle<T, V::lanes> w[7];
        for (int u = 0; u < 7; ++u) {
            w[u] = Twiddle<T, V::lanes>(tw[p * 7 + u]);
        }
        for (std::int64_t q0 = 0; q0 < s; ++q0) {
            const C* in = src + (s * p + q0) * g.ls;
            C* out = dst + (s * 8 * p + q0) * g.ld;
            for (std::int64_t q = 0; q < g.w; q += V::lanes) {
                V e0 = V::load(in + q);
                V o0 = V::load(in + q + sm);
                V e1 = V::load(in + q + 2 * sm);
                V o1 = V::load(in + q + 3 * sm);
                V e2 = V::load(in + q + 4 * sm);
                V o2 = V::load(in + q + 5 * sm);
                V e3 = V::load(in + q + 6 * sm);
                V o3 = V::load(in + q + 7 * sm);
                dft4(e0, e1, e2, e3, sign);
                dft4(o0, o1, o2, o3, sign);
                // o_u times ω_8^u: (1 + sign i)/√2, sign i, (-1 + sign i)/√2.
                o1 = (o1 + rotate(o1, sign)) * h;
                o2 = rotate(o2, sign);
                o3 = (rotate(o3, sign) - o3) * h;
                store(out + q, output<Sc>(e0 + o0, sc));
                store(out + q + so, output<Tw, Sc>(e1 + o1, w[0], sc));
                store(out + q + 2 * so, output<Tw, Sc>(e2 + o2, w[1], sc));
                store(out + q + 3 * so, output<Tw, Sc>(e3 + o3, w[2], sc));
                store(out + q + 4 * so, output<Tw, Sc>(e0 - o0, w[3], sc));
                store(out + q + 5 * so, output<Tw, Sc>(e1 - o1, w[4], sc));
                store(out + q + 6 * so, output<Tw, Sc>(e2 - o2, w[5], sc));
                store(out + q + 7 * so, output<Tw, Sc>(e3 - o3, w[6], sc));
            }
        }
    }
}

/** A Stockham stage of radix 7 in real arithmetic, by the symmetric pairs a_k ± a_(7-k). */
template <class V, bool Tw, bool Part, bool Sc, class C, class T>
void stage7(const C* __restrict src, C* __restrict dst, std::int64_t m, const Geo& g, const C* tw,
            T sign) {
    const std::int64_t s = g.s;
    const std::int64_t sm = s * (Part ? g.dist : m) * g.ls;
    const std::int64_t so = s * g.ld;
    const auto sc = static_cast<T>(g.scale);
    const T c1 = static_cast<T>(0.62348980185873353053);  // cos 2π/7
    const T c2 = static_cast<T>(-0.22252093395631440429); // cos 4π/7
    const T c3 = static_cast<T>(-0.90096886790241912624); // cos 6π/7
    const T s1 = static_cast<T>(0.78183148246802980871) * sign;
    const T s2 = static_cast<T>(0.97492791218182360702) * sign;
    const T s3 = static_cast<T>(0.43388373911755812048) * sign;
    const std::int64_t p_end = Part ? g.p1 : m;
    for (std::int64_t p = Part ? g.p0 : 0; p < p_end; ++p) {
        Twiddle<T, V::lanes> w[6];
        for (int u = 0; u < 6; ++u) {
            w[u] = Twiddle<T, V::lanes>(tw[p * 6 + u]);
        }
        for (std::int64_t q0 = 0; q0 < s; ++q0) {
            const C* in = src + (s * p + q0) * g.ls;
            C* out = dst + (s * 7 * p + q0) * g.ld;
            for (std::int64_t q = 0; q < g.w; q += V::lanes) {
                V a0 = V::load(in + q);
                V x1 = V::load(in + q + sm);
                V x2 = V::load(in + q + 2 * sm);
                V x3 = V::load(in + q + 3 * sm);
                V x4 = V::load(in + q + 4 * sm);
                V x5 = V::load(in + q + 5 * sm);
                V x6 = V::load(in + q + 6 * sm);
                V t1 = x1 + x6;
                V t2 = x2 + x5;
                V t3 = x3 + x4;
                V d1 = x1 - x6;
                V d2 = x2 - x5;
                V d3 = x3 - x4;
                store(out + q, output<Sc>(a0 + t1 + t2 + t3, sc));
                V r1 = a0 + t1 * c1 + t2 * c2 + t3 * c3;
                V r2 = a0 + t1 * c2 + t2 * c3 + t3 * c1;
                V r3 = a0 + t1 * c3 + t2 * c1 + t3 * c2;
                // i sign (d1 sin θ1 + ...): the sines of 2π u k / 7 for k = 1, 2, 3.
                V i1 = d1 * s1 + d2 * s2 + d3 * s3;
                V i2 = d1 * s2 - d2 * s3 - d3 * s1;
                V i3 = d1 * s3 - d2 * s1 + d3 * s2;
                V j1 = rotate(i1, T(1));
                V j2 = rotate(i2, T(1));
                V j3 = rotate(i3, T(1));
                store(out + q + so, output<Tw, Sc>(r1 + j1, w[0], sc));
                store(out + q + 2 * so, output<Tw, Sc>(r2 + j2, w[1], sc));
                store(out + q + 3 * so, output<Tw, Sc>(r3 + j3, w[2], sc));
                store(out + q + 4 * so, output<Tw, Sc>(r3 - j3, w[3], sc));
                store(out + q + 5 * so, output<Tw, Sc>(r2 - j2, w[4], sc));
                store(out + q + 6 * so, output<Tw, Sc>(r1 - j1, w[5], sc));
            }
        }
    }
}

/**
 * A Stockham stage of an odd radix R known at compile time, by the symmetric pairs
 * a_k ± a_(R-k): about R²/2 real multiplications per point instead of 2 R². `cs` holds
 * cos(2π j/R) and `sn` sin(2π j/R) for j < R.
 */
template <class V, bool Tw, bool Part, bool Sc, int R, class C, class T>
void stage_odd(const C* __restrict src, C* __restrict dst, std::int64_t m, const Geo& g,
               const C* tw, T sign, const T* cs, const T* sn) {
    const std::int64_t s = g.s;
    const std::int64_t sm = s * (Part ? g.dist : m) * g.ls;
    const std::int64_t so = s * g.ld;
    const auto sc = static_cast<T>(g.scale);
    constexpr int H = (R - 1) / 2;
    T c[H][H];
    T d[H][H];
    for (int u = 1; u <= H; ++u) {
        for (int k = 1; k <= H; ++k) {
            c[u - 1][k - 1] = cs[u * k % R];
            d[u - 1][k - 1] = sn[u * k % R];
        }
    }
    const std::int64_t p_end = Part ? g.p1 : m;
    for (std::int64_t p = Part ? g.p0 : 0; p < p_end; ++p) {
        Twiddle<T, V::lanes> w[R - 1];
        for (int u = 0; u < R - 1; ++u) {
            w[u] = Twiddle<T, V::lanes>(tw[p * (R - 1) + u]);
        }
        for (std::int64_t q0 = 0; q0 < s; ++q0) {
            const C* in = src + (s * p + q0) * g.ls;
            C* out = dst + (s * R * p + q0) * g.ld;
            for (std::int64_t q = 0; q < g.w; q += V::lanes) {
                V a0 = V::load(in + q);
                V sum[H];
                V dif[H];
                V total = a0;
                for (int k = 1; k <= H; ++k) {
                    V x = V::load(in + q + k * sm);
                    V y = V::load(in + q + (R - k) * sm);
                    sum[k - 1] = x + y;
                    dif[k - 1] = x - y;
                    total += sum[k - 1];
                }
                store(out + q, output<Sc>(total, sc));
                for (int u = 1; u <= H; ++u) {
                    V re = a0;
                    V im{};
                    for (int k = 1; k <= H; ++k) {
                        re += sum[k - 1] * c[u - 1][k - 1];
                        im += dif[k - 1] * d[u - 1][k - 1];
                    }
                    V rot = rotate(im, sign);
                    store(out + q + u * so, output<Tw, Sc>(re + rot, w[u - 1], sc));
                    store(out + q + (R - u) * so, output<Tw, Sc>(re - rot, w[R - u - 1], sc));
                }
            }
        }
    }
}

/** A Stockham stage of an odd radix r known only at run time (up to kLargestRadix), by the same
 * symmetric pairs as stage_odd. */
template <class V, bool Tw, bool Part, bool Sc, class C, class T>
void stage_generic(const C* __restrict src, C* __restrict dst, int r, std::int64_t m, const Geo& g,
                   const C* tw, T sign, const T* cs, const T* sn) {
    const std::int64_t s = g.s;
    const std::int64_t sm = s * (Part ? g.dist : m) * g.ls;
    const std::int64_t so = s * g.ld;
    const auto sc = static_cast<T>(g.scale);
    const int h = (r - 1) / 2;
    V sum[kLargestRadix / 2];
    V dif[kLargestRadix / 2];
    const std::int64_t p_end = Part ? g.p1 : m;
    for (std::int64_t p = Part ? g.p0 : 0; p < p_end; ++p) {
        Twiddle<T, V::lanes> w[kLargestRadix - 1];
        for (int u = 0; u < r - 1; ++u) {
            w[u] = Twiddle<T, V::lanes>(tw[p * (r - 1) + u]);
        }
        for (std::int64_t q0 = 0; q0 < s; ++q0) {
            const C* in = src + (s * p + q0) * g.ls;
            C* out = dst + (s * r * p + q0) * g.ld;
            for (std::int64_t q = 0; q < g.w; q += V::lanes) {
                V a0 = V::load(in + q);
                V total = a0;
                for (int k = 1; k <= h; ++k) {
                    V x = V::load(in + q + k * sm);
                    V y = V::load(in + q + (r - k) * sm);
                    sum[k - 1] = x + y;
                    dif[k - 1] = x - y;
                    total += sum[k - 1];
                }
                store(out + q, output<Sc>(total, sc));
                // Four outputs at a time: each sums its terms in the order of k, and the four
                // independent chains of multiply-adds overlap their latencies.
                int u = 1;
                for (; u + 3 <= h; u += 4) {
                    V re[4] = {a0, a0, a0, a0};
                    V im[4] = {};
                    int idx[4] = {0, 0, 0, 0};
                    for (int k = 1; k <= h; ++k) {
                        for (int j = 0; j < 4; ++j) {
                            idx[j] += u + j;
                            idx[j] -= idx[j] >= r ? r : 0;
                            re[j] += sum[k - 1] * cs[idx[j]];
                            im[j] += dif[k - 1] * sn[idx[j]];
                        }
                    }
                    for (int j = 0; j < 4; ++j) {
                        V rot = rotate(im[j], sign);
                        store(out + q + (u + j) * so,
                              output<Tw, Sc>(re[j] + rot, w[u + j - 1], sc));
                        store(out + q + (r - u - j) * so,
                              output<Tw, Sc>(re[j] - rot, w[r - u - j - 1], sc));
                    }
                }
                for (; u <= h; ++u) {
                    V re = a0;
                    V im{};
                    int idx = 0;
                    for (int k = 1; k <= h; ++k) {
                        idx += u;
                        idx -= idx >= r ? r : 0;
                        re += sum[k - 1] * cs[idx];
                        im += dif[k - 1] * sn[idx];
                    }
                    V rot = rotate(im, sign);
                    store(out + q + u * so, output<Tw, Sc>(re + rot, w[u - 1], sc));
                    store(out + q + (r - u) * so, output<Tw, Sc>(re - rot, w[r - u - 1], sc));
                }
            }
        }
    }
}

std::mutex cache_mutex;

template <class T>
std::map<std::int64_t, std::shared_ptr<const Plan<T>>>& cache() {
    static std::map<std::int64_t, std::shared_ptr<const Plan<T>>> c;
    return c;
}

} // namespace

std::complex<double> unit_root(std::int64_t j, std::int64_t n) {
    std::int64_t r = ((j % n) + n) % n;
    // exp(-2πi r / n) with the angle 2π r / n formed in double-double.
    DD fraction = DD{2.0 * static_cast<double>(r), 0.0} / static_cast<double>(n);
    DD s{0.0, 0.0};
    DD c{0.0, 0.0};
    sincos_dd(kPiDd * fraction, s, c);
    return {to_double(c), -to_double(s)};
}

template <class T>
Plan<T>::Plan(std::int64_t n) : n_(n) {
    if (n <= 1) {
        return;
    }
    std::vector<std::int64_t> factors = factorize(n);
    double stages = 0;
    bool odd = false;
    bool any_sub = false;
    for (std::int64_t r : factors) {
        double c = stockham_cost(r);
        bool by_sub = false;
        stages += c > 0 ? c : prime_stage_cost(r, by_sub);
        odd = odd || r > 13;
        any_sub = any_sub || by_sub;
    }
    // A prime that would be a stage of Bluestein plans of its own length is Bluestein's
    // algorithm itself.
    if (factors.back() > kLargestSubRadix || (any_sub && factors.size() == 1) ||
        (odd && bluestein_cost(n) < stages)) {
        bluestein_ = true;
        m_ = smooth_length(2 * n - 1);
        inner_ = plan<T>(m_);
        chirp_.resize(static_cast<std::size_t>(n));
        for (std::int64_t k = 0; k < n; ++k) {
            // exp(-πi k² / n) = unit_root(k² mod 2n, 2n), with k² formed exactly.
            auto k2 = static_cast<__int128>(k) * k % (2 * static_cast<__int128>(n));
            chirp_[static_cast<std::size_t>(k)] =
                narrow<T>(unit_root(static_cast<std::int64_t>(k2), 2 * n));
        }
        // The kernel conj(chirp) on indices -(n-1) .. n-1 of a circular buffer of m points.
        std::vector<C> b(static_cast<std::size_t>(m_), C(0));
        for (std::int64_t k = 0; k < n; ++k) {
            C w = std::conj(chirp_[static_cast<std::size_t>(k)]);
            b[static_cast<std::size_t>(k)] = w;
            if (k > 0) {
                b[static_cast<std::size_t>(m_ - k)] = w;
            }
        }
        kernel_.resize(static_cast<std::size_t>(m_));
        std::vector<C> scratch(static_cast<std::size_t>(inner_->work_size()));
        inner_->execute(b.data(), kernel_.data(), false, scratch.data());
        work_ = 2 * m_ + inner_->work_size();
        return;
    }
    std::int64_t s = 1;
    std::int64_t rest = n;
    for (std::int64_t radix : factors) {
        auto r = static_cast<int>(radix);
        Stage st;
        st.radix = r;
        bool sub = false;
        if (radix > 5 && radix != 8) {
            prime_stage_cost(radix, sub);
        }
        if (sub) {
            st.sub = plan<T>(radix);
        }
        st.m = rest / r;
        st.s = s;
        std::int64_t len = st.m * r;
        st.twiddle.resize(static_cast<std::size_t>(st.m * (r - 1)));
        for (std::int64_t p = 0; p < st.m; ++p) {
            for (int u = 1; u < r; ++u) {
                st.twiddle[static_cast<std::size_t>(p * (r - 1) + (u - 1))] =
                    narrow<T>(unit_root(p * u, len));
            }
        }
        st.inverse.resize(st.twiddle.size());
        for (std::size_t i = 0; i < st.twiddle.size(); ++i) {
            st.inverse[i] = std::conj(st.twiddle[i]);
        }
        if (r > 5 && r != 8 && !sub) {
            st.cs.resize(static_cast<std::size_t>(r));
            st.sn.resize(static_cast<std::size_t>(r));
            for (int t = 0; t < r; ++t) {
                std::complex<double> z = unit_root(t, r); // exp(-2πi t/r)
                st.cs[static_cast<std::size_t>(t)] = static_cast<T>(z.real());
                st.sn[static_cast<std::size_t>(t)] = static_cast<T>(-z.imag());
            }
        }
        stages_.push_back(std::move(st));
        s *= r;
        rest /= r;
    }
    work_ = n;
    fixed_ = fixed_for(factors);
    if (n >= kSplitLength && stages_.size() >= 2) {
        // The split whose two group lengths are closest: both passes keep a block of groups in
        // the core's cache.
        std::int64_t best = n;
        std::int64_t prod = 1;
        for (std::size_t i = 0; i + 1 < stages_.size(); ++i) {
            prod *= stages_[i].radix;
            std::int64_t larger = std::max(prod, n / prod);
            if (larger < best) {
                best = larger;
                split_ = i + 1;
                base_ = prod;
            }
        }
    }
}

template <class T>
typename Plan<T>::FixedRow Plan<T>::fixed_for(const std::vector<std::int64_t>& radices) {
    using F = std::vector<std::int64_t>;
    if (radices == F{2}) {
        return &fixed_row<2>;
    }
    if (radices == F{4}) {
        return &fixed_row<4>;
    }
    if (radices == F{8}) {
        return &fixed_row<8>;
    }
    if (radices == F{4, 4}) {
        return &fixed_row<4, 4>;
    }
    if (radices == F{8, 4}) {
        return &fixed_row<8, 4>;
    }
    if (radices == F{8, 8}) {
        return &fixed_row<8, 8>;
    }
    if (radices == F{4, 8, 4}) {
        return &fixed_row<4, 8, 4>;
    }
    if (radices == F{8, 8, 4}) {
        return &fixed_row<8, 8, 4>;
    }
    return nullptr;
}

template <class T>
template <class V, bool Tw, bool Part, bool Sc>
void Plan<T>::run_pack(const Stage& st, const Lanes& l, const C* src, C* dst, const C* tw, T sign) {
    // A whole stage runs the kernels without the fields of a part, as their own instantiation.
    Geo g{l.s, l.w, l.ls, l.ld, 0, 0, 0, static_cast<double>(l.scale)};
    if constexpr (Part) {
        g.p0 = l.p0;
        g.p1 = l.p1;
        g.dist = l.m > 0 ? l.m : st.m;
        tw += l.tw_row * (st.radix - 1);
    }
    const std::int64_t m = st.m;
    switch (st.radix) {
    case 2:
        stage_small<V, Tw, Part, Sc, 2>(src, dst, m, g, tw, sign);
        break;
    case 3:
        stage_small<V, Tw, Part, Sc, 3>(src, dst, m, g, tw, sign);
        break;
    case 4:
        stage_small<V, Tw, Part, Sc, 4>(src, dst, m, g, tw, sign);
        break;
    case 5:
        stage_small<V, Tw, Part, Sc, 5>(src, dst, m, g, tw, sign);
        break;
    case 7:
        stage7<V, Tw, Part, Sc>(src, dst, m, g, tw, sign);
        break;
    case 8:
        stage8<V, Tw, Part, Sc>(src, dst, m, g, tw, sign);
        break;
    case 11:
        stage_odd<V, Tw, Part, Sc, 11>(src, dst, m, g, tw, sign, st.cs.data(), st.sn.data());
        break;
    case 13:
        stage_odd<V, Tw, Part, Sc, 13>(src, dst, m, g, tw, sign, st.cs.data(), st.sn.data());
        break;
    default:
        stage_generic<V, Tw, Part, Sc>(src, dst, st.radix, m, g, tw, sign, st.cs.data(),
                                       st.sn.data());
        break;
    }
}

template <class T>
void Plan<T>::run_stage(const Stage& st, const Lanes& l, const C* src, C* dst, bool inverse) {
    if (st.sub) {
        run_sub(st, l, src, dst, inverse);
        return;
    }
    if (l.p1 >= 0) {
        run_stage_as<true>(st, l, src, dst, inverse);
    } else {
        run_stage_as<false>(st, l, src, dst, inverse);
    }
}

template <class T>
void Plan<T>::run_sub(const Stage& st, const Lanes& l, const C* src, C* dst, bool inverse) {
    // For each p and q, the r values of the lanes are columns of a transform of length r: value
    // t at (q + s (p + t dist)) ls + lane, its output u at (q + s (r p + u)) ld + lane. The
    // Bluestein plan of length r transforms them in groups of kColumns lanes, each with the bits
    // of a transform of that lane alone; the twiddles (or the scale, in the last stage) follow.
    constexpr std::int64_t kColumns = 8;
    const int r = st.radix;
    const bool part = l.p1 >= 0;
    const std::int64_t dist = part && l.m > 0 ? l.m : st.m;
    const std::int64_t p0 = part ? l.p0 : 0;
    const std::int64_t p1 = part ? l.p1 : st.m;
    const C* tw =
        (inverse ? st.inverse.data() : st.twiddle.data()) + (part ? l.tw_row * (r - 1) : 0);
    const bool last = st.m == 1;
    auto work = workspace<C, kFftSlots + kPlanSlot + 3>(st.sub->strided_work_size() * kColumns);
    const std::int64_t in_stride = l.s * dist * l.ls;
    const std::int64_t out_stride = l.s * l.ld;
    for (std::int64_t p = p0; p < p1; ++p) {
        for (std::int64_t q = 0; q < l.s; ++q) {
            const C* in = src + (q + l.s * p) * l.ls;
            C* out = dst + (q + l.s * r * p) * l.ld;
            for (std::int64_t b0 = 0; b0 < l.w; b0 += kColumns) {
                std::int64_t c = std::min(kColumns, l.w - b0);
                st.sub->execute_strided(in + b0, in_stride, out + b0, out_stride, c, inverse, work,
                                        last ? l.scale : T(1));
                if (last) {
                    continue;
                }
                for (int u = 1; u < r; ++u) {
                    C w = tw[p * (r - 1) + (u - 1)];
                    C* y = out + b0 + u * out_stride;
                    for (std::int64_t b = 0; b < c; ++b) {
                        y[b] = mul(y[b], w);
                    }
                }
            }
        }
    }
}

template <class T>
template <bool Part>
void Plan<T>::run_stage_as(const Stage& st, const Lanes& l, const C* src, C* dst, bool inverse) {
    const C* tw = inverse ? st.inverse.data() : st.twiddle.data();
    T sign = inverse ? T(1) : T(-1);
    // Single precision runs two values per register where the lanes allow. The last stage has
    // no twiddles (they are all 1) and may carry the scale of the transform.
    auto run = [&]<class V>() {
        if (st.m != 1) {
            run_pack<V, true, Part, false>(st, l, src, dst, tw, sign);
        } else if (l.scale != T(1)) {
            run_pack<V, false, Part, true>(st, l, src, dst, tw, sign);
        } else {
            run_pack<V, false, Part, false>(st, l, src, dst, tw, sign);
        }
    };
    if constexpr (sizeof(T) == 4) {
        if (l.w % 2 == 0) {
            run.template operator()<Pack<T, 2>>();
            return;
        }
    }
    run.template operator()<Pack<T, 1>>();
}

template <class T>
void Plan<T>::stockham(const C* in, std::int64_t in_stride, C* out, std::int64_t out_stride,
                       std::int64_t count, bool inverse, C* work, T scale) const {
    // `count` interleaved columns are one transform whose strides are all `count` times larger:
    // value j of column b at j count + b is lane q count + b of a stage of stride s, so a stage
    // between interleaved buffers runs s count lanes of stride 1. The first stage (s = 1) reads
    // values in_stride apart and the last writes them out_stride apart.
    if (fixed_ != nullptr && count == 1 && in_stride == 1 && out_stride == 1) {
        fixed_(stages_.data(), in, out, work, inverse, scale);
        return;
    }
    std::int64_t n = n_ * count;
    std::size_t stages = stages_.size();
    auto lanes = [&](std::size_t si, std::int64_t ls, std::int64_t ld) {
        std::int64_t s = stages_[si].s;
        if (ls == count && ld == count) {
            return Lanes{1, s * count, s * count, s * count};
        }
        return Lanes{s, count, ls, ld};
    };
    if (out_stride == count) {
        // Interleaved output: the stages alternate between `out` and `work`, the first aimed so
        // that the last one writes `out`, unless `in` is `out`: then it is first copied.
        const C* src = in;
        std::int64_t ls = in_stride;
        C* dst = stages % 2 == 1 ? out : work;
        if (in == out) {
            std::copy(in, in + n, work);
            src = work;
            dst = out;
        }
        for (std::size_t si = 0; si < stages; ++si) {
            Lanes l = lanes(si, ls, count);
            l.scale = si + 1 == stages ? scale : T(1);
            run_stage(stages_[si], l, src, dst, inverse);
            src = dst;
            ls = count;
            dst = dst == out ? work : out;
        }
        if (src != out) {
            std::copy(src, src + n, out);
        }
        return;
    }
    columns(0, stages, 1, in, in_stride, out, out_stride, count, inverse, work, scale);
}

template <class T>
template <int... R>
__attribute__((flatten)) void Plan<T>::fixed_row(const Stage* stages, const C* in, C* out, C* work,
                                                 bool inverse, T scale) {
    // The steps of stockham for one interleaved column, every stage inlined with its stride and
    // length as constants: the loops over p and the lanes unroll.
    constexpr int radices[] = {R...};
    constexpr std::size_t k = sizeof...(R);
    constexpr std::int64_t n = (std::int64_t{1} * ... * R);
    const T sign = inverse ? T(1) : T(-1);
    const C* src = in;
    C* dst = k % 2 == 1 ? out : work;
    if (in == out) {
        std::copy(in, in + n, work);
        src = work;
        dst = out;
    }
    auto step = [&]<std::size_t I>() {
        constexpr int r = radices[I];
        constexpr std::int64_t s = [] {
            std::int64_t p = 1;
            for (std::size_t i = 0; i < I; ++i) {
                p *= radices[i];
            }
            return p;
        }();
        constexpr std::int64_t m = n / (s * r);
        constexpr bool last = I + 1 == k;
        const Stage& st = stages[I];
        const C* tw = inverse ? st.inverse.data() : st.twiddle.data();
        using V = std::conditional_t<sizeof(T) == 4 && s % 2 == 0, Pack<T, 2>, Pack<T, 1>>;
        auto run = [&]<bool Tw, bool Sc>() {
            Geo g{1, s, s, s, 0, 0, 0, static_cast<double>(last ? scale : T(1))};
            if constexpr (r == 8) {
                stage8<V, Tw, false, Sc>(src, dst, m, g, tw, sign);
            } else {
                stage_small<V, Tw, false, Sc, r>(src, dst, m, g, tw, sign);
            }
        };
        if constexpr (m != 1) {
            run.template operator()<true, false>();
        } else if (last && scale != T(1)) {
            run.template operator()<false, true>();
        } else {
            run.template operator()<false, false>();
        }
        src = dst;
        dst = dst == out ? work : out;
    };
    [&]<std::size_t... I>(std::index_sequence<I...>) {
        (step.template operator()<I>(), ...);
    }(std::make_index_sequence<k>{});
    if (src != out) {
        std::copy(src, src + n, out);
    }
}

template <class T>
void Plan<T>::columns(std::size_t first, std::size_t last, std::int64_t base, const C* in,
                      std::int64_t in_stride, C* out, std::int64_t out_stride, std::int64_t count,
                      bool inverse, C* work, T scale) const {
    // Stages first .. last - 1 of `count` strided columns, each a transform of length n / base
    // whose stage strides are those of the plan divided by base: the stages between the first
    // and the last alternate between two interleaved buffers.
    std::int64_t len = n_ / base;
    std::int64_t n = len * count;
    auto lanes = [&](std::size_t si, std::int64_t ls, std::int64_t ld) {
        std::int64_t s = stages_[si].s / base;
        if (ls == count && ld == count) {
            return Lanes{1, s * count, s * count, s * count};
        }
        return Lanes{s, count, ls, ld};
    };
    C* buffer[2] = {work, work + n};
    const C* src = in;
    std::int64_t ls = in_stride;
    if (last - first == 1 && in == out) {
        for (std::int64_t j = 0; j < len; ++j) {
            std::copy(in + j * in_stride, in + j * in_stride + count, work + j * count);
        }
        src = work;
        ls = count;
    }
    for (std::size_t si = first; si < last; ++si) {
        bool closing = si + 1 == last;
        C* dst = closing ? out : buffer[(si - first) % 2];
        Lanes l = lanes(si, ls, closing ? out_stride : count);
        l.scale = closing ? scale : T(1);
        run_stage(stages_[si], l, src, dst, inverse);
        src = dst;
        ls = count;
    }
}

template <class T>
void Plan<T>::split_row(const C* in, C* out, bool inverse, C* work, T scale) const {
    // With S = base_ the product of the first split_ radices and M = n / S, the first split_
    // stages are M independent groups: group g reads in[g + M t] for t < S and, through every
    // stage, touches the values q + s (g + M a) of that stage's buffers (q < s, its stride s),
    // ending in the S values from S g on. The later stages are S independent columns of the
    // M x S matrix those form, column c at c + S k, each a transform of length M. Blocks of
    // groups, then blocks of columns, run in parallel, each through all of its stages in local
    // buffers; every value goes through the operations of the stage-by-stage row, so the bits
    // do not depend on the blocks or the thread count.
    const std::int64_t big = base_;
    const std::int64_t len = n_ / big;
    const std::size_t split = split_;
    C* mid = work;
    // Measured at 2^16 to 2^22 points: at one thread 256 groups per block take half the time of
    // 16 (the strided reads come in longer runs), at ten threads narrower blocks keep every
    // thread busy; blocks of columns gain nothing beyond 32.
    std::int64_t width = split_width(len, 256);
    std::int64_t groups = (len + width - 1) / width;
    parallel_for(groups, [&](std::int64_t block) {
        std::int64_t g0 = block * width;
        std::int64_t w = std::min(width, len - g0);
        // Locally, value q + s (g0 + c + M a) of a stage's buffer is at q + s (c + w a).
        std::int64_t room = split > 1 ? big * w : 0;
        auto even = workspace<C, kFftSlots + kPlanSlot>(room);
        auto odd = workspace<C, kFftSlots + kPlanSlot + 1>(room);
        C* local[2] = {even, odd};
        const C* src = in;
        for (std::size_t si = 0; si < split; ++si) {
            const Stage& st = stages_[si];
            std::int64_t s = st.s;
            std::int64_t reps = st.m / len;
            bool closing = si + 1 == split;
            C* dst = closing ? mid + big * g0 : local[si % 2];
            for (std::int64_t a = 0; a < reps; ++a) {
                Lanes l{1, s, s, s};
                l.p0 = w * a;
                l.p1 = w * a + w;
                l.tw_row = g0 + len * a - w * a;
                // The first stage reads the row itself: p = c + w a is in[g0 + c + M a + t m].
                l.m = si == 0 ? st.m : w * reps;
                const C* from = si == 0 ? src + g0 + len * a - w * a : src;
                run_stage(st, l, from, dst, inverse);
            }
            src = dst;
        }
    });
    std::int64_t cols = split_width(big, 32);
    std::int64_t blocks = (big + cols - 1) / cols;
    parallel_for(blocks, [&](std::int64_t block) {
        std::int64_t c0 = block * cols;
        std::int64_t w = std::min(cols, big - c0);
        auto buf = workspace<C, kFftSlots + kPlanSlot + 2>(2 * len * w);
        columns(split, stages_.size(), big, mid + c0, big, out + c0, big, w, inverse, buf, scale);
    });
}

template <class T>
void Plan<T>::execute(const C* in, C* out, bool inverse, C* work, std::int64_t count,
                      T scale) const {
    if (!bluestein_ && n_ > 1) {
        // The scale rides on the last stage.
        if (split_ > 0 && count == 1) {
            split_row(in, out, inverse, work, scale);
        } else {
            stockham(in, count, out, count, count, inverse, work, scale);
        }
        return;
    }
    execute_strided(in, count, out, count, count, inverse, work, scale);
}

template <class T>
void Plan<T>::execute_strided(const C* in, std::int64_t in_stride, C* out, std::int64_t out_stride,
                              std::int64_t count, bool inverse, C* work, T scale) const {
    std::int64_t n = n_;
    if (n == 0 || count == 0) {
        return;
    }
    if (n == 1) {
        for (std::int64_t b = 0; b < count; ++b) {
            out[b] = scale != T(1) ? in[b] * scale : in[b];
        }
        return;
    }
    if (!bluestein_) {
        // The scale rides on the last stage.
        if (split_ > 0 && count == 1 && in_stride == 1 && out_stride == 1) {
            split_row(in, out, inverse, work, scale);
            return;
        }
        stockham(in, in_stride, out, out_stride, count, inverse, work, scale);
        return;
    }
    // Bluestein: X_j = w_j sum_k (x_k w_k) conj(w_(j-k)), a circular convolution of m points.
    // The elementwise passes over a single row run in parallel ranges (each value alone).
    std::int64_t m = m_;
    C* a = work;
    C* fa = work + m * count;
    C* inner_work = work + 2 * m * count;
    auto ranges = [&](std::int64_t length, auto f) {
        if (count == 1) {
            detail::each_range(length, f);
        } else {
            f(std::int64_t{0}, length);
        }
    };
    ranges(m, [&](std::int64_t k0, std::int64_t k1) {
        for (std::int64_t k = k0; k < std::min(k1, n); ++k) {
            C w = chirp_[static_cast<std::size_t>(k)];
            const C* x = in + k * in_stride;
            C* to = a + k * count;
            for (std::int64_t b = 0; b < count; ++b) {
                C xk = inverse ? std::conj(x[b]) : x[b];
                to[b] = mul(xk, w);
            }
        }
        if (k1 > n) {
            std::fill(a + std::max(k0, n) * count, a + k1 * count, C(0));
        }
    });
    inner_->execute(a, fa, false, inner_work, count);
    ranges(m, [&](std::int64_t k0, std::int64_t k1) {
        for (std::int64_t k = k0; k < k1; ++k) {
            C w = kernel_[static_cast<std::size_t>(k)];
            for (std::int64_t b = k * count; b < (k + 1) * count; ++b) {
                fa[b] = mul(fa[b], w);
            }
        }
    });
    inner_->execute(fa, a, true, inner_work, count);
    // The inverse of length m divided by m, then the caller's scale: two roundings, as by a
    // pass over the result.
    T unscale = T(1) / static_cast<T>(m);
    ranges(n, [&](std::int64_t j0, std::int64_t j1) {
        for (std::int64_t j = j0; j < j1; ++j) {
            C w = chirp_[static_cast<std::size_t>(j)];
            const C* from = a + j * count;
            C* y = out + j * out_stride;
            for (std::int64_t b = 0; b < count; ++b) {
                C v = mul(from[b], w) * unscale;
                if (scale != T(1)) {
                    v *= scale;
                }
                y[b] = inverse ? std::conj(v) : v;
            }
        }
    });
}

template <class T>
std::int64_t Plan<T>::strided_work_size() const {
    return bluestein_ ? work_ : 2 * n_;
}

template <class T>
std::shared_ptr<const Plan<T>> plan(std::int64_t n) {
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        auto it = cache<T>().find(n);
        if (it != cache<T>().end()) {
            return it->second;
        }
    }
    // Built outside the lock: a Bluestein plan asks for its inner plan.
    auto made = std::make_shared<const Plan<T>>(n);
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto [it, inserted] = cache<T>().emplace(n, made);
    return it->second;
}

template <class T>
template <int... R>
void RealPlan<T>::split_forward(const RealPlan& rp, const T* in, std::int64_t in_row, C* out,
                                std::int64_t out_row, T scale) {
    // The steps of forward for one row (count 1), on kRowGroup rows in the lanes: the packed
    // values z_j, the stages of the complex plan of length h, then the separation.
    using V = Split<T>;
    constexpr int L = V::L;
    constexpr int radices[] = {R...};
    constexpr std::size_t k = sizeof...(R);
    constexpr std::int64_t h = (std::int64_t{1} * ... * R);
    using E = typename V::E;
    V buffer[2][h];
    if constexpr (L == 2) {
        for (std::int64_t j = 0; j < h; ++j) {
            E a;
            E b;
            std::memcpy(&a, in + 2 * j, sizeof(E));
            std::memcpy(&b, in + in_row + 2 * j, sizeof(E));
            buffer[0][j] = {__builtin_shufflevector(a, b, 0, 2),
                            __builtin_shufflevector(a, b, 1, 3)};
        }
    } else {
        // Two values of each of the four rows, transposed.
        for (std::int64_t j = 0; j < h; j += 2) {
            E r[4];
            for (int l = 0; l < 4; ++l) {
                std::memcpy(&r[l], in + l * in_row + 2 * j, sizeof(E));
            }
            E t0 = __builtin_shufflevector(r[0], r[1], 0, 4, 1, 5);
            E t1 = __builtin_shufflevector(r[0], r[1], 2, 6, 3, 7);
            E t2 = __builtin_shufflevector(r[2], r[3], 0, 4, 1, 5);
            E t3 = __builtin_shufflevector(r[2], r[3], 2, 6, 3, 7);
            buffer[0][j] = {__builtin_shufflevector(t0, t2, 0, 1, 4, 5),
                            __builtin_shufflevector(t0, t2, 2, 3, 6, 7)};
            buffer[0][j + 1] = {__builtin_shufflevector(t1, t3, 0, 1, 4, 5),
                                __builtin_shufflevector(t1, t3, 2, 3, 6, 7)};
        }
    }
    const auto& stages = rp.complex_->stages_;
    auto step = [&]<std::size_t I>() {
        constexpr std::int64_t s = [] {
            std::int64_t p = 1;
            for (std::size_t i = 0; i < I; ++i) {
                p *= radices[i];
            }
            return p;
        }();
        constexpr int r = radices[I];
        split_stage<false, r, s, h / (s * r)>(buffer[I % 2], buffer[(I + 1) % 2],
                                              stages[I].twiddle.data());
    };
    [&]<std::size_t... I>(std::index_sequence<I...>) {
        (step.template operator()<I>(), ...);
    }(std::make_index_sequence<k>{});
    const V* z = buffer[k % 2];
    auto put = [&](std::int64_t i, V x) {
        if constexpr (L == 2) {
            E a = __builtin_shufflevector(x.re, x.im, 0, 2);
            E b = __builtin_shufflevector(x.re, x.im, 1, 3);
            std::memcpy(out + i, &a, sizeof(E));
            std::memcpy(out + out_row + i, &b, sizeof(E));
        } else {
            E lo = __builtin_shufflevector(x.re, x.im, 0, 4, 1, 5);
            E hi = __builtin_shufflevector(x.re, x.im, 2, 6, 3, 7);
            std::memcpy(out + i, &lo, sizeof(C));
            std::memcpy(out + out_row + i, reinterpret_cast<const char*>(&lo) + sizeof(C),
                        sizeof(C));
            std::memcpy(out + 2 * out_row + i, &hi, sizeof(C));
            std::memcpy(out + 3 * out_row + i, reinterpret_cast<const char*>(&hi) + sizeof(C),
                        sizeof(C));
        }
    };
    const bool scaled = scale != T(1);
    V first{z[0].re + z[0].im, E{}};
    V last{z[0].re - z[0].im, E{}};
    put(0, scaled ? first * scale : first);
    put(h, scaled ? last * scale : last);
    // separate, part by part.
    for (std::int64_t i = 1; i <= h / 2; ++i) {
        std::int64_t j = h - i;
        C w = rp.twiddle_[static_cast<std::size_t>(i)];
        V a = z[i];
        V b{z[j].re, -z[j].im};
        V ha = a * T(0.5);
        V hb = b * T(0.5);
        V e = ha + hb;
        V d = ha - hb;
        E second_re = d.re * w.imag();
        E second_im = d.re * -w.real();
        V wo{__builtin_elementwise_fma(d.im, E{} + w.real(), second_re),
             __builtin_elementwise_fma(d.im, E{} + w.imag(), second_im)};
        V vk = e + wo;
        put(i, scaled ? vk * scale : vk);
        if (j != i) {
            V dif = e - wo;
            V vj{dif.re, -dif.im};
            put(j, scaled ? vj * scale : vj);
        }
    }
}

template <class T>
typename RealPlan<T>::Rows RealPlan<T>::rows_for(const std::vector<std::int64_t>& radices) {
    using F = std::vector<std::int64_t>;
    if (radices == F{2}) {
        return &split_forward<2>;
    }
    if (radices == F{4}) {
        return &split_forward<4>;
    }
    if (radices == F{8}) {
        return &split_forward<8>;
    }
    if (radices == F{4, 4}) {
        return &split_forward<4, 4>;
    }
    if (radices == F{8, 4}) {
        return &split_forward<8, 4>;
    }
    if (radices == F{8, 8}) {
        return &split_forward<8, 8>;
    }
    if (radices == F{4, 8, 4}) {
        return &split_forward<4, 8, 4>;
    }
    if (radices == F{8, 8, 4}) {
        return &split_forward<8, 8, 4>;
    }
    return nullptr;
}

template <class T>
RealPlan<T>::RealPlan(std::int64_t n) : n_(n) {
    if (n % 2 == 1) {
        complex_ = plan<T>(n);
        work_ = n + complex_->work_size();
        return;
    }
    std::int64_t h = n / 2;
    complex_ = plan<T>(h);
    twiddle_.resize(static_cast<std::size_t>(h + 1));
    for (std::int64_t k = 0; k <= h; ++k) {
        twiddle_[static_cast<std::size_t>(k)] = narrow<T>(unit_root(k, n));
    }
    // The packed input and the packed output of the half-length transform, then its workspace.
    work_ = 2 * h + complex_->work_size();
    if (!complex_->bluestein_ && complex_->split_ == 0) {
        std::vector<std::int64_t> radices;
        for (const auto& st : complex_->stages_) {
            radices.push_back(st.radix);
        }
        rows_ = rows_for(radices);
    }
}

template <class T>
void RealPlan<T>::forward(const T* in, C* out, C* work, std::int64_t count, T scale) const {
    std::int64_t n = n_;
    if (n % 2 == 1) {
        for (std::int64_t i = 0; i < n * count; ++i) {
            work[i] = C(in[i], T(0));
        }
        complex_->execute(work, work, false, work + n * count, count, scale);
        std::copy(work, work + (n / 2 + 1) * count, out);
        return;
    }
    // z_j = x_(2j) + i x_(2j+1); with Z its transform of length h, the even and odd halves are
    // E_k = (Z_k + conj Z_(h-k)) / 2 and O_k = (Z_k - conj Z_(h-k)) / 2i, X_k = E_k + w^k O_k.
    // A single row is read as complex values in place; columns are packed first.
    std::int64_t h = n / 2;
    const C* z = reinterpret_cast<const C*>(in);
    if (count > 1) {
        for (std::int64_t j = 0; j < h; ++j) {
            const T* even = in + 2 * j * count;
            const T* odd = even + count;
            for (std::int64_t c = 0; c < count; ++c) {
                work[j * count + c] = C(even[c], odd[c]);
            }
        }
        z = work;
    }
    complex_->execute(z, out, false, work + 2 * h * count, count);
    // The scale is applied as each value is written, after the separation.
    for (std::int64_t c = 0; c < count; ++c) {
        C z0 = out[c];
        C first(z0.real() + z0.imag(), T(0));
        C last(z0.real() - z0.imag(), T(0));
        out[c] = scale != T(1) ? first * scale : first;
        out[h * count + c] = scale != T(1) ? last * scale : last;
    }
    // The pairs k, h - k are independent: a long single row separates them in parallel ranges.
    detail::each_range(count == 1 ? h / 2 : 0, [&](std::int64_t lo, std::int64_t hi) {
        separate(out, lo + 1, hi + 1, h, count, scale);
    });
    if (count > 1) {
        separate(out, 1, h / 2 + 1, h, count, scale);
    }
}

template <class T>
void RealPlan<T>::separate(C* out, std::int64_t k0, std::int64_t k1, std::int64_t h,
                           std::int64_t count, T scale) const {
    // One complex value per vector (re, im), with the roundings of the complex arithmetic: the
    // halves and their sums round separately, and o w = (d / i) w rounds as mul does, the
    // second product of each part before the fused first.
    using E = typename Pack<T, 1>::E;
    const E conj{T(1), T(-1)};
    auto run = [&]<bool Sc>() {
        for (std::int64_t k = k0; k < k1; ++k) {
            std::int64_t j = h - k;
            C w = twiddle_[static_cast<std::size_t>(k)];
            const E wv{w.real(), w.imag()};
            const E wq{w.imag(), -w.real()};
            C* xk = out + k * count;
            C* xj = out + j * count;
            for (std::int64_t c = 0; c < count; ++c) {
                E a = Pack<T, 1>::load(xk + c).v;
                E b = Pack<T, 1>::load(xj + c).v * conj;
                // Halved before the sum: a + b overflows for finite spectra near the largest
                // value.
                E ha = a * T(0.5);
                E hb = b * T(0.5);
                E e = ha + hb;
                E d = ha - hb;
                // o = d / i = (im d, -re d); o w = (im d re w + re d im w,
                // im d im w - re d re w).
                E dre = __builtin_shufflevector(d, d, 0, 0);
                E dim = __builtin_shufflevector(d, d, 1, 1);
                E second = dre * wq;
                E wo = __builtin_elementwise_fma(dim, wv, second);
                E vk = e + wo;
                if constexpr (Sc) {
                    vk = vk * scale;
                }
                store(xk + c, Pack<T, 1>{vk});
                // E_(h-k) = conj E_k, O_(h-k) = conj O_k and w^(h-k) = -conj w^k.
                if (j != k) {
                    E vj = (e - wo) * conj;
                    if constexpr (Sc) {
                        vj = vj * scale;
                    }
                    store(xj + c, Pack<T, 1>{vj});
                }
            }
        }
    };
    if (scale != T(1)) {
        run.template operator()<true>();
    } else {
        run.template operator()<false>();
    }
}

template <class T>
void RealPlan<T>::inverse(const C* in, T* out, C* work, std::int64_t count, T scale) const {
    std::int64_t n = n_;
    if (n % 2 == 1) {
        std::int64_t h = n / 2;
        for (std::int64_t c = 0; c < count; ++c) {
            work[c] = C(in[c].real(), T(0));
        }
        for (std::int64_t k = 1; k <= h; ++k) {
            for (std::int64_t c = 0; c < count; ++c) {
                work[k * count + c] = in[k * count + c];
                work[(n - k) * count + c] = std::conj(in[k * count + c]);
            }
        }
        complex_->execute(work, work, true, work + n * count, count, scale);
        for (std::int64_t i = 0; i < n * count; ++i) {
            out[i] = work[i].real();
        }
        return;
    }
    // Z_k = (X_k + conj X_(h-k)) + i (X_k - conj X_(h-k)) conj(w^k), whose inverse transform of
    // length h is n (x_(2j) + i x_(2j+1)): written straight into a single real row, unpacked
    // for columns.
    std::int64_t h = n / 2;
    auto combine = [&](std::int64_t k0, std::int64_t k1) {
        for (std::int64_t k = k0; k < k1; ++k) {
            C w = std::conj(twiddle_[static_cast<std::size_t>(k)]);
            for (std::int64_t c = 0; c < count; ++c) {
                C a = k == 0 ? C(in[c].real(), T(0)) : in[k * count + c];
                C b =
                    std::conj(k == 0 ? C(in[h * count + c].real(), T(0)) : in[(h - k) * count + c]);
                C d = mul(a - b, w);
                work[k * count + c] = (a + b) + C(-d.imag(), d.real());
            }
        }
    };
    if (count == 1) {
        detail::each_range(h, combine);
    } else {
        combine(0, h);
    }
    if (count == 1) {
        complex_->execute(work, reinterpret_cast<C*>(out), true, work + 2 * h, 1, scale);
        return;
    }
    C* z = work + h * count;
    complex_->execute(work, z, true, work + 2 * h * count, count, scale);
    for (std::int64_t j = 0; j < h; ++j) {
        T* even = out + 2 * j * count;
        T* odd = even + count;
        for (std::int64_t c = 0; c < count; ++c) {
            even[c] = z[j * count + c].real();
            odd[c] = z[j * count + c].imag();
        }
    }
}

template <class T>
std::shared_ptr<const RealPlan<T>> real_plan(std::int64_t n) {
    static std::mutex mutex;
    static std::map<std::int64_t, std::shared_ptr<const RealPlan<T>>> cached;
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = cached.find(n);
        if (it != cached.end()) {
            return it->second;
        }
    }
    auto made = std::make_shared<const RealPlan<T>>(n);
    std::lock_guard<std::mutex> lock(mutex);
    return cached.emplace(n, made).first->second;
}

template class Plan<float>;
template class Plan<double>;
template std::shared_ptr<const Plan<float>> plan<float>(std::int64_t);
template std::shared_ptr<const Plan<double>> plan<double>(std::int64_t);

} // namespace pyst::fft

namespace pyst::fft {
template class RealPlan<float>;
template class RealPlan<double>;
template std::shared_ptr<const RealPlan<float>> real_plan<float>(std::int64_t);
template std::shared_ptr<const RealPlan<double>> real_plan<double>(std::int64_t);
} // namespace pyst::fft
