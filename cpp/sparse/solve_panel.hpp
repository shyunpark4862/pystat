// SPDX-License-Identifier: MIT
/**
 * @file
 * Kernels of the supernodal and multifrontal triangular solves with one right-hand side: the
 * rows below a dense column block, updated forward or reduced backward. Internal to cpp/sparse.
 *
 * Each kernel works on several columns at once, but every entry of the result receives the same
 * operations in the same order as a column-by-column sweep, so the blocking does not change the
 * bits.
 */

#pragma once

#include <cstdint>

#include "base/dtype.hpp"
#include "linalg/element.hpp"

namespace pyst::sparse::detail {

/** panel_forward on rows [r0, nb) in chunks of R rows, with P columns (p when P is 0). */
template <bool Direct, std::int64_t R, std::int64_t P, class T, class B>
std::int64_t panel_forward_rows(std::int64_t r0, std::int64_t nb, std::int64_t p, const T* l,
                                std::int64_t ld, const B* v, const std::int32_t* idx, B* y) {
    std::int64_t cols = P > 0 ? P : p;
    std::int64_t r = r0;
    for (; r + R <= nb; r += R) {
        B acc[R];
        for (std::int64_t q = 0; q < R; ++q) {
            acc[q] = Direct ? y[idx[r + q]] : B{};
        }
        for (std::int64_t c = 0; c < cols; ++c) {
            const T* lc = l + c * ld + r;
            B vc = v[c];
            for (std::int64_t q = 0; q < R; ++q) {
                if constexpr (Direct) {
                    acc[q] -= widen<B>(lc[q]) * vc;
                } else {
                    acc[q] += widen<B>(lc[q]) * vc;
                }
            }
        }
        for (std::int64_t q = 0; q < R; ++q) {
            if constexpr (Direct) {
                y[idx[r + q]] = acc[q];
            } else {
                y[idx[r + q]] -= acc[q];
            }
        }
    }
    return r;
}

/** panel_forward with P columns (p when P is 0). */
template <bool Direct, std::int64_t P, class T, class B>
void panel_forward_cols(std::int64_t nb, std::int64_t p, const T* l, std::int64_t ld, const B* v,
                        const std::int32_t* idx, B* y) {
    std::int64_t r = panel_forward_rows<Direct, 8, P>(0, nb, p, l, ld, v, idx, y);
    r = panel_forward_rows<Direct, 4, P>(r, nb, p, l, ld, v, idx, y);
    r = panel_forward_rows<Direct, 2, P>(r, nb, p, l, ld, v, idx, y);
    panel_forward_rows<Direct, 1, P>(r, nb, p, l, ld, v, idx, y);
}

/**
 * The forward update of the rows below a block: for each r < nb, with c ascending,
 * y[idx[r]] -= l[r + c ld] v[c] when `Direct`, else t = sum of l[r + c ld] v[c] accumulated from
 * zero and then y[idx[r]] -= t. Blocks of one to four columns, the most common in sparse
 * factors, have their own unrolled loops.
 */
template <bool Direct, class T, class B>
void panel_forward(std::int64_t nb, std::int64_t p, const T* l, std::int64_t ld, const B* v,
                   const std::int32_t* idx, B* y) {
    switch (p) {
    case 1:
        panel_forward_cols<Direct, 1>(nb, p, l, ld, v, idx, y);
        break;
    case 2:
        panel_forward_cols<Direct, 2>(nb, p, l, ld, v, idx, y);
        break;
    case 3:
        panel_forward_cols<Direct, 3>(nb, p, l, ld, v, idx, y);
        break;
    case 4:
        panel_forward_cols<Direct, 4>(nb, p, l, ld, v, idx, y);
        break;
    default:
        panel_forward_cols<Direct, 0>(nb, p, l, ld, v, idx, y);
        break;
    }
}

/**
 * The backward reductions of the rows below a block: s[c] = sum over r < nb of
 * conj(l[r + c ld]) x[r] for c < p, with x[r] = load(r), each in four partial sums by r mod 4
 * combined as (s0 + s1) + (s2 + s3).
 */
template <class T, class B, class Load>
void panel_dots(std::int64_t nb, std::int64_t p, const T* l, std::int64_t ld, Load load, B* s) {
    using linalg::detail::conj_of;
    constexpr std::int64_t kCols = 4;
    std::int64_t c = 0;
    for (; c + kCols <= p; c += kCols) {
        B a[kCols][4] = {};
        const T* lc = l + c * ld;
        std::int64_t r = 0;
        for (; r + 4 <= nb; r += 4) {
            B x[4] = {load(r), load(r + 1), load(r + 2), load(r + 3)};
            for (std::int64_t j = 0; j < kCols; ++j) {
                for (std::int64_t q = 0; q < 4; ++q) {
                    a[j][q] += widen<B>(conj_of(lc[j * ld + r + q])) * x[q];
                }
            }
        }
        for (; r < nb; ++r) {
            B x = load(r);
            for (std::int64_t j = 0; j < kCols; ++j) {
                a[j][0] += widen<B>(conj_of(lc[j * ld + r])) * x;
            }
        }
        for (std::int64_t j = 0; j < kCols; ++j) {
            s[c + j] = (a[j][0] + a[j][1]) + (a[j][2] + a[j][3]);
        }
    }
    for (; c < p; ++c) {
        const T* lc = l + c * ld;
        B a[4] = {};
        std::int64_t r = 0;
        for (; r + 4 <= nb; r += 4) {
            for (std::int64_t q = 0; q < 4; ++q) {
                a[q] += widen<B>(conj_of(lc[r + q])) * load(r + q);
            }
        }
        for (; r < nb; ++r) {
            a[0] += widen<B>(conj_of(lc[r])) * load(r);
        }
        s[c] = (a[0] + a[1]) + (a[2] + a[3]);
    }
}

/**
 * The backward sweep of one block with p pivot columns over x, its nf rows gathered (the pivot
 * rows first; the rows below are final): x[c] for c < p, last column first, becomes
 * finish(c, x[c], a) with a = sum over the rows i below c's pivot of conj(l[i + c ld]) x[i].
 *
 * The columns go in groups of four from the last one: panel_dots reduces a group over the rows
 * below it, then the group's own triangle adds the rest. A column's reduction thus waits only
 * for the four columns after it, and every read of l runs down a column. With psize (LDL^H), a
 * 2 x 2 pivot stays in one group and its first column skips the second's row.
 */
template <class T, class B, class Finish>
void panel_backward(std::int64_t nf, std::int64_t p, const T* l, std::int64_t ld, B* x,
                    const std::uint8_t* psize, B* s, Finish finish) {
    using linalg::detail::conj_of;
    std::int64_t hi = p;
    while (hi > 0) {
        std::int64_t lo = hi > 4 ? hi - 4 : 0;
        if (psize != nullptr && lo > 0 && psize[lo] == 0) {
            --lo;
        }
        panel_dots(
            nf - hi, hi - lo, l + lo * ld + hi, ld, [&](std::int64_t r) { return x[hi + r]; }, s);
        for (std::int64_t c = hi - 1; c >= lo; --c) {
            const T* lc = l + c * ld;
            B a = s[c - lo];
            std::int64_t first = c + (psize != nullptr && psize[c] == 2 ? 2 : 1);
            for (std::int64_t i = first; i < hi; ++i) {
                a += widen<B>(conj_of(lc[i])) * x[i];
            }
            x[c] = finish(c, x[c], a);
        }
        hi = lo;
    }
}

} // namespace pyst::sparse::detail
