// SPDX-License-Identifier: MIT
/**
 * @file
 * Fill-reducing orderings (docs/design/sparse.md section 7): approximate minimum degree on a
 * symmetric pattern.
 */

#pragma once

#include <cstdint>
#include <vector>

namespace pyst::sparse {

/** A symmetric pattern without its diagonal: neighbours of each of n vertices, CSR-like, sorted
 * and distinct. */
struct Graph {
    std::int64_t n = 0;
    std::vector<std::int64_t> ptr; // n + 1
    std::vector<std::int32_t> adj; // each edge stored in both directions
};

/**
 * The approximate minimum degree ordering of `g` (Amestoy, Davis and Duff 1996): a quotient
 * graph with approximate external degrees, element absorption, supervariables and dense rows
 * ordered last. Returns perm with perm[k] = the vertex eliminated k-th. Deterministic.
 */
std::vector<std::int32_t> amd(const Graph& g);

/**
 * A column ordering for the factorization of the m x n matrix whose column j holds the rows
 * rowind[colptr[j] .. colptr[j+1]): minimum degree on the pattern of a^T a, with the rows as the
 * quotient graph's initial elements (the idea of COLAMD; Davis, Gilbert, Larimore and Ng 2004).
 */
std::vector<std::int32_t> colamd(std::int64_t m, std::int64_t n,
                                 const std::vector<std::int64_t>& colptr,
                                 const std::vector<std::int32_t>& rowind);

} // namespace pyst::sparse
