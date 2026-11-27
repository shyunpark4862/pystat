// SPDX-License-Identifier: MIT
/**
 * @file
 * Indexing with integer arrays and boolean masks.
 */

#pragma once

#include <nanobind/nanobind.h>

#include "array/ndarray.hpp"

namespace pyst::bind {

namespace nb = nanobind;

/** True when `key` contains a pystat.ndarray (an integer array or a boolean mask). */
bool has_array_index(nb::handle key);

/**
 * Gather the elements that `key` selects into a new array.
 *
 * Basic parts (ints, slices, None, ...) apply first. Index arrays broadcast together; their
 * shape replaces the axes they index, at the position of those axes when they are adjacent and
 * in front otherwise. A boolean mask of k dimensions selects along k axes.
 */
NDArray gather(const NDArray& a, nb::handle key);

/** Scatter `value` into the elements `key` selects; with repeated indices the last one wins. */
void scatter(const NDArray& a, nb::handle key, nb::handle value);

} // namespace pyst::bind
