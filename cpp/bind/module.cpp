// SPDX-License-Identifier: MIT
/**
 * @file
 * Entry point of the `pystat._core` extension module.
 */

#include <cstdlib>

#include <nanobind/nanobind.h>

#include "bind/bindings.hpp"
#include "bind/call.hpp"

namespace nb = nanobind;

NB_MODULE(_core, m) {
    m.doc() = "Compiled core of pystat.";

    // Reference-leak reports at shutdown are only meaningful in a clean process: test runners and
    // tracebacks keep objects alive until after the check. tests/test_leaks.py enables them.
    if (std::getenv("PYSTAT_LEAK_WARNINGS") == nullptr) {
        nb::set_leak_warnings(false);
    }

    pyst::bind::def(
        m, "_build_info",
        [] {
            nb::dict info;
            info["compiler"] = __VERSION__;
            info["cplusplus"] = static_cast<long>(__cplusplus);
            info["build_type"] = PYSTAT_BUILD_TYPE;
            info["sanitized"] = PYSTAT_SANITIZED != 0;
            return info;
        },
        "Return a dictionary that describes how the extension module was compiled.");

    pyst::bind::bind_base(m);
    pyst::bind::bind_array(m);
    pyst::bind::bind_elementwise(m);
    pyst::bind::bind_reduce(m);
    pyst::bind::bind_shape(m);
    pyst::bind::bind_sort(m);
    pyst::bind::bind_strings(m);
    pyst::bind::bind_random(m);
    pyst::bind::bind_special(m);
    pyst::bind::bind_linalg(m);
    pyst::bind::bind_fft(m);
    pyst::bind::bind_sparse(m);
}
