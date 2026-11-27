// SPDX-License-Identifier: MIT
/**
 * @file
 * Entry point of the `pystat._core` extension module.
 */

#include <nanobind/nanobind.h>

namespace nb = nanobind;

NB_MODULE(_core, m) {
    m.doc() = "Compiled core of pystat.";

    m.def(
        "_build_info",
        [] {
            nb::dict info;
            info["compiler"] = __VERSION__;
            info["cplusplus"] = static_cast<long>(__cplusplus);
            info["build_type"] = PYSTAT_BUILD_TYPE;
            info["sanitized"] = PYSTAT_SANITIZED != 0;
            return info;
        },
        "Return a dictionary that describes how the extension module was compiled.");
}
