// SPDX-License-Identifier: MIT
/**
 * @file
 * Entry point of the `pystat._core` extension module.
 */

#include <cstdlib>

#include <nanobind/nanobind.h>

#include "bind/bindings.hpp"
#include "probe/probe.hpp"
#include "special/special.hpp"

namespace nb = nanobind;

namespace pyst::bind {

void bind_probe(nb::module_& m) {
    m.def("_probe_erf", &pyst::probe::erf, nb::arg("x"),
          "Internal probe kernel used to exercise the test and measurement tools.");
    m.def("_probe_parallel_sum", &pyst::probe::parallel_sum, nb::arg("n"), nb::arg("block"),
          "Internal probe: a parallel sum whose result must not depend on the thread count.");
    m.def("_probe_parallel_raise", &pyst::probe::parallel_raise, nb::arg("n_blocks"),
          nb::arg("failing"), "Internal probe: a parallel loop in which one block raises.");
    m.def(
        "_probe_warn",
        [](std::int64_t count, std::int64_t total) {
            WarningFlags flags;
            flags.add(Warning::Cast, count);
            flags.total = total;
            std::array<WarningText, kNumWarnings> text{};
            text[0] = {"values had a fractional part", "and were truncated toward zero"};
            emit_warnings("_probe_warn", flags, text);
        },
        nb::arg("count"), nb::arg("total"), "Internal probe: emit one CastWarning.");
}

} // namespace pyst::bind

NB_MODULE(_core, m) {
    m.doc() = "Compiled core of pystat.";

    // Reference-leak reports at shutdown are only meaningful in a clean process: test runners and
    // tracebacks keep objects alive until after the check. tests/test_leaks.py enables them.
    if (std::getenv("PYSTAT_LEAK_WARNINGS") == nullptr) {
        nb::set_leak_warnings(false);
    }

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

    pyst::bind::bind_base(m);
    pyst::bind::bind_array(m);
    pyst::bind::bind_elementwise(m);
    pyst::bind::bind_reduce(m);
    pyst::bind::bind_shape(m);
    pyst::bind::bind_sort(m);
    pyst::bind::bind_strings(m);
    pyst::bind::bind_random(m);
    pyst::bind::bind_special(m);
    {
        // A Python float inside erf's guaranteed domain skips the general call: the same kernel
        // on one element, as the general call runs it; others warn there.
        nb::module_ special = m.attr("special");
        pyst::bind::add_scalar_path(special, "erf", "(x, *, out=None)", [](double x, double& y) {
            pyst::special::DomainCount count;
            pyst::special::erf(&x, &y, 1, count);
            return count.outside == 0;
        });
    }
    pyst::bind::bind_linalg(m);
    pyst::bind::bind_fft(m);
    pyst::bind::bind_sparse(m);
    pyst::bind::bind_probe(m);
}
