// SPDX-License-Identifier: MIT
/**
 * @file
 * Entry point of the `pystat._core` extension module.
 */

#include <cstdlib>

#include <nanobind/nanobind.h>

#include "bind/bindings.hpp"
#include "bind/call.hpp"
#include "bind/convert.hpp"
#include "probe/probe.hpp"

namespace nb = nanobind;

namespace pyst::bind {

void bind_probe(nb::module_& m) {
    def(
        m, "_probe_erf",
        [](nb::handle x) { return pyst::probe::erf(float_arg(x, "_probe_erf", "x")); },
        nb::arg("x"), "Internal probe kernel used to exercise the test and measurement tools.");
    def(
        m, "_probe_parallel_sum",
        [](nb::handle n, nb::handle block) {
            return pyst::probe::parallel_sum(index_arg(n, "_probe_parallel_sum", "n"),
                                             index_arg(block, "_probe_parallel_sum", "block"));
        },
        nb::arg("n"), nb::arg("block"),
        "Internal probe: a parallel sum whose result must not depend on the thread count.");
    def(
        m, "_probe_parallel_raise",
        [](nb::handle n_blocks, nb::handle failing) {
            pyst::probe::parallel_raise(index_arg(n_blocks, "_probe_parallel_raise", "n_blocks"),
                                        index_arg(failing, "_probe_parallel_raise", "failing"));
        },
        nb::arg("n_blocks"), nb::arg("failing"),
        "Internal probe: a parallel loop in which one block raises.");
    def(
        m, "_probe_warn",
        [](nb::handle count, nb::handle total) {
            WarningFlags flags;
            flags.add(Warning::Cast, index_arg(count, "_probe_warn", "count"));
            flags.total = index_arg(total, "_probe_warn", "total");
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
    pyst::bind::bind_probe(m);
}
