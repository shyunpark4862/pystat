# SPDX-License-Identifier: MIT
"""Golden cases of the infrastructure probe kernel."""

import math

import pystat


def cases():
    for x in (-6.0, -1.0, -0.0, 0.0, 1e-300, 0.5, 1.0, 6.0, math.inf, -math.inf, math.nan):
        yield f"erf({x!r})", lambda x=x: pystat._core._probe_erf(x)
    yield "erf('a')", lambda: pystat._core._probe_erf("a")
