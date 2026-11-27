# SPDX-License-Identifier: MIT
"""Benchmark of the infrastructure probe kernel."""

import math

from benchkit import Case

import pystat


def cases() -> list[Case]:
    return [
        Case(
            name="erf scalar",
            sizes=[1],
            setup=lambda size: 0.5,
            impls={
                "pystat": lambda x: lambda: pystat._core._probe_erf(x),
                "math": lambda x: lambda: math.erf(x),
            },
            reasons={"math": "the standard library's scalar error function"},
        )
    ]
