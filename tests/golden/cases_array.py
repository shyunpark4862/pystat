# SPDX-License-Identifier: MIT
"""Golden cases of the top-level array functions."""

import math

import pystat as pyst


def cases():
    yield "array ints", lambda: pyst.array([[1, 2], [3, 4]])
    yield "array floats as float32", lambda: pyst.array([0.1, 1e30, -0.0], dtype=pyst.float32)
    yield "array complex", lambda: pyst.array([1 + 2j, math.nan])
    yield "array ragged", lambda: pyst.array([[1], [2, 3]])
    yield "zeros int32", lambda: pyst.zeros((2, 3), dtype=pyst.int32)
    yield "full complex", lambda: pyst.full((2,), 1j)
    yield "full uint8 wrap", lambda: pyst.full((1,), 300, dtype=pyst.uint8)
    yield "arange ints", lambda: pyst.arange(-3, 10, 4)
    yield "arange floats", lambda: pyst.arange(0.0, 1.0, 0.1)
    yield "linspace", lambda: pyst.linspace(-1.0, 1.0, 9)
    yield "linspace no endpoint", lambda: pyst.linspace(0.0, 1.0, 3, endpoint=False)
    yield "eye offset", lambda: pyst.eye(3, 4, k=-1, dtype=pyst.int64)
    yield "astype float to int", lambda: pyst.array([2.5, -1e300, math.nan]).astype(pyst.int32)
    yield "astype narrowing", lambda: pyst.arange(250, 260).astype(pyst.uint8)
    yield "transpose view", lambda: pyst.arange(6).reshape((2, 3)).T
    yield "slice view", lambda: pyst.arange(10)[8:1:-3]
    yield "repr", lambda: repr(pyst.array([[1.5, -2.0], [1e-7, 3.0]]))
    yield from elementwise_cases()


def elementwise_cases():
    x = pyst.array([-2.5, -0.0, 0.5, 3.0, math.inf, math.nan])
    i = pyst.array([-7, -1, 0, 5, 2**62], dtype=pyst.int64)
    yield "add int wrap", lambda: i * 4
    yield "floor div ints", lambda: i // pyst.array([2, -3, 4, -5, 7])
    yield "mod ints", lambda: i % pyst.array([2, -3, 4, -5, 7])
    yield "floor div floats", lambda: x // 2.0
    yield "mod floats", lambda: x % -1.5
    yield "true divide ints", lambda: i / 3
    yield "power", lambda: pyst.array([2.0, -1.5]) ** pyst.array([0.5, 3.0])
    yield "compare", lambda: x < 1.0
    yield "exp", lambda: pyst.exp(x)
    yield "log", lambda: pyst.log(x)
    yield "sqrt complex", lambda: pyst.sqrt(pyst.array([-1 + 0j, 3 + 4j, -2j]))
    yield "rint", lambda: pyst.rint(pyst.array([0.5, 1.5, -2.5]))
    yield "round 2", lambda: round(pyst.array([2.675, 1.005, -0.125]), 2)
    yield "maximum omit", lambda: pyst.maximum(x, 0.0, nan="omit")
    yield "bit_count", lambda: pyst.bit_count(i)
    yield "zero division", lambda: i // 0
