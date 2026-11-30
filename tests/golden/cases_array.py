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
    yield "arange ints", lambda: pyst.arange(-3, 10, step=4)
    yield "arange floats", lambda: pyst.arange(0.0, 1.0, step=0.1)
    yield "linspace", lambda: pyst.linspace(-1.0, 1.0, 9)
    yield "linspace no endpoint", lambda: pyst.linspace(0.0, 1.0, 3, endpoint=False)
    yield "eye offset", lambda: pyst.eye(3, m=4, k=-1, dtype=pyst.int64)
    yield "astype float to int", lambda: pyst.array([2.5, -1e300, math.nan]).astype(pyst.int32)
    yield "astype narrowing", lambda: pyst.arange(250, 260).astype(pyst.uint8)
    yield "transpose view", lambda: pyst.arange(0, 6).reshape((2, 3)).T
    yield "slice view", lambda: pyst.arange(0, 10)[8:1:-3]
    yield "asarray unaligned", lambda: pyst.asarray(memoryview(bytes(range(17)))[1:].cast("i"))
    yield "repr", lambda: repr(pyst.array([[1.5, -2.0], [1e-7, 3.0]]))
    yield from elementwise_cases()
    yield from reduction_cases()
    yield from shape_cases()
    yield from sort_cases()
    yield from indexing_cases()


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
    yield from complex_power_cases()
    yield "compare", lambda: x < 1.0
    yield "exp", lambda: pyst.exp(x)
    yield "log", lambda: pyst.log(x)
    yield "sqrt complex", lambda: pyst.sqrt(pyst.array([-1 + 0j, 3 + 4j, -2j]))
    yield "rint", lambda: pyst.rint(pyst.array([0.5, 1.5, -2.5]))
    yield "round 2", lambda: round(pyst.array([2.675, 1.005, -0.125]), 2)
    yield "maximum omit", lambda: pyst.maximum(x, 0.0, nan="omit")
    yield "bit_count", lambda: pyst.bit_count(i)
    yield "zero division", lambda: i // 0
    yield from complex_inverse_cases()


def complex_power_cases():
    inf, nan = math.inf, math.nan
    bases = [0.5 + 0.25j, -3.0 + 1e-20j, 2.0 + 0j, -0.0 + 1.5j, 1e-300 + 1e-300j, 1e300 - 1e299j]
    bases += [1.0 + 1e-9j, 0j, complex(inf, nan), complex(nan, 1.0)]
    exponents = [2.0, -3.0, 0.5, 1.5 + 0.5j, -0.25j, 64.0, 700.0 + 1e-3j, 1e8 + 0j, 0j]
    for dtype in (pyst.complex128, pyst.complex64):
        # complex64 keeps to its range, where the conversion does not warn.
        kept = bases if dtype == pyst.complex128 else [b for b in bases if not 0 < abs(b) < 1e-30]
        kept = [b for b in kept if dtype == pyst.complex128 or not abs(b) > 1e30]
        z = pyst.array([b for b in kept for _ in exponents], dtype=dtype)
        w = pyst.array([e for _ in kept for e in exponents], dtype=dtype)
        yield f"power {dtype.name}", lambda z=z, w=w: z**w
        yield f"power {dtype.name} scalar exponent", lambda z=z: z**3
    # A sweep long enough to run on several threads.
    n = 200_003
    t = pyst.linspace(-3.0, 3.0, n)
    z = pyst.exp(t * 1j) * (t + 0.5)
    yield "power complex128 large", lambda: z ** (t + 0.25j)


def complex_inverse_cases():
    inf, nan = math.inf, math.nan
    values = [
        0.5 + 0.25j,
        -3.0 + 1e-20j,
        2.0 - 0.0j,
        complex(-2.0, 0.0),
        complex(-0.0, 1.5),
        1e-300 + 1e-300j,
        1e8 + 0j,
        -1e300 + 1e300j,
        complex(1.0, 0.0),
        complex(inf, nan),
        complex(-inf, 2.0),
        complex(nan, inf),
    ]
    for dtype in (pyst.complex128, pyst.complex64):
        for name in ("asin", "acos", "asinh", "acosh", "atan", "atanh", "sqrt"):
            yield (
                f"{name} {dtype.name}",
                lambda name=name, dtype=dtype: getattr(pyst, name)(pyst.array(values, dtype=dtype)),
            )


def reduction_cases():
    x = pyst.array([[1.5, -2.0, math.nan], [4.0, 0.25, 8.0]])
    i = pyst.arange(-5, 7).reshape((3, 4))
    yield "sum axis 0", lambda: pyst.sum(x, axis=0)
    yield "sum omit", lambda: pyst.sum(x, nan="omit")
    yield "mean ints", lambda: pyst.mean(i, axis=1)
    yield "var ddof", lambda: pyst.var(i, ddof=1)
    yield "std weights", lambda: pyst.std(pyst.arange(0, 5.0), weights=pyst.arange(1.0, 6.0))
    yield "prod wrap", lambda: pyst.prod(pyst.full((70,), 3))
    yield "argmax nan", lambda: pyst.argmax(x)
    yield "max omit axis", lambda: pyst.max(x, axis=1, nan="omit")
    yield "log_sum_exp", lambda: pyst.log_sum_exp(pyst.array([-1e3, 0.0, 1e3]))
    yield "softmax rows", lambda: pyst.softmax(i, axis=1)
    yield "cumsum floats", lambda: pyst.cumsum(pyst.linspace(0.0, 1.0, 11))
    yield "cummax nan", lambda: pyst.cummax(pyst.array([1.0, math.nan, 0.5]))
    yield "diff twice", lambda: pyst.diff(pyst.arange(0, 10) ** 2, n=2)
    yield "concat", lambda: pyst.concat([pyst.arange(0, 3), pyst.zeros(2)])
    yield "large sum", lambda: pyst.sum(pyst.linspace(-1.0, 3.0, 1_000_003))


def shape_cases():
    x = pyst.arange(0, 12).reshape((3, 4))
    yield "stack", lambda: pyst.stack([pyst.arange(0, 3), pyst.arange(0, 3.0)], axis=1)
    yield "roll last axis", lambda: pyst.roll(x, 5)
    yield "pad reflect 2d", lambda: pyst.pad(x, ((1, 1), (2, 0)), mode="reflect")
    yield "where", lambda: pyst.where(x % 3 == 0, x, -x)
    yield "clip", lambda: pyst.clip(pyst.linspace(-2.0, 2.0, 9), low=-1.0, high=1.5)
    yield "take along axis", lambda: pyst.take_along_axis(x, (x * 7) % 4, axis=1)
    yield "diagonal offset", lambda: pyst.diagonal(x, k=-1)
    yield "tril", lambda: pyst.tril(x, k=1)
    yield (
        "meshgrid xy",
        lambda: pyst.meshgrid((pyst.arange(0, 3), pyst.arange(0, 2.0)), indexing="xy"),
    )
    yield "repeat counts", lambda: pyst.repeat(pyst.arange(0, 4), pyst.array([3, 0, 1, 2]))


def sort_cases():
    x = pyst.array([2.5, math.nan, -1.0, 2.5, 0.0, -0.0])
    yield "sort", lambda: pyst.sort(x)
    yield "argsort stable", lambda: pyst.argsort(x)
    yield (
        "argsort keys",
        lambda: pyst.lexical_argsort((pyst.arange(0, 6) % 2, pyst.arange(0, 6) % 3)),
    )
    yield "unique factorize", lambda: pyst.unique(x, order="first", return_inverse=True)
    rows = pyst.array([[2.5, 0.0], [math.nan, 1.0], [2.5, -0.0], [-1.0, math.nan], [math.nan, 1.0]])
    yield (
        "unique axis 0",
        lambda: pyst.unique(
            rows, axis=0, return_indices=True, return_inverse=True, return_counts=True
        ),
    )
    yield (
        "unique axis 1 first",
        lambda: pyst.unique(rows.T, axis=1, order="first", return_inverse=True),
    )
    many = (pyst.arange(0, 300_000) * 7919 % 13).reshape((100_000, 3))
    yield "unique axis large", lambda: pyst.unique(many, axis=0, return_inverse=True)
    wide = (pyst.arange(0, 20_000) * 31 % 3).reshape((1000, 20)) * (1 + 1j)
    yield "unique axis wide complex", lambda: pyst.unique(wide, axis=0, return_counts=True)
    words = pyst.array([["b", "a"], ["a", "a long string here"], ["b", "a"]])
    yield "unique axis strings", lambda: pyst.unique(words, axis=0, return_inverse=True)
    yield "isin", lambda: pyst.isin(pyst.arange(0, 6), pyst.array([4.0, 1.0]))
    yield "hash", lambda: pyst.hash_values((pyst.arange(0, 4), x[:4]))
    yield "bincount weights", lambda: pyst.bincount(pyst.array([0, 3, 3]), weights=x[:3])
    yield "histogram", lambda: pyst.histogram(pyst.linspace(0.0, 1.0, 11), bins=3)
    # Large enough for the standard deviation and the quartiles to run in parallel blocks.
    sample = pyst.sin(pyst.arange(0, 200_000) * 0.618) * pyst.arange(0, 200_000) ** 0.5
    for rule in ("sturges", "fd", "scott"):
        yield f"histogram {rule}", lambda rule=rule: pyst.histogram(sample, bins=rule)
    points = pyst.stack((sample, pyst.cos(sample)), axis=1)
    yield (
        "histogram rules joint",
        lambda: pyst.histogram(points, bins=("fd", "scott"), range=((-100.0, 100.0), (0.0, 1.0))),
    )
    yield "quantiles", lambda: pyst.quantile(pyst.arange(0, 10.0), pyst.linspace(0.0, 1.0, 5))
    yield "median axis", lambda: pyst.median(pyst.arange(0, 12.0).reshape((3, 4)), axis=1)
    yield "isclose", lambda: pyst.isclose(x, x + 1e-12, equal_nan=True)


def indexing_cases():
    x = pyst.arange(0, 24).reshape((2, 3, 4))
    yield "gather pairs", lambda: x[pyst.array([1, 0]), :, pyst.array([3, 0])]
    yield "gather mask", lambda: x[x % 5 == 0]
    big = pyst.arange(0, 200_000) * 3
    order = (pyst.arange(0, 200_000) * 7919) % 200_000
    yield "gather large", lambda: big[order]
    yield "gather large mask", lambda: big[big % 7 < 3]
    yield "scatter repeated", lambda: _scatter(pyst.zeros((1000,)), order % 1000, big * 1.0)
    yield "scatter mask scalar", lambda: _scatter(big * 1.0, big % 3 == 0, -1.0)
    yield (
        "matmul floats",
        lambda: pyst.linspace(-1.0, 1.0, 12).reshape((3, 4)) @ pyst.arange(0, 8.0).reshape((4, 2)),
    )
    yield "matmul complex", lambda: pyst.array([[1 + 1j, 2]]) @ pyst.array([[1j], [3]])
    yield (
        "einsum batch",
        lambda: pyst.einsum("bij,bjk->bik", (x[:, :2, :2] * 1.0, x[:, :2, :2] * 0.5)),
    )
    # Ordered contractions of several operands (searched and greedy) and diagonals.
    m = pyst.linspace(-1.0, 1.0, 400).reshape((20, 20))
    v = pyst.linspace(0.5, 2.0, 20)
    yield "einsum three operands", lambda: pyst.einsum("ij,jk,k->i", (m, m * 0.25, v))
    chain = ",".join(f"{a}{b}" for a, b in zip("abcdefgh", "bcdefghi", strict=True)) + "->ai"
    yield "einsum eight operands", lambda: pyst.einsum(chain, tuple(m * (1 + t) for t in range(8)))
    yield "einsum trace", lambda: pyst.einsum("iij,jk->k", (x[:, :2, :2] * 0.1 + m[:2, :2], m[:2]))
    yield (
        "einsum ellipsis",
        lambda: pyst.einsum(
            "...ij,...jk->...ik", (x[:, :2, :2] * 1.0, m[:2, :3].reshape((1, 2, 3)))
        ),
    )


def _scatter(x, key, value):
    x[key] = value
    return x
