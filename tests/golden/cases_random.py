# SPDX-License-Identifier: MIT
"""Golden cases of pystat.random: the bits of every sampler for fixed seeds."""

import pystat as pyst

R = pyst.random


def _g(seed=2024):
    return R.Generator(seed)


def cases():
    n = 200_000  # large enough to run in parallel blocks
    yield "uniform", lambda: R.uniform(shape=n, rng=_g())
    yield "uniform float32", lambda: R.uniform(shape=n, dtype=pyst.float32, rng=_g())
    yield "integers", lambda: R.integers(0, 1000, shape=n, rng=_g())
    yield "integers wide", lambda: R.integers(-(2**63), 2**63 - 1, shape=1000, rng=_g())
    yield "permutation", lambda: R.permutation(pyst.arange(0, n), rng=_g())
    yield (
        "permutation independent",
        lambda: R.permutation(
            pyst.arange(0, 60_000).reshape((300, 200)), axis=1, independent=True, rng=_g()
        ),
    )
    yield (
        "choice weighted",
        lambda: R.choice(
            pyst.arange(0, 5), shape=n, p=pyst.array([0.1, 0.2, 0.3, 0.25, 0.15]), rng=_g()
        ),
    )
    yield (
        "choice without replacement",
        lambda: R.choice(pyst.arange(0, n), shape=1000, replace=False, rng=_g()),
    )
    yield (
        "choice weighted without replacement",
        lambda: R.choice(
            pyst.arange(0, 5),
            shape=3,
            replace=False,
            p=pyst.array([0.1, 0.2, 0.3, 0.25, 0.15]),
            rng=_g(),
        ),
    )
    yield "spawn", lambda: [R.uniform(shape=4, rng=g) for g in R.spawn(3, rng=_g())]
    yield "sobol", lambda: R.sobol(50_000, 6, rng=_g())
    yield "sobol plain", lambda: R.sobol(50_000, 6, scramble=False, start=7)
    yield "halton", lambda: R.halton(10_000, 8, rng=_g())
    yield "latin hypercube", lambda: R.latin_hypercube(10_000, 4, rng=_g())
    yield "discrepancy", lambda: R.discrepancy(R.halton(500, 3, rng=_g()))
    yield "normal", lambda: pyst._core.random._standard_normal(n, rng=_g())
    yield "exponential", lambda: pyst._core.random._standard_exponential(n, rng=_g())
    yield "gamma", lambda: pyst._core.random._standard_gamma(0.7, n, rng=_g())
