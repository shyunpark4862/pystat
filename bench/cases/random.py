# SPDX-License-Identifier: MIT
"""Benchmarks of pystat.random.

Sampling is compared with NumPy's Generator on SFC64, its fastest bit generator, and on PCG64, its
default. Quasi-random sequences and discrepancies are compared with scipy.stats.qmc, the standard
implementation; construction of the engine is timed with the draw, as pystat's call does both.
"""

import numpy as np
from benchkit import Case, own, threads

import pystat as pyst

R = pyst.random
SIZES = [10, 10**3, 10**5, 10**7]
SFC64 = "NumPy's fastest bit generator (SFC64) behind the Generator interface"
PCG64 = "NumPy's default generator (PCG64), the one most code uses"
REASONS = {"numpy_sfc64": SFC64, "numpy_pcg64": PCG64}
QMC = "scipy.stats.qmc, the standard quasi-Monte Carlo implementation"


def _setup(n):
    x = np.arange(n, dtype=np.float64)
    p = np.random.default_rng(5).uniform(0.0, 1.0, n)
    p /= p.sum()
    pp = own(p)
    # pystat accepts p summing to 1 within sqrt(eps) and divides by its sum.
    # A matrix of about n elements with 8 rows, for shuffles along the last axis.
    m = np.arange(8 * max(1, n // 8), dtype=np.float64).reshape(8, -1)
    return {
        "n": n,
        "x": own(x),
        "x_numpy": x,
        "m": own(m),
        "m_numpy": m,
        "p": pp,
        "p_numpy": p,
        "pystat": R.Generator(1),
        "numpy_sfc64": np.random.Generator(np.random.SFC64(1)),
        "numpy_pcg64": np.random.default_rng(1),
    }


def _sampling_case(name, ours, theirs, sizes=SIZES):
    return Case(
        name=name,
        sizes=sizes,
        setup=_setup,
        impls={
            "pystat": lambda d: ours(d, d["pystat"]),
            "numpy_sfc64": lambda d: theirs(d, d["numpy_sfc64"]),
            "numpy_pcg64": lambda d: theirs(d, d["numpy_pcg64"]),
        },
        reasons=REASONS,
    )


def _sampling_cases():
    return [
        _sampling_case(
            "uniform float64",
            lambda d, g: lambda: R.uniform(shape=d["n"], rng=g),
            lambda d, g: lambda: g.random(d["n"]),
        ),
        _sampling_case(
            "uniform float32",
            lambda d, g: lambda: R.uniform(shape=d["n"], dtype=pyst.float32, rng=g),
            lambda d, g: lambda: g.random(d["n"], dtype=np.float32),
        ),
        _sampling_case(
            "integers int64",
            lambda d, g: lambda: R.integers(0, 1000, shape=d["n"], rng=g),
            lambda d, g: lambda: g.integers(0, 1000, d["n"]),
        ),
        _sampling_case(
            "integers int32",
            lambda d, g: lambda: R.integers(0, 1000, shape=d["n"], dtype=pyst.int32, rng=g),
            lambda d, g: lambda: g.integers(0, 1000, d["n"], dtype=np.int32),
        ),
        _sampling_case(
            "scalar uniform",
            lambda d, g: lambda: R.uniform(rng=g),
            lambda d, g: lambda: g.random(),
            sizes=[1],
        ),
        _sampling_case(
            "permutation",
            lambda d, g: lambda: R.permutation(d["x"], rng=g),
            lambda d, g: lambda: g.permutation(d["x_numpy"]),
            sizes=[10, 10**3, 10**5, 10**6],
        ),
        _sampling_case(
            "permutation of columns",
            lambda d, g: lambda: R.permutation(d["m"], rng=g),
            lambda d, g: lambda: d["m_numpy"][:, g.permutation(d["m_numpy"].shape[1])],
            sizes=[10, 10**3, 10**5, 10**6],
        ),
        _sampling_case(
            "permutation of columns independent",
            lambda d, g: lambda: R.permutation(d["m"], independent=True, rng=g),
            lambda d, g: lambda: g.permuted(d["m_numpy"], axis=-1),
            sizes=[10, 10**3, 10**5, 10**6],
        ),
        _sampling_case(
            "choice with replacement",
            lambda d, g: lambda: R.choice(d["x"], shape=d["n"], rng=g),
            lambda d, g: lambda: g.choice(d["x_numpy"], d["n"]),
            sizes=[10, 10**3, 10**5, 10**6],
        ),
        _sampling_case(
            "choice without replacement half",
            lambda d, g: lambda: R.choice(d["x"], shape=d["n"] // 2, replace=False, rng=g),
            lambda d, g: lambda: g.choice(d["x_numpy"], d["n"] // 2, replace=False),
            sizes=[10, 10**3, 10**5, 10**6],
        ),
        _sampling_case(
            "choice without replacement 1 percent",
            lambda d, g: (
                lambda: R.choice(d["x"], shape=max(1, d["n"] // 100), replace=False, rng=g)
            ),
            lambda d, g: lambda: g.choice(d["x_numpy"], max(1, d["n"] // 100), replace=False),
            sizes=[10**3, 10**5, 10**6],
        ),
        _sampling_case(
            "choice weighted",
            lambda d, g: lambda: R.choice(d["x"], shape=d["n"], p=d["p"], rng=g),
            lambda d, g: lambda: g.choice(d["x_numpy"], d["n"], p=d["p_numpy"]),
            sizes=[10, 10**3, 10**5, 10**6],
        ),
    ]


DIMENSIONS = 8
QMC_SIZES = [16, 1024, 2**16, 2**20]


def _qmc_case(name, ours, theirs, sizes=QMC_SIZES):
    return Case(
        name=name,
        sizes=sizes,
        setup=lambda n: n,
        impls={"pystat": ours, "scipy": theirs},
        reasons={"scipy": QMC},
    )


def _qmc_cases():
    from scipy.stats import qmc

    def points(n):
        x = np.random.default_rng(7).uniform(0.0, 1.0, (n, 4))
        return x, own(x)

    return [
        _qmc_case(
            "sobol",
            lambda n: lambda: R.sobol(n, DIMENSIONS, rng=R.Generator(1)),
            lambda n: lambda: qmc.Sobol(DIMENSIONS, seed=1).random(n),
        ),
        _qmc_case(
            "halton",
            lambda n: lambda: R.halton(n, DIMENSIONS, rng=R.Generator(1)),
            lambda n: lambda: qmc.Halton(DIMENSIONS, seed=1).random(n),
        ),
        _qmc_case(
            "latin_hypercube",
            lambda n: lambda: R.latin_hypercube(n, DIMENSIONS, rng=R.Generator(1)),
            lambda n: lambda: qmc.LatinHypercube(DIMENSIONS, seed=1).random(n),
        ),
        Case(
            name="discrepancy centered",
            sizes=[10, 100, 1000, 4000],
            setup=points,
            impls={
                "pystat": lambda d: lambda: R.discrepancy(d[1]),
                "scipy": lambda d: lambda: qmc.discrepancy(d[0], method="CD", workers=threads()),
            },
            reasons={"scipy": QMC + ", with its workers matched to the condition"},
        ),
    ]


def cases() -> list[Case]:
    return _sampling_cases() + _qmc_cases()
