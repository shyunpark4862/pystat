# SPDX-License-Identifier: MIT
"""Benchmarks of pystat.random.

Sampling is compared with NumPy's Generator on SFC64, its fastest bit generator, and on PCG64, its
default. Quasi-random sequences and discrepancies are compared with scipy.stats.qmc, the standard
implementation; construction of the engine is timed with the draw, as pystat's call does both.
"""

import numpy as np
from benchkit import Case, own, same_shape_and_dtype, threads

import pystat as pyst

R = pyst.random
SIZES = [10, 10**3, 10**4, 10**5, 10**6, 10**7]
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


DIFFERENT_STREAMS = "the generators differ, so the values do; shapes and dtypes must agree"


def _same_count(ours, theirs):
    if len(ours) != len(theirs):
        return f"{len(ours)} generators against {len(theirs)}"
    return None


def _sampling_case(name, ours, theirs, sizes=SIZES, compare=same_shape_and_dtype):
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
        compare=compare,
        compare_reason=DIFFERENT_STREAMS
        if compare is same_shape_and_dtype
        else "generators have no comparable value; the counts must agree",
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
        ),
        _sampling_case(
            "permutation of columns",
            lambda d, g: lambda: R.permutation(d["m"], rng=g),
            lambda d, g: lambda: d["m_numpy"][:, g.permutation(d["m_numpy"].shape[1])],
        ),
        _sampling_case(
            "permutation of columns independent",
            lambda d, g: lambda: R.permutation(d["m"], independent=True, rng=g),
            lambda d, g: lambda: g.permuted(d["m_numpy"], axis=-1),
        ),
        _sampling_case(
            "choice with replacement",
            lambda d, g: lambda: R.choice(d["x"], shape=d["n"], rng=g),
            lambda d, g: lambda: g.choice(d["x_numpy"], d["n"]),
        ),
        _sampling_case(
            "choice without replacement half",
            lambda d, g: lambda: R.choice(d["x"], shape=d["n"] // 2, replace=False, rng=g),
            lambda d, g: lambda: g.choice(d["x_numpy"], d["n"] // 2, replace=False),
        ),
        _sampling_case(
            "choice without replacement 1 percent",
            lambda d, g: (
                lambda: R.choice(d["x"], shape=max(1, d["n"] // 100), replace=False, rng=g)
            ),
            lambda d, g: lambda: g.choice(d["x_numpy"], max(1, d["n"] // 100), replace=False),
            sizes=SIZES[1:],
        ),
        _sampling_case(
            "choice weighted",
            lambda d, g: lambda: R.choice(d["x"], shape=d["n"], p=d["p"], rng=g),
            lambda d, g: lambda: g.choice(d["x_numpy"], d["n"], p=d["p_numpy"]),
        ),
        # 1 percent of the items: at 10**5 items, 1000 drawn.
        _sampling_case(
            "choice weighted without replacement 1 percent",
            lambda d, g: (
                lambda: R.choice(
                    d["x"], shape=max(1, d["n"] // 100), replace=False, p=d["p"], rng=g
                )
            ),
            lambda d, g: (
                lambda: g.choice(d["x_numpy"], max(1, d["n"] // 100), replace=False, p=d["p_numpy"])
            ),
            sizes=SIZES[1:],
        ),
        # The size is the number of generators spawned.
        _sampling_case(
            "spawn",
            lambda d, g: lambda: R.spawn(d["n"], rng=g),
            lambda d, g: lambda: g.spawn(d["n"]),
            sizes=[1, 10, 100, 1000],
            compare=_same_count,
        ),
    ]


DIMENSIONS = 8
QMC_SIZES = [16, 1024, 2**16, 2**20]


SOBOL_SCRAMBLED = (
    QMC + "; scipy scrambles with a linear matrix scramble and a digital shift, pystat with a"
    " nested (Owen-type) hash scramble, more work per point; the points differ"
)
SAME_ALGORITHM = QMC + "; unscrambled, both sides compute the same points"
HALTON = (
    QMC + ", with its workers matched to the condition; both scramble with random digit"
    " permutations, drawn from different generators"
)
# scipy's discrepancy starts its threads on every call: below 1000 points one worker is faster,
# from 1000 points on the matched count is. The comparator uses whichever is faster at each size.
DISCREPANCY = (
    QMC + ", with workers=1 below 1000 points and matched to the condition from 1000 up; it"
    " returns the squared discrepancy, so its scalar square root is taken"
)


def _qmc_case(name, ours, theirs, reason=QMC, random=True):
    checks = (
        {"compare": same_shape_and_dtype, "compare_reason": DIFFERENT_STREAMS} if random else {}
    )
    return Case(
        name=name,
        sizes=QMC_SIZES,
        setup=lambda n: n,
        impls={"pystat": ours, "scipy": theirs},
        reasons={"scipy": reason},
        **checks,
    )


def _qmc_cases():
    from scipy.stats import qmc

    def points(n):
        x = np.random.default_rng(7).uniform(0.0, 1.0, (n, 4))
        return x, own(x), threads() if n >= 1000 else 1

    return [
        _qmc_case(
            "sobol",
            lambda n: lambda: R.sobol(n, DIMENSIONS, rng=R.Generator(1)),
            lambda n: lambda: qmc.Sobol(DIMENSIONS, rng=1).random(n),
            SOBOL_SCRAMBLED,
        ),
        _qmc_case(
            "sobol unscrambled",
            lambda n: lambda: R.sobol(n, DIMENSIONS, scramble=False),
            lambda n: lambda: qmc.Sobol(DIMENSIONS, scramble=False).random(n),
            SAME_ALGORITHM,
            random=False,
        ),
        _qmc_case(
            "halton",
            lambda n: lambda: R.halton(n, DIMENSIONS, rng=R.Generator(1)),
            lambda n: lambda: qmc.Halton(DIMENSIONS, rng=1).random(n, workers=threads()),
            HALTON,
        ),
        _qmc_case(
            "latin_hypercube",
            lambda n: lambda: R.latin_hypercube(n, DIMENSIONS, rng=R.Generator(1)),
            lambda n: lambda: qmc.LatinHypercube(DIMENSIONS, rng=1).random(n),
        ),
        Case(
            name="discrepancy centered",
            sizes=[10, 100, 1000, 4000, 16000],
            setup=points,
            impls={
                "pystat": lambda d: lambda: R.discrepancy(d[1]),
                "scipy": lambda d: (
                    lambda: np.sqrt(qmc.discrepancy(d[0], method="CD", workers=d[2]))
                ),
            },
            reasons={"scipy": DISCREPANCY},
        ),
    ]


def cases() -> list[Case]:
    return _sampling_cases() + _qmc_cases()
