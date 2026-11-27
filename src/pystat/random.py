# SPDX-License-Identifier: MIT
"""Random numbers and quasi-random points.

One generator type, `Generator` (Philox4x64-10), holds only a key and a stream position.
Sampling functions take it as `rng=`; without it they use the process-wide default generator,
which `seed` fixes. Element i of every result depends on the generator state and i only, so
results do not depend on the thread count. Parametric distributions are sampled through their
objects in `pyst.dist`.
"""

from pystat import _core

_impl = _core.random

Generator = _impl.Generator
seed = _impl.seed
spawn = _impl.spawn
uniform = _impl.uniform
integers = _impl.integers
permutation = _impl.permutation
choice = _impl.choice
halton = _impl.halton
sobol = _impl.sobol
latin_hypercube = _impl.latin_hypercube
discrepancy = _impl.discrepancy

__all__ = [
    "Generator",
    "choice",
    "discrepancy",
    "halton",
    "integers",
    "latin_hypercube",
    "permutation",
    "seed",
    "sobol",
    "spawn",
    "uniform",
]
