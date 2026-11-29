# SPDX-License-Identifier: MIT
"""The layer of every module and the order inside L0, shared by the dependency checks
(docs/modules.md)."""

# Python module or C++ directory name -> layer. A module may depend on modules of the same or a
# lower layer only (inside L0, see L0_ORDER). "bind" holds the bindings of every module and is
# exempt.
LAYERS = {
    # L0 foundation
    "base": 0,
    "probe": 0,
    "tqdm": 0,
    "warnings": 0,
    "array": 0,
    "strings": 0,
    "linalg": 0,
    "sparse": 0,
    "special": 0,
    "random": 0,
    "fft": 0,
    # L1 data
    "frame": 1,
    "io": 1,
    # L2 numerical analysis
    "poly": 2,
    "interp": 2,
    "calculus": 2,
    "ode": 2,
    "optim": 2,
    "graph": 2,
    "spatial": 2,
    "signal": 2,
    "image": 2,
    # L3 statistics
    "dist": 3,
    "stats": 3,
    "test": 3,
    "regress": 3,
    "smooth": 3,
    "ts": 3,
    "survival": 3,
    "bayes": 3,
    # L4 learning
    "cluster": 4,
    "embed": 4,
    "learn": 4,
    "text": 4,
    # Beside the layers: may use everything, used by nothing.
    "plot": 5,
}
EXEMPT = {"bind", "_loader", "_verbose", "__init__"}

# The order inside L0: a module may depend only on those before it. The infrastructure modules
# probe, tqdm and warnings stand with base.
L0_ORDER = {
    "base": 0,
    "probe": 0,
    "tqdm": 0,
    "warnings": 0,
    "array": 1,
    "strings": 2,
    "random": 3,
    "special": 4,
    "linalg": 5,
    "fft": 6,
    "sparse": 7,
}


def _rank(module: str, unknown: int) -> tuple[int, int]:
    layer = LAYERS.get(module, unknown)
    return layer, L0_ORDER.get(module, 0) if layer == 0 else 0


def may_depend(own: str, other: str) -> bool:
    """Whether module `own` may include or import module `other`: a lower layer, or the same
    layer and, inside L0, the same module or one before it. Unknown modules rank above all."""
    return own == other or _rank(other, 99) <= _rank(own, -1)
