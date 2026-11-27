# SPDX-License-Identifier: MIT
"""The layer of every module, shared by the dependency checks (docs/modules.md)."""

# Python module or C++ directory name -> layer. A module may depend on modules of the same or a
# lower layer only. "bind" holds the bindings of every module and is exempt.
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
