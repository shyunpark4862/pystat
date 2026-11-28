# SPDX-License-Identifier: MIT
"""Golden cases of string arrays and pystat.strings."""

import pystat as pyst

S = pyst.strings


def _text(x):
    return [x[i] for i in range(x.size)]


def cases():
    x = pyst.array(["  Hello World  ", "ÉCOLE straße", "한국어 텍스트", "a,b,,c", ""])
    yield "repr", lambda: repr(x)
    yield "sort", lambda: _text(pyst.sort(x))
    yield "unique codes", lambda: pyst.unique(x, return_inverse=True)[1]
    yield "hash", lambda: pyst.hash_values((x,))
    yield "lower fold", lambda: _text(S.lower(x, fold=True))
    yield "normalize NFKD", lambda: _text(S.normalize(x, form="NFKD"))
    yield "split", lambda: _text(S.split(x)[0])
    yield "find", lambda: S.find(x, "o")
    yield "to float", lambda: pyst.array(["1.5", "-2e-3", "inf"]).astype(pyst.float64)
    yield "from float", lambda: _text(pyst.array([0.1, -0.0, 1e300]).astype(pyst.string))
    words = pyst.array([f"golden string number {k}" for k in range(50_000)])
    picks = (pyst.arange(0, 50_000) * 7919) % 50_000
    yield "gather long", lambda: pyst.hash_values((words[picks],))
    yield "concat long", lambda: pyst.hash_values((pyst.concat([words, x]),))
