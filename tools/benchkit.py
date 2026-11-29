# SPDX-License-Identifier: MIT
"""The case model of the benchmarks; bench/cases/<module>.py builds its cases with it."""

from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class Case:
    """One benchmarked function over a sweep of input sizes.

    `setup(size)` builds the input outside the timed region. Each implementation is a factory that
    takes that input and returns a zero-argument callable to time. The key ``"pystat"`` is the
    implementation under test; every other key is a comparator and needs a one-line reason in
    `reasons` saying why it is the right comparison.
    """

    name: str
    sizes: list[int]
    setup: Callable[[int], object]
    impls: dict[str, Callable[[object], Callable[[], object]]]
    reasons: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if "pystat" not in self.impls:
            raise ValueError(f"case {self.name!r} has no 'pystat' implementation")
        missing = [k for k in self.impls if k != "pystat" and k not in self.reasons]
        if missing:
            raise ValueError(f"case {self.name!r}: give a reason for comparators {missing}")


def threads() -> int:
    """The thread count of the running condition, for comparators that take it as an argument."""
    import pystat

    return pystat.get_num_threads()


def own(a):
    """A pystat copy of a NumPy array in pystat's own aligned buffer, so layouts match."""
    import pystat

    return pystat.asarray(a).copy()
