# SPDX-License-Identifier: MIT
"""The shared meaning of the ``verbose`` argument.

``verbose=0`` prints nothing, ``1`` shows a progress bar, ``2`` prints one line per step. Every
long-running function creates a `Progress` and reports its steps through it.
"""

import sys
import time
from typing import TextIO

from pystat.tqdm import Bar


def check_verbose(function: str, verbose: object) -> int:
    """Validate a ``verbose`` argument and return it as an int."""
    if isinstance(verbose, bool) or not isinstance(verbose, int):
        raise TypeError(
            f"{function}: verbose must be 0, 1 or 2, got {verbose!r}; pass verbose=0, 1 or 2"
        )
    if verbose not in (0, 1, 2):
        raise ValueError(
            f"{function}: verbose must be 0, 1 or 2, got {verbose}; pass verbose=0, 1 or 2"
        )
    return verbose


class Progress:
    """Report the steps of one call according to its ``verbose`` level."""

    def __init__(
        self,
        function: str,
        verbose: object,
        total: int | None = None,
        *,
        unit: str = "step",
        file: TextIO | None = None,
    ) -> None:
        self.level = check_verbose(function, verbose)
        self._function = function
        self._total = total
        self._file = file if file is not None else sys.stderr
        self._count = 0
        self._start = time.monotonic()
        self._bar = (
            Bar(total, desc=function, unit=unit, file=self._file) if self.level == 1 else None
        )

    def __enter__(self) -> Progress:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def step(self, message: str = "") -> None:
        """Record one finished step; `message` is printed at level 2."""
        self._count += 1
        if self._bar is not None:
            self._bar.update()
        elif self.level == 2:
            of = f"/{self._total}" if self._total is not None else ""
            elapsed = time.monotonic() - self._start
            text = f": {message}" if message else ""
            self._file.write(f"{self._function} step {self._count}{of} [{elapsed:.2f}s]{text}\n")
            self._file.flush()

    def close(self) -> None:
        """Finish the report."""
        if self._bar is not None:
            self._bar.close()
            self._bar = None
