# SPDX-License-Identifier: MIT
"""Progress bars for the console.

A bar is drawn on standard error. When standard error is not a terminal, the bar prints nothing
while running and one summary line when it closes, so logs stay readable.
"""

import sys
import time
from collections.abc import Iterable, Iterator
from typing import TextIO

__all__ = ["Bar", "track"]

_WIDTH = 30
_REFRESH_SECONDS = 0.1
_BLOCKS = " ▏▎▍▌▋▊▉█"


def _format_seconds(seconds: float) -> str:
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours:d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def _format_rate(rate: float, unit: str) -> str:
    if rate >= 1.0 or rate == 0.0:
        return f"{rate:.1f} {unit}/s"
    return f"{1.0 / rate:.2f} s/{unit}"


class Bar:
    """A progress bar for a task of known or unknown length.

    Parameters
    ----------
    total : int or None
        Number of steps, or None when the length is unknown.
    desc : str
        Label shown before the bar.
    unit : str
        Name of one step, used in the rate.
    file : TextIO or None
        Stream to draw on; standard error by default.

    Examples
    --------
    >>> with pyst.tqdm.Bar(total=3, desc="fit") as bar:
    ...     for _ in range(3):
    ...         bar.update()
    """

    def __init__(
        self,
        total: int | None = None,
        *,
        desc: str = "",
        unit: str = "it",
        file: TextIO | None = None,
    ) -> None:
        if total is not None and total < 0:
            raise ValueError(
                f"Bar: total must be non-negative, got {total}; pass the number of steps, "
                "or None when it is unknown"
            )
        self.total = total
        self.desc = desc
        self.unit = unit
        self.count = 0
        self._file = file if file is not None else sys.stderr
        self._interactive = bool(getattr(self._file, "isatty", lambda: False)())
        self._start = time.monotonic()
        self._last_draw = 0.0
        self._closed = False
        self._postfix = ""

    def __enter__(self) -> Bar:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def update(self, n: int = 1) -> None:
        """Advance the bar by `n` steps."""
        self.count += n
        now = time.monotonic()
        if self._interactive and now - self._last_draw >= _REFRESH_SECONDS:
            self._draw(now)

    def set_postfix(self, text: str) -> None:
        """Show `text` after the counters, for example the current loss."""
        self._postfix = text

    def close(self) -> None:
        """Draw the final state and end the line."""
        if self._closed:
            return
        self._closed = True
        now = time.monotonic()
        if self._interactive:
            self._draw(now)
            self._file.write("\n")
        else:
            self._file.write(self._line(now) + "\n")
        self._file.flush()

    def _line(self, now: float) -> str:
        elapsed = now - self._start
        rate = self.count / elapsed if elapsed > 0 else 0.0
        label = f"{self.desc}: " if self.desc else ""
        postfix = f", {self._postfix}" if self._postfix else ""
        if self.total:
            fraction = min(self.count / self.total, 1.0)
            filled = fraction * _WIDTH
            full = int(filled)
            partial = _BLOCKS[int((filled - full) * (len(_BLOCKS) - 1))] if full < _WIDTH else ""
            bar = ("█" * full + partial).ljust(_WIDTH)
            remaining = (self.total - self.count) / rate if rate > 0 else 0.0
            return (
                f"{label}{fraction * 100:3.0f}%|{bar}| {self.count}/{self.total} "
                f"[{_format_seconds(elapsed)}<{_format_seconds(remaining)}, "
                f"{_format_rate(rate, self.unit)}{postfix}]"
            )
        return (
            f"{label}{self.count} {self.unit} "
            f"[{_format_seconds(elapsed)}, {_format_rate(rate, self.unit)}{postfix}]"
        )

    def _draw(self, now: float) -> None:
        self._last_draw = now
        self._file.write("\r" + self._line(now) + "\x1b[K")
        self._file.flush()


def track[T](
    iterable: Iterable[T],
    *,
    total: int | None = None,
    desc: str = "",
    unit: str = "it",
    file: TextIO | None = None,
) -> Iterator[T]:
    """Iterate over `iterable` while showing a progress bar.

    Parameters
    ----------
    iterable : Iterable
        The items to iterate over.
    total : int or None
        Number of items; taken from ``len(iterable)`` when omitted and available.
    desc, unit, file
        As for `Bar`.

    Returns
    -------
    Iterator
        The items of `iterable`, unchanged.
    """
    if total is None and hasattr(iterable, "__len__"):
        total = len(iterable)  # type: ignore[arg-type]
    with Bar(total, desc=desc, unit=unit, file=file) as bar:
        for item in iterable:
            yield item
            bar.update()
