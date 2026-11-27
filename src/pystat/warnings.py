# SPDX-License-Identifier: MIT
"""Warning classes of pystat and helpers to control them.

The classes plug into the standard ``warnings`` module, so its filters and
``warnings.catch_warnings()`` work as usual.
"""

import contextlib
import warnings as _warnings
from collections.abc import Iterator

__all__ = [
    "PystWarning",
    "CastWarning",
    "ConvergenceWarning",
    "ConditioningWarning",
    "AccuracyWarning",
    "DataWarning",
    "ignore",
]


class PystWarning(UserWarning):
    """Base class of every warning emitted by pystat."""


class CastWarning(PystWarning):
    """A cast lost information; the result follows the documented casting rule."""


class ConvergenceWarning(PystWarning):
    """An iterative method stopped before meeting its tolerance."""


class ConditioningWarning(PystWarning):
    """A matrix is too ill-conditioned for the result to be trusted."""


class AccuracyWarning(PystWarning):
    """An input lies outside the guaranteed accuracy domain of the function."""


class DataWarning(PystWarning):
    """The data has a property that affects the result, such as nan values or ties."""


@contextlib.contextmanager
def ignore(*categories: type[PystWarning]) -> Iterator[None]:
    """Suppress the given warning classes inside a ``with`` block.

    Parameters
    ----------
    *categories : type
        Warning classes to suppress; all pystat warnings when none are given.

    Examples
    --------
    >>> with pyst.warnings.ignore(pyst.warnings.CastWarning):
    ...     y = x.astype(pyst.int32)
    """
    for category in categories:
        if not (isinstance(category, type) and issubclass(category, PystWarning)):
            raise TypeError(
                f"ignore: expected a pystat warning class, got {category!r}; "
                "use the classes in pystat.warnings"
            )
    with _warnings.catch_warnings():
        for category in categories or (PystWarning,):
            _warnings.simplefilter("ignore", category)
        yield


def emit(
    function: str,
    category: type[PystWarning],
    what: str,
    count: int,
    total: int,
    handled: str,
    stacklevel: int = 3,
) -> None:
    """Emit one warning in the standard message format.

    The message reads ``<function>: <count> of <total> <what> <handled>``. This helper is internal;
    it is not listed in ``__all__``.
    """
    _warnings.warn(
        f"{function}: {count} of {total} {what} {handled}", category, stacklevel=stacklevel
    )
