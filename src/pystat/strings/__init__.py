# SPDX-License-Identifier: MIT
"""Element-wise functions on string arrays.

Positions count Unicode code points. Patterns are literal text. Every function takes a Python
str or a string array where text is expected, and broadcasts its arguments. Named-tuple results
are in pystat.strings.results.
"""

from pystat import _core
from pystat.strings import results

_impl = _core.strings

length = _impl.length
lower = _impl.lower
upper = _impl.upper
normalize = _impl.normalize
strip = _impl.strip
pad = _impl.pad
contains = _impl.contains
starts_with = _impl.starts_with
ends_with = _impl.ends_with
count = _impl.count
find = _impl.find
replace = _impl.replace
slice = _impl.slice  # noqa: A001
concat = _impl.concat
split = _impl.split
join = _impl.join

__all__ = [
    "concat",
    "contains",
    "count",
    "ends_with",
    "find",
    "join",
    "length",
    "lower",
    "normalize",
    "pad",
    "replace",
    "results",
    "slice",
    "split",
    "starts_with",
    "strip",
    "upper",
]
