# SPDX-License-Identifier: MIT
"""Named-tuple results of pystat.special; fields unpack in the documented order."""

from typing import NamedTuple


class LogGamma(NamedTuple):
    """gamma(x) = sign * exp(log_abs_gamma); sign is nan at the poles, like log_abs_gamma = inf."""

    sign: object
    log_abs_gamma: object


__all__ = ["LogGamma"]
