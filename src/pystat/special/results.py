# SPDX-License-Identifier: MIT
"""Named-tuple results of pystat.special; fields unpack in the documented order."""

from typing import NamedTuple


class Fresnel(NamedTuple):
    """The Fresnel integrals S(x) and C(x) of sin(pi t**2 / 2) and cos(pi t**2 / 2)."""

    S: object
    C: object


class JacobiElliptic(NamedTuple):
    """Jacobi's elliptic functions sn(u | m), cn(u | m) and dn(u | m)."""

    sn: object
    cn: object
    dn: object


class LogGamma(NamedTuple):
    """gamma(x) = sign * exp(log_abs_gamma); sign is nan at the poles, like log_abs_gamma = inf."""

    sign: object
    log_abs_gamma: object


__all__ = ["Fresnel", "JacobiElliptic", "LogGamma"]
