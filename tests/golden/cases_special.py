# SPDX-License-Identifier: MIT
"""Golden cases of pystat.special: bits of every function on fixed grids."""

import pystat as pyst

S = pyst.special


def _grid(low, high, n=200_000):
    return pyst.linspace(low, high, n)


def cases():
    x = _grid(-10.0, 10.0)
    p = _grid(0.0, 1.0)
    q = _grid(0.0, 2.0)
    yield "logistic", lambda: S.logistic(x)
    yield "logit", lambda: S.logit(p)
    yield "softplus", lambda: S.softplus(x)
    yield "log_add_exp", lambda: S.log_add_exp(x, -x)
    yield "log_sub_exp", lambda: S.log_sub_exp(x, x - 1.0)
    yield "xlogy", lambda: S.xlogy(x, p)
    yield "xlog1py", lambda: S.xlog1py(x, p)
    yield "erf", lambda: S.erf(x)
    yield "erfc", lambda: S.erfc(x)
    yield "erfc scaled", lambda: S.erfc(x, scaled=True)
    yield "dawson", lambda: S.dawson(x)
    yield "erfinv", lambda: S.erfinv(q - 1.0)
    yield "erfcinv", lambda: S.erfcinv(q)
    yield "erf float32", lambda: S.erf(x.astype(pyst.float32))
    yield "gcd", lambda: S.gcd(pyst.arange(100_000), 360)
