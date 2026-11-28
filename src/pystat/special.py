# SPDX-License-Identifier: MIT
"""Special functions.

Every function is element-wise and broadcasts its arguments. Python numbers give a Python float;
integer input widens to float64 and float32 stays float32. Outside a function's mathematical domain
the result is nan without a warning; inside it but outside the guaranteed accuracy domain of
contracts/special.toml the function emits AccuracyWarning.
"""

from pystat import _core

_impl = _core.special

dawson = _impl.dawson
erf = _impl.erf
erfc = _impl.erfc
erfcinv = _impl.erfcinv
erfinv = _impl.erfinv
gcd = _impl.gcd
lcm = _impl.lcm
log_add_exp = _impl.log_add_exp
log_sub_exp = _impl.log_sub_exp
logistic = _impl.logistic
logit = _impl.logit
softplus = _impl.softplus
xlog1py = _impl.xlog1py
xlogy = _impl.xlogy

__all__ = [
    "dawson",
    "erf",
    "erfc",
    "erfcinv",
    "erfinv",
    "gcd",
    "lcm",
    "log_add_exp",
    "log_sub_exp",
    "logistic",
    "logit",
    "softplus",
    "xlog1py",
    "xlogy",
]
