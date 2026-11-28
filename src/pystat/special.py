# SPDX-License-Identifier: MIT
"""Special functions.

Every function is element-wise and broadcasts its arguments. Python numbers give a Python float;
integer input widens to float64 and float32 stays float32. Outside a function's mathematical domain
the result is nan without a warning; inside it but outside the guaranteed accuracy domain of
contracts/special.toml the function emits AccuracyWarning.
"""

from pystat import _core

_impl = _core.special

beta = _impl.beta
beta_inc = _impl.beta_inc
beta_inc_inv = _impl.beta_inc_inv
binomial = _impl.binomial
dawson = _impl.dawson
erf = _impl.erf
erfc = _impl.erfc
erfcinv = _impl.erfcinv
erfinv = _impl.erfinv
gamma = _impl.gamma
gamma_inc = _impl.gamma_inc
gamma_inc_inv = _impl.gamma_inc_inv
gcd = _impl.gcd
lcm = _impl.lcm
log_add_exp = _impl.log_add_exp
log_beta = _impl.log_beta
log_gamma = _impl.log_gamma
log_sub_exp = _impl.log_sub_exp
logistic = _impl.logistic
logit = _impl.logit
pochhammer = _impl.pochhammer
polygamma = _impl.polygamma
reciprocal_gamma = _impl.reciprocal_gamma
softplus = _impl.softplus
xlog1py = _impl.xlog1py
xlogy = _impl.xlogy
zeta = _impl.zeta

__all__ = [
    "beta",
    "beta_inc",
    "beta_inc_inv",
    "binomial",
    "dawson",
    "erf",
    "erfc",
    "erfcinv",
    "erfinv",
    "gamma",
    "gamma_inc",
    "gamma_inc_inv",
    "gcd",
    "lcm",
    "log_add_exp",
    "log_beta",
    "log_gamma",
    "log_sub_exp",
    "logistic",
    "logit",
    "pochhammer",
    "polygamma",
    "reciprocal_gamma",
    "softplus",
    "xlog1py",
    "xlogy",
    "zeta",
]
