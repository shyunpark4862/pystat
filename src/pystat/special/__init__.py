# SPDX-License-Identifier: MIT
"""Special functions.

Every function is element-wise and broadcasts its arguments. Python numbers give a Python float;
integer input widens to float64 and float32 stays float32. Outside a function's mathematical domain
the result is nan without a warning; inside it but outside the guaranteed accuracy domain of
contracts/special.toml the function emits AccuracyWarning. Named-tuple results are in
pystat.special.results.
"""

from pystat import _core
from pystat.special import results  # noqa: F401  (loaded for the named-tuple results)

_impl = _core.special

airy_ai = _impl.airy_ai
airy_bi = _impl.airy_bi
bessel_i = _impl.bessel_i
bessel_j = _impl.bessel_j
bessel_k = _impl.bessel_k
bessel_y = _impl.bessel_y
beta = _impl.beta
beta_inc = _impl.beta_inc
beta_inc_inv = _impl.beta_inc_inv
binomial = _impl.binomial
carlson_rd = _impl.carlson_rd
carlson_rf = _impl.carlson_rf
carlson_rg = _impl.carlson_rg
carlson_rj = _impl.carlson_rj
ci = _impl.ci
dawson = _impl.dawson
ei = _impl.ei
elliptic_e = _impl.elliptic_e
elliptic_k = _impl.elliptic_k
elliptic_pi = _impl.elliptic_pi
en = _impl.en
erf = _impl.erf
erf_inv = _impl.erf_inv
erfc = _impl.erfc
erfc_inv = _impl.erfc_inv
fresnel = _impl.fresnel
gamma = _impl.gamma
gamma_inc = _impl.gamma_inc
gamma_inc_inv = _impl.gamma_inc_inv
gcd = _impl.gcd
hyp1f1 = _impl.hyp1f1
hyp2f1 = _impl.hyp2f1
jacobi_elliptic = _impl.jacobi_elliptic
lambert_w = _impl.lambert_w
lcm = _impl.lcm
log_add_exp = _impl.log_add_exp
log_beta = _impl.log_beta
log_gamma = _impl.log_gamma
log_sub_exp = _impl.log_sub_exp
logistic = _impl.logistic
logit = _impl.logit
owens_t = _impl.owens_t
pochhammer = _impl.pochhammer
polygamma = _impl.polygamma
reciprocal_gamma = _impl.reciprocal_gamma
si = _impl.si
softplus = _impl.softplus
x_log1p_y = _impl.x_log1p_y
x_log_y = _impl.x_log_y
zeta = _impl.zeta

__all__ = [
    "airy_ai",
    "airy_bi",
    "bessel_i",
    "bessel_j",
    "bessel_k",
    "bessel_y",
    "beta",
    "beta_inc",
    "beta_inc_inv",
    "binomial",
    "carlson_rd",
    "carlson_rf",
    "carlson_rg",
    "carlson_rj",
    "ci",
    "dawson",
    "ei",
    "elliptic_e",
    "elliptic_k",
    "elliptic_pi",
    "en",
    "erf",
    "erf_inv",
    "erfc",
    "erfc_inv",
    "fresnel",
    "gamma",
    "gamma_inc",
    "gamma_inc_inv",
    "gcd",
    "hyp1f1",
    "hyp2f1",
    "jacobi_elliptic",
    "lambert_w",
    "lcm",
    "log_add_exp",
    "log_beta",
    "log_gamma",
    "log_sub_exp",
    "logistic",
    "logit",
    "owens_t",
    "pochhammer",
    "polygamma",
    "reciprocal_gamma",
    "results",
    "si",
    "softplus",
    "x_log1p_y",
    "x_log_y",
    "zeta",
]
