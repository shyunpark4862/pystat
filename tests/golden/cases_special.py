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
    a = _grid(0.01, 30.0)
    yield "gamma", lambda: S.gamma(x * 10.0)
    yield "log_gamma", lambda: S.log_gamma(a * 100.0)
    yield "reciprocal_gamma", lambda: S.reciprocal_gamma(x * 10.0)
    yield "digamma", lambda: S.polygamma(0, a)
    yield "trigamma", lambda: S.polygamma(1, a)
    yield "zeta", lambda: S.zeta(a + 1.0)
    yield "hurwitz zeta", lambda: S.zeta(3.5, a)
    yield "pochhammer", lambda: S.pochhammer(a, 2.5)
    yield "beta", lambda: S.beta(a, 3.25)
    yield "log_beta", lambda: S.log_beta(a, 1000.5)
    yield "binomial", lambda: S.binomial(a * 10.0, 7.5)
    yield "gamma_inc", lambda: S.gamma_inc(3.5, a)
    yield "gamma_inc upper", lambda: S.gamma_inc(a, 10.0, upper=True)
    yield "gamma_inc_inv", lambda: S.gamma_inc_inv(a, 0.25)
    yield "gamma_inc_inv upper", lambda: S.gamma_inc_inv(2.5, p * 0.5 + 1e-300, upper=True)
    yield "beta_inc", lambda: S.beta_inc(a, 4.5, p)
    yield "beta_inc upper", lambda: S.beta_inc(2.5, a, p, upper=True)
    yield "beta_inc_inv", lambda: S.beta_inc_inv(a, 3.0, 0.3)
    yield "ei", lambda: S.ei(x * 5.0)
    yield "en", lambda: S.en(3, a)
    yield "si", lambda: S.si(x * 10.0)
    yield "ci", lambda: S.ci(a * 10.0)
    yield "fresnel", lambda: S.fresnel(x)
    yield "lambert_w", lambda: S.lambert_w(a)
    yield "lambert_w lower", lambda: S.lambert_w(-p * 0.36 - 1e-9, branch=-1)
    yield "carlson_rf", lambda: S.carlson_rf(a, 1.0, 2.0)
    yield "carlson_rj", lambda: S.carlson_rj(a, 1.0, 2.0, 0.5)
    yield "elliptic_k", lambda: S.elliptic_k(p * 0.999)
    yield "elliptic_e incomplete", lambda: S.elliptic_e(0.7, x)
    yield "elliptic_pi", lambda: S.elliptic_pi(p * 0.9, 0.5)
    yield "jacobi_elliptic", lambda: S.jacobi_elliptic(x * 3.0, 0.8)
    yield "gcd", lambda: S.gcd(pyst.arange(100_000), 360)
