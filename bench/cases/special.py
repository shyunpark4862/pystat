# SPDX-License-Identifier: MIT
"""Benchmarks of pystat.special.

scipy.special is the comparator: it is the standard and fastest widely used implementation of these
functions (its ufuncs run single-threaded in both conditions). Functions NumPy provides itself
(gcd, lcm, logaddexp) are compared with NumPy. Arguments are drawn inside each function's
guaranteed domain, in its common range.
"""

import math

import numpy as np
import scipy.special as sc
from benchkit import Case, own

import pystat as pyst

P = pyst.special
SIZES = [10, 10**3, 10**5, 10**6]
# Functions that take microseconds per value: the largest size would dominate the suite.
SLOW_SIZES = [10, 10**3, 10**5]
VERY_SLOW_SIZES = [10, 10**3, 10**4]


def _sizes(name, slow, very_slow):
    if name in very_slow:
        return VERY_SLOW_SIZES
    return SLOW_SIZES if name in slow else SIZES


SCIPY = "scipy.special, the standard and fastest widely used implementation"
NUMPY = "NumPy's own ufunc for this function"


def _u(low, high, log=False):
    return ("log" if log else "lin", low, high)


def _draw(g, spec, n):
    kind, low, high = spec
    if kind == "int":
        return g.integers(low, high, n)
    if kind == "log":
        return np.exp(g.uniform(np.log(low), np.log(high), n))
    return g.uniform(low, high, n)


def _setup(specs):
    def setup(n):
        g = np.random.default_rng(11)
        args = [_draw(g, s, n) for s in specs]
        return args, [own(a) for a in args]

    return setup


def _case(name, ours, theirs, specs, sizes=SIZES, comparator="scipy", reason=SCIPY):
    count = len(specs)
    return Case(
        name=name,
        sizes=sizes,
        setup=_setup(specs),
        impls={
            "pystat": lambda d: (lambda a: lambda: ours(*a))(d[1][:count]),
            comparator: lambda d: (lambda a: lambda: theirs(*a))(d[0][:count]),
        },
        reasons={comparator: reason},
    )


_X = _u(-5.0, 5.0)
_POSITIVE = _u(0.01, 100.0, log=True)


def cases() -> list[Case]:
    plan = [
        ("logistic", P.logistic, sc.expit, [_u(-20.0, 20.0)]),
        ("logit", P.logit, sc.logit, [_u(0.001, 0.999)]),
        ("softplus", P.softplus, sc.softplus, [_u(-20.0, 20.0)]),
        ("x_log_y", P.x_log_y, sc.xlogy, [_X, _POSITIVE]),
        ("x_log1p_y", P.x_log1p_y, sc.xlog1py, [_X, _u(-0.5, 10.0)]),
        ("erf", P.erf, sc.erf, [_X]),
        ("erfc", P.erfc, sc.erfc, [_X]),
        ("erfc scaled", lambda x: P.erfc(x, scaled=True), sc.erfcx, [_u(0.0, 30.0)]),
        ("dawson", P.dawson, sc.dawsn, [_X]),
        ("erf_inv", P.erf_inv, sc.erfinv, [_u(-0.999, 0.999)]),
        ("erfc_inv", P.erfc_inv, sc.erfcinv, [_u(1e-10, 1.999, log=True)]),
        ("gamma", P.gamma, sc.gamma, [_u(0.1, 50.0)]),
        ("log_gamma", P.log_gamma, sc.gammaln, [_POSITIVE]),
        ("reciprocal_gamma", P.reciprocal_gamma, sc.rgamma, [_u(-10.0, 50.0)]),
        ("polygamma 0", lambda x: P.polygamma(0, x), sc.psi, [_POSITIVE]),
        ("polygamma 1", lambda x: P.polygamma(1, x), lambda x: sc.polygamma(1, x), [_POSITIVE]),
        ("zeta", P.zeta, sc.zeta, [_u(1.1, 50.0)]),
        ("zeta hurwitz", lambda s, q: P.zeta(s, q=q), sc.zeta, [_u(1.1, 50.0), _POSITIVE]),
        ("pochhammer", P.pochhammer, sc.poch, [_u(0.1, 20.0), _u(0.0, 10.0)]),
        ("beta", P.beta, sc.beta, [_u(0.1, 20.0), _u(0.1, 20.0)]),
        ("log_beta", P.log_beta, sc.betaln, [_POSITIVE, _POSITIVE]),
        ("binomial", P.binomial, sc.binom, [_u(0.0, 100.0), _u(0.0, 50.0)]),
        ("gamma_inc", P.gamma_inc, sc.gammainc, [_u(0.1, 100.0, log=True), _POSITIVE]),
        (
            "gamma_inc upper",
            lambda a, x: P.gamma_inc(a, x, upper=True),
            sc.gammaincc,
            [_u(0.1, 100.0, log=True), _POSITIVE],
        ),
        ("gamma_inc_inv", P.gamma_inc_inv, sc.gammaincinv, [_u(0.1, 100.0, log=True), _u(0, 1)]),
        ("beta_inc", P.beta_inc, sc.betainc, [_u(0.1, 100.0, log=True)] * 2 + [_u(0.0, 1.0)]),
        (
            "beta_inc_inv",
            P.beta_inc_inv,
            sc.betaincinv,
            [_u(0.1, 100.0, log=True)] * 2 + [_u(0.0, 1.0)],
        ),
        ("ei", P.ei, sc.expi, [_u(-50.0, 50.0)]),
        ("en 1", lambda x: P.en(1, x), sc.exp1, [_POSITIVE]),
        ("en", P.en, sc.expn, [("int", 0, 20), _POSITIVE]),
        ("si", P.si, lambda x: sc.sici(x), [_u(-50.0, 50.0)]),
        ("fresnel", P.fresnel, sc.fresnel, [_u(-10.0, 10.0)]),
        ("lambert_w", P.lambert_w, sc.lambertw, [_u(-0.36, 100.0)]),
        ("carlson_rf", P.carlson_rf, sc.elliprf, [_POSITIVE] * 3),
        ("carlson_rd", P.carlson_rd, sc.elliprd, [_POSITIVE] * 3),
        ("carlson_rj", P.carlson_rj, sc.elliprj, [_POSITIVE] * 4),
        ("carlson_rg", P.carlson_rg, sc.elliprg, [_POSITIVE] * 3),
        ("elliptic_k", P.elliptic_k, sc.ellipk, [_u(-5.0, 0.999)]),
        ("elliptic_e", P.elliptic_e, sc.ellipe, [_u(-5.0, 1.0)]),
        (
            "elliptic_k incomplete",
            lambda phi, m: P.elliptic_k(m, phi=phi),
            sc.ellipkinc,
            [_u(-1.5, 1.5), _u(0.0, 0.999)],
        ),
        ("jacobi_elliptic", P.jacobi_elliptic, sc.ellipj, [_u(-10.0, 10.0), _u(0.0, 1.0)]),
        ("owens_t", P.owens_t, sc.owens_t, [_u(-5.0, 5.0), _u(-5.0, 5.0)]),
        ("bessel_i", P.bessel_i, sc.iv, [_u(0.0, 20.0), _u(0.0, 50.0)]),
        ("bessel_k", P.bessel_k, sc.kv, [_u(0.0, 20.0), _u(0.01, 50.0)]),
        ("bessel_j", P.bessel_j, sc.jv, [_u(0.0, 20.0), _u(0.0, 50.0)]),
        ("bessel_y", P.bessel_y, sc.yv, [_u(0.0, 20.0), _u(0.01, 50.0)]),
        ("bessel_j 0", lambda x: P.bessel_j(0.0, x), sc.j0, [_u(0.0, 50.0)]),
        (
            "bessel_i scaled",
            lambda v, x: P.bessel_i(v, x, scaled=True),
            sc.ive,
            [
                _u(0.0, 20.0),
                _u(0.0, 50.0),
            ],
        ),
        # scipy's airy returns Ai, Ai', Bi and Bi' together; it is the only widely used routine.
        ("airy_ai", P.airy_ai, sc.airy, [_u(-20.0, 20.0)]),
        ("hyp1f1", P.hyp1f1, sc.hyp1f1, [_u(-10.0, 10.0), _u(0.5, 10.0), _u(-20.0, 20.0)]),
        (
            "hyp2f1",
            P.hyp2f1,
            sc.hyp2f1,
            [_u(-5.0, 5.0), _u(-5.0, 5.0), _u(0.5, 10.0), _u(-1.0, 0.9)],
        ),
    ]
    # Sizes are capped where one call on one thread takes more than about 0.1 s at the next size,
    # so that the suite stays short.
    slow = {
        "hyp1f1",
        "hyp2f1",
        "bessel_i",
        "bessel_k",
        "bessel_j",
        "bessel_y",
        "bessel_j 0",
        "bessel_i scaled",
        "carlson_rj",
        "lambert_w",
        "airy_ai",
        "zeta hurwitz",
        "zeta",
        "en",
        "beta",
        "log_beta",
        "beta_inc",
        "binomial",
        "pochhammer",
        "gamma",
        "reciprocal_gamma",
        "polygamma 1",
        "gamma_inc",
        "gamma_inc upper",
        "elliptic_k",
        "elliptic_e",
        "jacobi_elliptic",
        "owens_t",
    }
    very_slow = {"beta_inc_inv", "gamma_inc_inv"}
    result = [
        _case(name, ours, theirs, specs, _sizes(name, slow, very_slow))
        for name, ours, theirs, specs in plan
    ]
    result.append(
        _case(
            "log_add_exp", P.log_add_exp, np.logaddexp, [_X, _X], comparator="numpy", reason=NUMPY
        )
    )
    ints = [("int", 1, 10**6), ("int", 1, 10**6)]
    result.append(_case("gcd", P.gcd, np.gcd, ints, comparator="numpy", reason=NUMPY))
    result.append(_case("lcm", P.lcm, np.lcm, ints, comparator="numpy", reason=NUMPY))
    result.append(
        Case(
            name="erf scalar",
            sizes=[1],
            setup=lambda n: 0.5,
            impls={"pystat": lambda x: lambda: P.erf(x), "scipy": lambda x: lambda: sc.erf(x)},
            reasons={"scipy": "scipy.special's ufunc called on a Python float"},
        )
    )
    result.append(
        Case(
            name="erf scalar against math",
            sizes=[1],
            setup=lambda n: 0.5,
            impls={"pystat": lambda x: lambda: P.erf(x), "math": lambda x: lambda: math.erf(x)},
            reasons={"math": "the interpreter's built-in scalar function, the overhead target"},
        )
    )
    result.append(
        Case(
            name="gamma complex128",
            sizes=SLOW_SIZES,
            setup=_complex,
            impls={
                "pystat": lambda d: lambda: P.gamma(d[1]),
                "scipy": lambda d: lambda: sc.gamma(d[0]),
            },
            reasons={"scipy": SCIPY},
        )
    )
    result.append(
        Case(
            name="erf complex128",
            sizes=SLOW_SIZES,
            setup=_complex,
            impls={
                "pystat": lambda d: lambda: P.erf(d[1]),
                "scipy": lambda d: lambda: sc.erf(d[0]),
            },
            reasons={"scipy": SCIPY},
        )
    )
    result.append(
        Case(
            name="erf float32",
            sizes=SIZES,
            setup=_float32,
            impls={
                "pystat": lambda d: lambda: P.erf(d[1]),
                "scipy": lambda d: lambda: sc.erf(d[0]),
            },
            reasons={"scipy": SCIPY + " (its float32 loop)"},
        )
    )
    return result


def _complex(n):
    g = np.random.default_rng(13)
    a = g.uniform(0.5, 5.0, n) + 1j * g.uniform(-5.0, 5.0, n)
    return a, own(a)


def _float32(n):
    a = np.random.default_rng(13).uniform(-5.0, 5.0, n).astype(np.float32)
    return a, own(a)
