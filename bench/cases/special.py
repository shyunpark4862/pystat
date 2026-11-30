# SPDX-License-Identifier: MIT
"""Benchmarks of pystat.special.

scipy.special is the comparator: it is the standard and fastest widely used implementation of these
functions (its ufuncs run single-threaded in both conditions). Functions NumPy provides itself
(gcd, lcm, logaddexp) are compared with NumPy. Arguments are drawn inside each function's
guaranteed domain (contracts/special.toml), in its common range. Where scipy's routine computes
more outputs than pystat's function, the comparator returns the matching output and the reason
says what extra work scipy does.
"""

import math

import numpy as np
import scipy.special as sc
from benchkit import Case, close, own

import pystat as pyst

P = pyst.special
# 10**4 sits between 10**3 and 10**5 to locate where parallel blocks start to pay off.
SIZES = [10, 10**3, 10**4, 10**5, 10**6, 10**7]
# Cases whose slower side takes more than about 200 ns per value on one thread stop at 10**6:
# one call at 10**7 would take two seconds or more.
HEAVY_SIZES = [10, 10**3, 10**4, 10**5, 10**6]
HEAVY = {
    "gamma_inc_inv",
    "beta_inc_inv",
    "carlson_rg",
    "bessel_i",
    "bessel_k",
    "bessel_j",
    "bessel_y",
    "bessel_i scaled",
    "bessel_k scaled",
    "bessel_y 0",
    "bessel_y 1",
    "airy_ai",
    "airy_bi",
    "airy all four",
    "elliptic_pi",
    "elliptic_pi incomplete",
    "hyp1f1",
    "hyp2f1",
}

# Functions whose results reach the subnormal range, where scipy returns zero.
SUBNORMAL = {"gamma_inc", "gamma_inc upper", "beta_inc"}
SUBNORMAL_REASON = "scipy flushes subnormal results to zero; pystat returns them"

SCIPY = "scipy.special, the standard and fastest widely used implementation"
NUMPY = "NumPy's own ufunc for this function"


def _u(low, high, log=False):
    return ("log" if log else "lin", low, high)


def _draw(g, spec, n, dtype):
    kind, low, high = spec
    if kind == "int":
        return g.integers(low, high, n, dtype=dtype or np.int64)
    if kind == "log":
        a = np.exp(g.uniform(np.log(low), np.log(high), n))
    else:
        a = g.uniform(low, high, n)
    return a.astype(dtype) if dtype else a


def _setup(specs, dtype=None):
    def setup(n):
        g = np.random.default_rng(11)
        args = [_draw(g, s, n, dtype) for s in specs]
        return args, [own(a) for a in args]

    return setup


def _boxes(*boxes):
    """Arguments drawn uniformly from one of several boxes of the guaranteed domain per value, the
    box chosen at random, so that the kernel's branches between regions are unpredictable."""

    def setup(n):
        g = np.random.default_rng(11)
        which = g.integers(0, len(boxes), n)
        args = []
        for k in range(len(boxes[0])):
            low = np.array([b[k][0] for b in boxes])[which]
            high = np.array([b[k][1] for b in boxes])[which]
            args.append(g.uniform(0.0, 1.0, n) * (high - low) + low)
        return args, [own(a) for a in args]

    return setup


def _case(name, ours, theirs, setup, sizes=SIZES, comparator="scipy", reason=SCIPY):
    if isinstance(setup, list):
        setup = _setup(setup)
    return Case(
        name=name,
        sizes=sizes,
        setup=setup,
        impls={
            "pystat": lambda d: (lambda a: lambda: ours(*a))(d[1]),
            comparator: lambda d: (lambda a: lambda: theirs(*a))(d[0]),
        },
        reasons={comparator: reason},
    )


_X = _u(-5.0, 5.0)
_POSITIVE = _u(0.01, 100.0, log=True)
_BESSEL_X = _u(0.01, 50.0)
SICI = SCIPY + "; sici computes Ci with Si (and Si with Ci), one extra output on scipy's side"
AIRY = SCIPY + "; airy computes Ai, Ai', Bi and Bi' together, three extra outputs on scipy's side"
ELLIPJ = SCIPY + "; ellipj also returns the amplitude, a fourth output pystat does not compute"
LAMBERTW = (
    SCIPY + "; lambertw computes in complex arithmetic and returns complex128 (its real part,"
    " a view, is compared), more work than pystat's real kernel"
)
ELLIPTIC_PI = (
    "scipy.special has no Pi; its Carlson functions compose it as"
    " elliprf(0, 1-m, 1) + n/3 elliprj(0, 1-m, 1, 1-n), the standard formula, with NumPy"
    " temporaries for the arguments"
)
ELLIPTIC_PI_INCOMPLETE = (
    "scipy.special has no Pi; its Carlson functions compose it as"
    " elliprf(c-1, c-m, c) + n/3 elliprj(c-1, c-m, c, c-n) with c = 1/sin(phi)^2,"
    " the standard formula, with NumPy temporaries for the arguments"
)
LOG_SUB_EXP = (
    "NumPy has no logsubexp; x + log(-expm1(y - x)) is the standard stable composition of its"
    " ufuncs, with temporaries"
)


def _elliptic_pi(n, m):
    return sc.elliprf(0.0, 1.0 - m, 1.0) + n / 3.0 * sc.elliprj(0.0, 1.0 - m, 1.0, 1.0 - n)


def _elliptic_pi_incomplete(n, m, phi):
    s = np.sin(phi)
    c = 1.0 / (s * s)
    return sc.elliprf(c - 1.0, c - m, c) + n / 3.0 * sc.elliprj(c - 1.0, c - m, c, c - n)


def _log_sub_exp_setup(n):
    g = np.random.default_rng(11)
    x = g.uniform(-5.0, 5.0, n)
    y = x - np.exp(g.uniform(np.log(1e-3), np.log(10.0), n))
    return [x, y], [own(x), own(y)]


def _plan():
    return [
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
        ("fresnel", P.fresnel, sc.fresnel, [_u(-10.0, 10.0)]),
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
        (
            "elliptic_e incomplete",
            lambda phi, m: P.elliptic_e(m, phi=phi),
            sc.ellipeinc,
            [_u(-1.5, 1.5), _u(0.0, 0.999)],
        ),
        ("owens_t", P.owens_t, sc.owens_t, [_u(-5.0, 5.0), _u(-5.0, 5.0)]),
    ]


def _bessel_cases():
    def general(name, ours, theirs, x):
        return _case(name, ours, theirs, [_u(0.0, 20.0), x])

    result = [
        general("bessel_i", P.bessel_i, sc.iv, _u(0.0, 50.0)),
        general("bessel_k", P.bessel_k, sc.kv, _BESSEL_X),
        general("bessel_j", P.bessel_j, sc.jv, _u(0.0, 50.0)),
        general("bessel_y", P.bessel_y, sc.yv, _BESSEL_X),
        general(
            "bessel_i scaled",
            lambda v, x: P.bessel_i(v, x, scaled=True),
            sc.ive,
            _BESSEL_X,
        ),
        general("bessel_k scaled", lambda v, x: P.bessel_k(v, x, scaled=True), sc.kve, _BESSEL_X),
    ]
    # Orders 0 and 1 against scipy's dedicated routines (from Cephes).
    dedicated = [
        ("bessel_j", P.bessel_j, {}, sc.j0, sc.j1),
        ("bessel_y", P.bessel_y, {}, sc.y0, sc.y1),
        ("bessel_i", P.bessel_i, {}, sc.i0, sc.i1),
        ("bessel_k", P.bessel_k, {}, sc.k0, sc.k1),
        ("bessel_i scaled", P.bessel_i, {"scaled": True}, sc.i0e, sc.i1e),
        ("bessel_k scaled", P.bessel_k, {"scaled": True}, sc.k0e, sc.k1e),
    ]
    for name, ours, keywords, order0, order1 in dedicated:
        for order, theirs in ((0, order0), (1, order1)):
            result.append(
                _case(
                    f"{name} {order}",
                    lambda x, f=ours, v=float(order), k=keywords: f(v, x, **k),
                    theirs,
                    [_BESSEL_X],
                    reason=SCIPY + f" ({theirs.__name__}, its dedicated order-{order} routine)",
                )
            )
    return result


def _multiple_output_cases():
    x = [_u(-20.0, 20.0)]
    return [
        _case("si", P.si, lambda x: sc.sici(x)[0], [_u(-50.0, 50.0)], reason=SICI),
        _case("ci", P.ci, lambda x: sc.sici(x)[1], [_u(0.01, 50.0)], reason=SICI),
        _case(
            "si and ci",
            lambda x: (P.si(x), P.ci(x)),
            sc.sici,
            [_u(0.01, 50.0)],
            reason=SCIPY + "; sici and the pair of pystat calls compute the same two outputs",
        ),
        _case("airy_ai", P.airy_ai, lambda x: sc.airy(x)[0], x, reason=AIRY),
        _case("airy_bi", P.airy_bi, lambda x: sc.airy(x)[2], x, reason=AIRY),
        _case(
            "airy all four",
            lambda x: (
                P.airy_ai(x),
                P.airy_ai(x, derivative=True),
                P.airy_bi(x),
                P.airy_bi(x, derivative=True),
            ),
            sc.airy,
            x,
            reason=SCIPY + "; airy and the four pystat calls compute the same four outputs",
        ),
        _case(
            "jacobi_elliptic",
            P.jacobi_elliptic,
            lambda u, m: sc.ellipj(u, m)[:3],
            [_u(-10.0, 10.0), _u(0.0, 1.0)],
            reason=ELLIPJ,
        ),
        _case(
            "lambert_w",
            P.lambert_w,
            lambda x: sc.lambertw(x).real,
            [_u(-0.36, 100.0)],
            reason=LAMBERTW,
        ),
        _case(
            "elliptic_pi",
            P.elliptic_pi,
            _elliptic_pi,
            [_u(-2.0, 0.9), _u(0.0, 0.999)],
            reason=ELLIPTIC_PI,
        ),
        _case(
            "elliptic_pi incomplete",
            lambda n, m, phi: P.elliptic_pi(n, m, phi=phi),
            _elliptic_pi_incomplete,
            [_u(-1.0, 0.9), _u(0.0, 0.999), _u(0.05, 1.5)],
            reason=ELLIPTIC_PI_INCOMPLETE,
        ),
    ]


def _hypergeometric_cases():
    # Boxes of the guaranteed domain of contracts/special.toml, mixed at random per value.
    hyp1f1 = _boxes(
        [(0.0, 10.0), (0.5, 10.0), (0.0, 20.0)],
        [(-10.0, 0.0), (0.5, 10.0), (-20.0, 0.0)],
        [(0.0, 1.0), (1.0, 10.0), (-20.0, 0.0)],
    )
    hyp2f1 = _boxes(
        [(0.0, 5.0), (0.0, 5.0), (0.5, 10.0), (0.0, 0.9)],
        [(-5.0, 0.0), (-5.0, 0.0), (0.5, 10.0), (0.0, 0.9)],
        [(0.0, 5.0), (-5.0, 0.0), (0.5, 10.0), (-1.0, 0.0)],
    )
    return [
        _case("hyp1f1", P.hyp1f1, sc.hyp1f1, hyp1f1),
        _case("hyp2f1", P.hyp2f1, sc.hyp2f1, hyp2f1),
    ]


def _float32_cases():
    # scipy's float32 loops; softplus is a NumPy composition in scipy that keeps float32.
    plan = [
        ("logistic", P.logistic, sc.expit, [_u(-20.0, 20.0)]),
        ("logit", P.logit, sc.logit, [_u(0.001, 0.999)]),
        ("softplus", P.softplus, sc.softplus, [_u(-20.0, 20.0)]),
        ("erf", P.erf, sc.erf, [_X]),
        ("erfc", P.erfc, sc.erfc, [_X]),
        ("erf_inv", P.erf_inv, sc.erfinv, [_u(-0.999, 0.999)]),
        ("gamma", P.gamma, sc.gamma, [_u(0.1, 30.0)]),
        ("log_gamma", P.log_gamma, sc.gammaln, [_POSITIVE]),
    ]
    return [
        _case(
            f"{name} float32",
            ours,
            theirs,
            _setup(specs, np.float32),
            reason=SCIPY + " (its float32 loop)",
        )
        for name, ours, theirs, specs in plan
    ]


def _numpy_cases():
    ints = [("int", 1, 10**6), ("int", 1, 10**6)]
    return [
        _case(
            "log_add_exp", P.log_add_exp, np.logaddexp, [_X, _X], comparator="numpy", reason=NUMPY
        ),
        _case(
            "log_sub_exp",
            P.log_sub_exp,
            lambda x, y: x + np.log(-np.expm1(y - x)),
            _log_sub_exp_setup,
            comparator="numpy",
            reason=LOG_SUB_EXP,
        ),
        _case("gcd", P.gcd, np.gcd, ints, comparator="numpy", reason=NUMPY),
        _case("lcm", P.lcm, np.lcm, ints, comparator="numpy", reason=NUMPY),
        _case(
            "gcd int32 with a scalar",
            lambda a: P.gcd(a, 12),
            lambda a: np.gcd(a, 12),
            _setup([("int", 1, 10**6)], np.int32),
            comparator="numpy",
            reason=NUMPY + " (the scalar stays int32 on both sides)",
        ),
    ]


def _out_setup(n):
    x = np.random.default_rng(11).uniform(-5.0, 5.0, n)
    return x, own(x), np.empty(n), own(np.empty(n))


def _other_cases():
    return [
        Case(
            name="erfc out",
            sizes=SIZES,
            setup=_out_setup,
            impls={
                "pystat": lambda d: lambda: P.erfc(d[1], out=d[3]),
                "scipy": lambda d: lambda: sc.erfc(d[0], out=d[2]),
            },
            reasons={"scipy": SCIPY + "; both write into a given array"},
        ),
        Case(
            name="erf scalar",
            sizes=[1],
            setup=lambda n: 0.5,
            impls={"pystat": lambda x: lambda: P.erf(x), "scipy": lambda x: lambda: sc.erf(x)},
            reasons={"scipy": "scipy.special's ufunc called on a Python float"},
        ),
        Case(
            name="erf scalar against math",
            sizes=[1],
            setup=lambda n: 0.5,
            impls={"pystat": lambda x: lambda: P.erf(x), "math": lambda x: lambda: math.erf(x)},
            reasons={"math": "the interpreter's built-in scalar function, the overhead target"},
        ),
        _case("gamma complex128", P.gamma, sc.gamma, _complex),
        _case("erf complex128", P.erf, sc.erf, _complex),
    ]


def _complex(n):
    g = np.random.default_rng(13)
    a = g.uniform(0.5, 5.0, n) + 1j * g.uniform(-5.0, 5.0, n)
    return [a], [own(a)]


def cases() -> list[Case]:
    result = (
        [_case(name, ours, theirs, specs) for name, ours, theirs, specs in _plan()]
        + _bessel_cases()
        + _multiple_output_cases()
        + _hypergeometric_cases()
        + _float32_cases()
        + _numpy_cases()
        + _other_cases()
    )
    for case in result:
        if case.name in HEAVY:
            case.sizes = HEAVY_SIZES
        if case.name in SUBNORMAL:
            case.compare = close(atol=1e-300)
            case.compare_reason = SUBNORMAL_REASON
    return result
