# SPDX-License-Identifier: MIT
"""pystat.special: the shared call path, edge values and the integer functions."""

import math
import warnings

import numpy as np
import pytest

import pystat as pyst
from pystat.warnings import AccuracyWarning

S = pyst.special
REAL = [
    S.logistic,
    S.logit,
    S.softplus,
    S.erf,
    S.erfc,
    S.dawson,
    S.erf_inv,
    S.erfc_inv,
    S.gamma,
    S.log_gamma,
    S.reciprocal_gamma,
    S.zeta,
]
REAL2 = [
    S.log_add_exp,
    S.log_sub_exp,
    S.x_log_y,
    S.x_log1p_y,
    S.beta,
    S.log_beta,
    S.binomial,
    S.pochhammer,
]


@pytest.mark.parametrize("f", REAL)
def test_python_numbers_give_python_floats(f):
    assert isinstance(f(0.25), float)
    assert isinstance(f(0), float)
    assert f(math.nan) != f(math.nan)


@pytest.mark.parametrize("f", REAL)
def test_dtypes_of_array_results(f):
    x = pyst.array([0.25, 0.5])
    assert f(x).dtype == pyst.float64
    assert f(x.astype(pyst.float32)).dtype == pyst.float32
    assert f(pyst.array([0, 1], dtype=pyst.int32)).dtype == pyst.float64
    assert f(pyst.array([0, 1], dtype=pyst.uint8)).dtype == pyst.float64
    # float32 results are the float64 values rounded once.
    assert np.array_equal(
        np.asarray(f(x.astype(pyst.float32))), np.asarray(f(x)).astype(np.float32)
    )


COMPLEX = [S.gamma, S.log_gamma, S.erf, S.erfc]


@pytest.mark.parametrize("f", REAL + REAL2)
def test_complex_and_strings_are_rejected(f):
    args = (1j,) if f in REAL else (1j, 1.0)
    if f not in COMPLEX:
        with pytest.raises(TypeError, match="real"):
            f(*args)
    with pytest.raises(TypeError):
        f(*(pyst.array(["a"]),) * len(args))


def test_broadcasting_and_out():
    x = pyst.array([[0.0], [1.0]])
    y = pyst.array([0.0, 1.0, 2.0])
    r = S.log_add_exp(x, y)
    assert r.shape == (2, 3)
    out = pyst.zeros((2, 3))
    assert S.log_add_exp(x, y, out=out) is out
    assert np.array_equal(np.asarray(out), np.asarray(r))
    with pytest.raises(ValueError, match="shape and dtype"):
        S.log_add_exp(x, y, out=pyst.zeros((3, 2)))
    assert S.erf(pyst.array([0.5]), out=pyst.zeros(1)).shape == (1,)


def test_accuracy_warning_outside_the_guaranteed_domain():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        S.erfc(pyst.array([1.0, 30.0, 40.0]))
        S.erfc(math.inf)
        S.logit(2.0)
        S.logit(0.0)
        S.erfc(-30.0, scaled=True)
    messages = [str(w.message) for w in caught if issubclass(w.category, AccuracyWarning)]
    # Infinite arguments, nan results and exact limits (logit(0)) are silent; an overflow outside
    # the guaranteed domain (erfc(-30, scaled=True) is inf) warns.
    assert messages == [
        "erfc: 2 of 3 values lay outside the guaranteed accuracy domain and may be less accurate",
        "erfc: 1 of 1 values lay outside the guaranteed accuracy domain and may be less accurate",
    ]


def test_values_outside_the_mathematical_domain_are_nan():
    assert math.isnan(S.logit(-0.1)) and math.isnan(S.logit(1.1))
    assert math.isnan(S.erf_inv(1.5)) and math.isnan(S.erfc_inv(-1.0))
    assert math.isnan(S.log_sub_exp(0.0, 1.0))


def test_edge_values():
    assert S.erf(math.inf) == 1.0 and S.erf(-math.inf) == -1.0 and S.erf(-0.0) == 0.0
    assert math.copysign(1.0, S.erf(-0.0)) == -1.0
    assert S.erfc(-math.inf) == 2.0 and S.erfc(math.inf) == 0.0
    assert S.erfc(math.inf, scaled=True) == 0.0 and S.erfc(-30.0, scaled=True) == math.inf
    assert S.dawson(math.inf) == 0.0 and S.dawson(-0.0) == 0.0
    assert S.erf_inv(1.0) == math.inf and S.erf_inv(-1.0) == -math.inf
    assert S.erfc_inv(0.0) == math.inf and S.erfc_inv(2.0) == -math.inf and S.erfc_inv(1.0) == 0.0
    assert S.logit(0.0) == -math.inf and S.logit(1.0) == math.inf and S.logit(0.5) == 0.0
    assert S.logistic(-math.inf) == 0.0 and S.logistic(math.inf) == 1.0
    assert S.softplus(-math.inf) == 0.0 and S.softplus(1000.0) == 1000.0
    assert S.log_add_exp(-math.inf, -math.inf) == -math.inf
    assert S.log_add_exp(math.inf, math.inf) == math.inf
    assert S.log_add_exp(0.0, -math.inf) == 0.0
    assert S.log_sub_exp(0.0, 0.0) == -math.inf and S.log_sub_exp(1.0, -math.inf) == 1.0
    assert S.x_log_y(0.0, 0.0) == 0.0 and S.x_log1p_y(0.0, -1.0) == 0.0
    assert math.isnan(S.x_log_y(0.0, math.nan))


def test_inverse_functions_round_trip():
    y = np.linspace(-0.999, 0.999, 2001)
    x = np.asarray(S.erf_inv(pyst.array(y.tolist())))
    assert np.allclose(np.asarray(S.erf(pyst.array(x.tolist()))), y, rtol=0, atol=4e-16)
    q = np.logspace(-300, 0, 301)
    z = np.asarray(S.erfc_inv(pyst.array(q.tolist())))
    # erfc_inv(1e-300) lies just beyond the guaranteed domain of erfc.
    with pyst.warnings.ignore(AccuracyWarning):
        back = np.asarray(S.erfc(pyst.array(z.tolist())))
    # erfc has condition number about 2 z^2 at z, which amplifies the rounding of z.
    assert np.all(np.abs(back - q) <= q * 4e-16 * (2 + 2 * z**2))


def test_gcd_and_lcm():
    assert S.gcd(12, 18) == 6 and S.gcd(-12, 18) == 6 and S.gcd(0, 0) == 0 and S.gcd(0, -5) == 5
    assert S.lcm(4, 6) == 12 and S.lcm(-4, 6) == 12 and S.lcm(0, 7) == 0
    a = pyst.array([12, 7, 0], dtype=pyst.int32)
    g = S.gcd(a, 4)
    assert g.dtype == pyst.int32 and np.asarray(g).tolist() == [4, 1, 4]
    assert S.lcm(pyst.array([200], dtype=pyst.uint8), pyst.array([3], dtype=pyst.uint8)).dtype == (
        pyst.uint8
    )
    # Results wrap like integer arithmetic.
    assert np.asarray(S.lcm(pyst.array([200], dtype=pyst.uint8), 3)).tolist() == [600 % 256]
    assert S.gcd(-(2**63), 0) == -(2**63)
    rng = np.random.default_rng(3)
    a, b = rng.integers(-(10**9), 10**9, 1000), rng.integers(-(10**9), 10**9, 1000)
    assert np.asarray(S.gcd(pyst.array(a.tolist()), pyst.array(b.tolist()))).tolist() == [
        math.gcd(int(u), int(v)) for u, v in zip(a, b, strict=True)
    ]
    for bad in [1.5, True, pyst.array([1.0])]:
        with pytest.raises(TypeError, match="integer"):
            S.gcd(bad, 2)


def test_results_do_not_depend_on_the_thread_count():
    x = pyst.array(np.linspace(-8, 8, 300_001).tolist())
    old = pyst.get_num_threads()
    try:
        pyst.set_num_threads(1)
        one = np.asarray(S.erfc(x)).tobytes()
        pyst.set_num_threads(old)
        assert np.asarray(S.erfc(x)).tobytes() == one
    finally:
        pyst.set_num_threads(old)


def test_error_messages_say_how_to_fix():
    with pytest.raises(
        TypeError,
        match=r"^erf: expected a pystat.ndarray or a Python number for 'x', got list; "
        r"convert with pyst.array\(x\)",
    ):
        S.erf([0.5])
    with pytest.raises(TypeError, match=r"^gamma: .* for 'x', got tuple; convert with"):
        S.gamma((1.0,))
    with pytest.raises(TypeError, match=r"^logit: 'p' must be real, got complex; .*pyst.real\(p\)"):
        S.logit(1j)
    with pytest.raises(TypeError, match=r"^log_beta: 'b' must be real, got an array of dtype comp"):
        S.log_beta(1.0, pyst.array([1j]))
    with pytest.raises(
        TypeError, match=r"^beta: 'b' must hold numbers, got an array of dtype string; .*astype"
    ):
        S.beta(1.0, pyst.array(["a"]))
    with pytest.raises(TypeError, match=r"^gcd: 'a' must be an integer .*, got float; pass an int"):
        S.gcd(1.5, 2)
    with pytest.raises(TypeError, match=r"^lcm: 'b' must be an integer .*; convert with b.astype"):
        S.lcm(2, pyst.array([1.0]))
    with pytest.raises(TypeError, match=r"^gamma_inc: 'upper' must be True or False, got int; "):
        S.gamma_inc(1.0, 1.0, upper=1)
    with pytest.raises(ValueError, match=r"^lambert_w: 'branch' must be 0 or -1, got 1; "):
        S.lambert_w(1.0, branch=1)


def test_options_are_keyword_only():
    calls = [
        lambda: S.zeta(2.0, 1.0),
        lambda: S.elliptic_k(0.5, 1.0),
        lambda: S.elliptic_e(0.5, 1.0),
        lambda: S.elliptic_pi(0.2, 0.5, 1.0),
    ]
    for call in calls:
        with pytest.raises(TypeError):
            call()
    assert S.zeta(2.0, q=1.0) == S.zeta(2.0)
    assert S.elliptic_k(0.5, phi=math.pi / 2) == pytest.approx(S.elliptic_k(0.5), rel=1e-15)


def test_renamed_functions_have_no_aliases():
    for old in ["erfinv", "erfcinv", "xlogy", "xlog1py"]:
        assert not hasattr(S, old)
    assert S.erf_inv(S.erf(0.25)) == pytest.approx(0.25, rel=1e-15)
    assert S.x_log_y(2.0, math.e) == 2.0 and S.x_log1p_y(0.0, -1.0) == 0.0


def test_multi_output_functions_compute_all_results_together():
    x = pyst.linspace(-5.0, 5.0, 1001)
    s, c = S.fresnel(x)
    assert (s.dtype, c.dtype) == (pyst.float64, pyst.float64)
    assert S.fresnel(2.5) == (np.asarray(s)[750], np.asarray(c)[750])
    sn, cn, dn = S.jacobi_elliptic(x, 0.5)
    assert S.jacobi_elliptic(np.asarray(x)[10].item(), 0.5) == (
        np.asarray(sn)[10],
        np.asarray(cn)[10],
        np.asarray(dn)[10],
    )
    # One warning per call, however many results lie outside their domains.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        S.jacobi_elliptic(pyst.array([1.0, 2.0]), 0.995)
    assert len([w for w in caught if issubclass(w.category, AccuracyWarning)]) == 1


def test_calls_from_several_threads():
    import threading

    x = pyst.linspace(-4.0, 4.0, 200_001)
    expected = np.asarray(S.erfc(x)).tobytes()
    results = []

    def work():
        results.append(np.asarray(S.erfc(x)).tobytes())

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == [expected] * 4
