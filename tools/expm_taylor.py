# SPDX-License-Identifier: MIT
"""Compute the coefficients and thresholds of the Taylor schemes of the matrix exponential.

Usage: .venv/bin/python tools/expm_taylor.py [--check] [--search]

Writes ``cpp/linalg/expm_taylor.inc``; ``--check`` only compares it with the computed text (exit
status 1 when it differs); ``--search`` runs the multi-start search that chose the solutions below
and prints the candidates by the 1-norm of their coefficients.

The schemes evaluate the Taylor polynomial T_m(A) = sum_(k <= m) A^k / k! with fewer matrix
products than Horner or Paterson-Stockmeyer (Bader, Blanes and Casas, "Computing the matrix
exponential with an optimized Taylor polynomial approximation", Mathematics 7, 1174, 2019):

- m = 8, 3 products: A2 = A A, A4 = A2 (x1 A + x2 A2),
  A8 = (x3 A2 + A4)(x4 I + x5 A + x6 A2 + x7 A4), T8 = y0 I + y1 A + y2 A2 + A8.
- m = 12, 4 products: A2, A3 = A2 A, B1 .. B4 combinations of I, A, A2, A3, A6 = B3 + B4 B4,
  T12 = B1 + (B2 + A6) A6.
- m = 18, 5 products: A2, A3, A6 = A3 A3, B1 a combination of A, A2, A3, B2 .. B5 of I, A, A2,
  A3, A6 (B2 without I, B5 without I and A), A9 = B1 B5 + B4, T18 = B2 + (B3 + A9) A9.

The coefficients solve the equations "the scheme's polynomial equals T_m coefficient by
coefficient" (m + 1 equations), here by Newton's method in mpmath at 60 digits. The systems have
several real solutions and, for m = 8 and 12, free parameters; the paper's criterion picks the
solution whose coefficients have the smallest 1-norm, which limits rounding in the sums. The
search (``--search``: multi-start least squares in float64, then for m = 12 a constrained
minimization of the 1-norm) found, for m = 8, the smallest 1-norm near x3 = 2/3; for m = 12 a
minimum with the constant and linear coefficients of B1 and the constant of B4 at zero; for m = 18
the smallest of the isolated solutions, whose scale between B1 and B5 (B1 times c, B5 divided by
c) is then set so that both have the same 1-norm. Those choices are fixed below, with start
values rounded from the search; Newton's method then converges to the solution to full precision.

The thresholds theta_m bound the backward error: with h_m(x) = log(e^-x T_m(x)) =
sum_(k > m) c_k x^k, T_m(X) = exp(X + E) with ||E|| <= sum |c_k| ||X||^k, and theta_m is the
largest theta with sum_(k > m) |c_k| theta^(k-1) <= u (Al-Mohy and Higham, SIAM J. Matrix Anal.
Appl. 31, 970, 2009, section 3), for u = 2^-53 and 2^-24, from 250 terms of the series.
"""

import math
import pathlib
import sys

import mpmath

ROOT = pathlib.Path(__file__).resolve().parents[1]
TARGET = ROOT / "cpp" / "linalg" / "expm_taylor.inc"
DIGITS = 60
DEGREES = (1, 2, 4, 8, 12, 18)
SERIES_TERMS = 250

# The free parameter of degree 8 and the start values of the unknowns, from --search.
X3 = mpmath.mpf(2) / 3
START8 = [0.1084, 0.02709, 0.5468, 0.1611, 0.01409, 0.03379, 1.0, 1.0, 0.1355]
# Degree 12: B1 .. B4 over I, A, A2, A3, with B1[0] = B1[1] = B4[0] = 0.
START12 = [0.08774, 0.001784, 4.604, 0.9931, 0.1546, -0.001496, 0.2078, 0.1581, 0.02209,
           0.0124, 0.1318, 0.02028, 0.00676]  # fmt: skip
# Degree 18: B1 (A, A2, A3), B2 (A, A2, A3, A6), B3 and B4 (I, A, A2, A3, A6), B5 (A2, A3) with
# the coefficient of A6 in B5 fixed at C6 while solving (near the balanced scale).
C6 = mpmath.mpf("1.4e-5")
START18 = [0.1004, 0.008029, 0.0008921, 0.3979, 1.368, 0.4983, -0.0006379, -10.97, 1.680,
           0.05718, -0.006982, 3.350e-5, -0.09043, -0.06764, 0.06760, 0.02956, -1.392e-5,
           0.09234, 0.01694]  # fmt: skip


def mul(a, b):
    r = [mpmath.mpf(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            r[i + j] += x * y
    return r


def add(*ps):
    r = [mpmath.mpf(0)] * max(len(p) for p in ps)
    for p in ps:
        for i, x in enumerate(p):
            r[i] += x
    return r


def combination(coefficients, powers):
    """The polynomial sum c_k x^p_k."""
    r = [mpmath.mpf(0)] * (max(powers) + 1)
    for c, p in zip(coefficients, powers, strict=True):
        r[p] += c
    return r


def scheme8(v):
    x1, x2, x4, x5, x6, x7, y0, y1, y2 = v
    a4 = combination([x1, x2], [3, 4])
    a8 = mul(add(combination([X3], [2]), a4), add(combination([x4, x5, x6], [0, 1, 2]),
                                                 [x7 * t for t in a4]))  # fmt: skip
    return add(combination([y0, y1, y2], [0, 1, 2]), a8)


def blocks12(v):
    b1 = [0, 0, v[0], v[1]]
    b2 = list(v[2:6])
    b3 = list(v[6:10])
    b4 = [0, v[10], v[11], v[12]]
    return [b1, b2, b3, b4]


def scheme12(v):
    b1, b2, b3, b4 = (combination(b, [0, 1, 2, 3]) for b in blocks12(v))
    a6 = add(b3, mul(b4, b4))
    return add(b1, mul(add(b2, a6), a6))


SPAN18 = [0, 1, 2, 3, 6]


def blocks18(v, c6=C6):
    """B1 .. B5 of degree 18 over I, A, A2, A3, A6."""
    b1 = [0, v[0], v[1], v[2], 0]
    b2 = [0, v[3], v[4], v[5], v[6]]
    b3 = list(v[7:12])
    b4 = list(v[12:17])
    b5 = [0, 0, v[17], v[18], c6]
    return [b1, b2, b3, b4, b5]


def scheme18(v, c6=C6):
    b1, b2, b3, b4, b5 = (combination(b, SPAN18) for b in blocks18(v, c6))
    a9 = add(mul(b1, b5), b4)
    return add(b2, mul(add(b3, a9), a9))


def solve(scheme, start, m):
    """Newton's method on the relative coefficient equations of T_m."""
    taylor = [1 / mpmath.factorial(k) for k in range(m + 1)]

    def equations(*v):
        p = scheme(list(v))
        p = p + [mpmath.mpf(0)] * (m + 1 - len(p))
        return [(p[k] - taylor[k]) / taylor[k] for k in range(m + 1)]

    n = len(start)
    if n == m + 1:
        root = mpmath.findroot(equations, [mpmath.mpf(x) for x in start])
    else:
        # More equations than unknowns cannot happen; fewer would leave a family.
        raise ValueError(f"degree {m}: {n} unknowns for {m + 1} equations")
    v = [root[i] for i in range(n)]
    residual = max(abs(e) for e in equations(*v))
    if residual > mpmath.mpf(10) ** (-DIGITS + 10):
        raise RuntimeError(f"degree {m}: Newton's method stopped at residual {residual}")
    return v


def theta(m, u):
    """The largest theta with sum_(k > m) |c_k| theta^(k-1) <= u, h_m = log(e^-x T_m(x))."""
    n = SERIES_TERMS
    g = [mpmath.mpf(0)] * (n + 1)
    for k in range(n + 1):
        g[k] = mpmath.fsum((-1) ** (k - j) / (mpmath.factorial(k - j) * mpmath.factorial(j))
                           for j in range(min(k, m) + 1))  # fmt: skip
    # log g: k L_k = k g_k - sum_(j < k) j L_j g_(k-j), g_0 = 1.
    c = [mpmath.mpf(0)] * (n + 1)
    for k in range(1, n + 1):
        c[k] = g[k] - mpmath.fsum(j * c[j] * g[k - j] for j in range(1, k)) / k
    bound = [abs(x) for x in c]

    def excess(t):
        return mpmath.fsum(bound[k] * t ** (k - 1) for k in range(m + 1, n + 1)) - u

    lo, hi = mpmath.mpf(0), mpmath.mpf(1)
    while excess(hi) < 0:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if excess(mid) < 0 else (lo, mid)
    return lo


def literal(x) -> str:
    return float(x).hex()


def array(declaration, values) -> list[str]:
    """A C++ array definition, one value per line; nested lists are rows."""
    lines = [f"inline constexpr double {declaration} = {{"]
    for v in values:
        if isinstance(v, list):
            lines.append("    {")
            lines.extend(f"        {literal(x)}," for x in v)
            lines.append("    },")
        else:
            lines.append(f"    {literal(v)},")
    lines.append("};")
    return lines


def render() -> str:
    mpmath.mp.dps = DIGITS
    v8 = solve(scheme8, START8, 8)
    v12 = solve(scheme12, START12, 12)
    v18 = solve(scheme18, START18, 18)
    b18 = blocks18(v18)
    # B1 times c and B5 divided by c with equal 1-norms.
    c = mpmath.sqrt(sum(abs(x) for x in b18[4]) / sum(abs(x) for x in b18[0]))
    b18[0] = [x * c for x in b18[0]]
    b18[4] = [x / c for x in b18[4]]
    lines = ["// Generated by tools/expm_taylor.py; do not edit.", ""]
    lines.append("/** Degrees of the Taylor schemes. */")
    lines.append(f"inline constexpr int kTaylorDegrees[{len(DEGREES)}] = "
                 f"{{{', '.join(str(m) for m in DEGREES)}}};")  # fmt: skip
    for name, u in (("Double", mpmath.mpf(2) ** -53), ("Single", mpmath.mpf(2) ** -24)):
        lines.append(f"/** theta_m of those degrees for the unit roundoff of {name.lower()} "
                     "precision. */")  # fmt: skip
        lines += array(f"kTaylorTheta{name}[{len(DEGREES)}]", [theta(m, u) for m in DEGREES])
    lines.append("/** Degree 8: {x1, x2, x3, x4, x5, x6, x7, y0, y1, y2}. */")
    lines += array("kTaylor8[10]", v8[:2] + [X3] + v8[2:])
    lines.append("/** Degree 12: B1 .. B4, coefficients of I, A, A2, A3. */")
    lines += array("kTaylor12[4][4]", [list(map(mpmath.mpf, b)) for b in blocks12(v12)])
    lines.append("/** Degree 18: B1 .. B5, coefficients of I, A, A2, A3, A6. */")
    lines += array("kTaylor18[5][5]", [list(map(mpmath.mpf, b)) for b in b18])
    lines.append("")
    return "\n".join(lines)


def search() -> None:
    """Multi-start least squares in float64; candidates by the 1-norm of their coefficients."""
    import numpy as np
    from scipy.optimize import least_squares, minimize

    mpmath.mp.dps = 20
    rng = np.random.default_rng(1)

    def residual(scheme, m):
        taylor = np.array([1 / math.factorial(k) for k in range(m + 1)])

        def f(v):
            p = np.array([float(x) for x in scheme(list(v))])
            p = np.pad(p, (0, max(0, m + 1 - len(p))))[: m + 1]
            return (p - taylor) / taylor

        return f

    def report(label, found):
        found.sort(key=lambda t: t[0])
        shown = []
        for norm, v in found:
            if all(abs(norm - s) > 1e-6 for s in shown):
                shown.append(norm)
                print(label, f"{norm:.6f}", np.array2string(np.array(v), precision=4))
            if len(shown) == 5:
                break

    global X3
    for x3 in (0.5, 0.6, 2 / 3, 0.7, 0.8):
        X3 = mpmath.mpf(x3)
        f = residual(scheme8, 8)
        found = []
        for _ in range(50):
            s = least_squares(f, rng.standard_normal(9), xtol=1e-15, ftol=1e-15, gtol=1e-15)
            if np.max(abs(s.fun)) < 1e-10:
                found.append((float(np.sum(abs(s.x))) + x3, s.x))
        report(f"degree 8, x3 = {x3:.4f}:", found)
    X3 = mpmath.mpf(2) / 3

    def full12(v):
        b = [combination(v[4 * i : 4 * i + 4], [0, 1, 2, 3]) for i in range(4)]
        a6 = add(b[2], mul(b[3], b[3]))
        return add(b[0], mul(add(b[1], a6), a6))

    f = residual(full12, 12)
    found = []
    for _ in range(30):
        s = least_squares(f, rng.standard_normal(16), xtol=1e-15, ftol=1e-15, gtol=1e-15,
                          max_nfev=400)  # fmt: skip
        if np.max(abs(s.fun)) < 1e-9:
            o = minimize(lambda v: np.sum(np.sqrt(v * v + 1e-12)), s.x, method="SLSQP",
                         constraints=[{"type": "eq", "fun": f}],
                         options={"maxiter": 2000, "ftol": 1e-14})  # fmt: skip
            if np.max(abs(f(o.x))) < 1e-9:
                found.append((float(np.sum(abs(o.x))), o.x))
    report("degree 12:", found)

    f = residual(scheme18, 18)
    found = []
    for _ in range(100):
        start = rng.standard_normal(19) * rng.choice([0.01, 0.1, 1, 10])
        s = least_squares(f, start, xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=400)
        if np.max(abs(s.fun)) < 1e-10:
            b = [np.array(x, dtype=float) for x in blocks18(list(s.x))]
            c = math.sqrt(np.sum(abs(b[4])) / np.sum(abs(b[0])))
            found.append((float(sum(np.sum(abs(x)) for x in b) - np.sum(abs(b[0])) -
                                np.sum(abs(b[4])) + 2 * c * np.sum(abs(b[0]))), s.x))  # fmt: skip
    report("degree 18:", found)


def main() -> int:
    if "--search" in sys.argv[1:]:
        search()
        return 0
    text = render()
    if "--check" in sys.argv[1:]:
        if not TARGET.exists() or TARGET.read_text() != text:
            print(f"{TARGET.relative_to(ROOT)} is out of date; run tools/expm_taylor.py")
            return 1
        return 0
    TARGET.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
