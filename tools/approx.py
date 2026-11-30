# SPDX-License-Identifier: MIT
"""Generate polynomial approximations and constants for the kernels of every module.

Usage: .venv/bin/python tools/approx.py [--check]

Reads ``cpp/<module>/approx.toml`` and writes ``cpp/<module>/approx.inc`` for each module of
SPECS. Each entry approximates a function f on consecutive intervals of a variable t:

    f        expression in x, evaluated with ball arithmetic (functions are flint.arb methods)
    x        expression giving x in terms of t (default "t")
    breaks   interval end points in t; each interval gets one polynomial
    tolerance  largest relative error of the polynomial before its coefficients are rounded to
             float64 (the rounded error is reported in the output)
    precision  working precision in bits of the ball arithmetic (default PRECISION), for
             expressions that cancel more than it allows

On an interval [a, b] the polynomial is in s = (t - mid) * scale with mid = (a + b) / 2 and
scale = 2 / (b - a), so that s lies in [-1, 1]. It is the Chebyshev interpolant at the smallest
degree that meets the tolerance on a dense check grid, converted to the monomial basis in s and
rounded to float64; all pieces of an entry share that degree.

An entry with ``value`` is a constant instead: the expression rounded to float64, or, with
``split = true``, a double-double {hi, lo}. An entry with ``values`` and ``k = [first, last]`` is an
array of float64 constants, the expression evaluated at k = first .. last (double-doubles with
``split = true``). An entry with
``kind = "debye"`` and ``terms`` is the table of Debye's polynomials for the uniform asymptotic
expansions of Bessel functions. An entry with ``kind = "complex_taylor"`` is a grid of Taylor
polynomials of an analytic function (``f``: ``erfcx`` or ``rgamma``) over the square cells of
side ``step`` that tile ``x`` by ``y`` in the complex plane: on each cell the polynomial is in
s = (z - centre) * 2 / step with ``terms`` coefficients, and the reported error bounds the
neglected tail on the cell relative to the smallest |f| at its centre and corners.
An entry with ``kind = "temme_gamma"`` is the table of the coefficients c_k(eta) of Temme's
uniform expansion of the incomplete gamma function as power series in eta, each truncated
where its terms stay below ``threshold`` for |eta| <= ``eta`` and a >= ``a_min``.

``--check`` exits with status 1 when the committed file differs from what the specification gives.
"""

import argparse
import sys
import tomllib

import _cli
import flint

SPECS = [
    _cli.ROOT / "cpp" / module / "approx.toml" for module in ("base", "special", "array", "linalg")
]
PRECISION = 320
MAX_DEGREE = 40
CHECK_POINTS = 600


class _Namespace(dict):
    def __missing__(self, key: str) -> object:
        if hasattr(flint.arb, key):
            return lambda value, *rest: getattr(flint.arb(value), key)(*rest)
        raise NameError(key)


def _namespace(**values: object) -> _Namespace:
    space = _Namespace()
    space["pi"] = flint.arb.pi()
    space["arb"] = flint.arb
    space["euler"] = flint.arb.const_euler()
    space["gl_node"] = lambda n, k: flint.arb.legendre_p_root(
        int(n.unique_fmpz()), int(k.unique_fmpz()), weight=True
    )[0]
    space["gl_weight"] = lambda n, k: flint.arb.legendre_p_root(
        int(n.unique_fmpz()), int(k.unique_fmpz()), weight=True
    )[1]
    space["bernoulli"] = lambda n: flint.arb.bernoulli(int(n.unique_fmpz()))
    space.update(values)
    return space


def _evaluate(expression: str, **values: object) -> flint.arb:
    # Some functions lose most of the working precision in parts of their range (arb's K_nu
    # between its series and its asymptotic expansion): those points are evaluated again at up to
    # eight times the precision, at the midpoints of their arguments (whose radii, far below the
    # tolerance of any fit, would otherwise make the result unbounded).
    previous = flint.ctx.prec
    try:
        for _ in range(4):
            result = eval(expression, {"__builtins__": {}}, _namespace(**values))
            if result.is_finite() and result.rel_accuracy_bits() >= 120:
                return result
            flint.ctx.prec *= 2
            values = {
                k: flint.arb(v.mid()) if isinstance(v, flint.arb) else v for k, v in values.items()
            }
    finally:
        flint.ctx.prec = previous
    raise ArithmeticError(f"{expression} at {values} is not accurate enough")


def _chebyshev_to_monomial(coefficients: list[flint.arb]) -> list[flint.arb]:
    n = len(coefficients)
    out = [flint.arb(0)] * n
    previous, current = [flint.arb(1)], [flint.arb(0), flint.arb(1)]
    for k, a in enumerate(coefficients):
        if k == 0:
            basis = previous
        elif k == 1:
            basis = current
        else:
            following = [flint.arb(0)] * (k + 1)
            for i, c in enumerate(current):
                following[i + 1] += 2 * c
            for i, c in enumerate(previous):
                following[i] -= c
            previous, current = current, following
            basis = current
        for i, c in enumerate(basis):
            out[i] += a * c
    return out


def _fit(entry: dict, a: float, b: float, degree: int) -> tuple[list[float], float, float]:
    mid, scale = (a + b) / 2, 2 / (b - a)
    x_of = entry.get("x", "t")
    nodes = degree + 1
    values = []
    for j in range(nodes):
        s = (flint.arb.pi() * (2 * j + 1) / (2 * nodes)).cos()
        t = flint.arb(mid) + s / flint.arb(scale)
        values.append((s, _evaluate(entry["f"], x=_evaluate(x_of, t=t))))
    cheb = []
    for k in range(nodes):
        total = flint.arb(0)
        for s, f in values:
            total += f * (flint.arb(k) * s.acos()).cos()
        cheb.append(total * 2 / nodes / (2 if k == 0 else 1))
    exact = _chebyshev_to_monomial(cheb)
    coefficients = [float(c.mid()) for c in exact]
    worst = 0.0
    rounded = 0.0
    # Interior points only (end points may be removable singularities of f), plus two points
    # just inside the ends.
    edge = flint.arb(1) - flint.arb(2) ** -40
    grid = [flint.arb(-1) + flint.arb(2 * i + 1) / CHECK_POINTS for i in range(CHECK_POINTS)]
    for s in [-edge, *grid, edge]:
        t = flint.arb(mid) + s / flint.arb(scale)
        f = _evaluate(entry["f"], x=_evaluate(x_of, t=t))
        p = flint.arb(0)
        for c in reversed(exact):
            p = p * s + c
        q = flint.arb(0)
        for c in reversed(coefficients):
            q = q * s + flint.arb(c)
        worst = max(worst, float(abs((p - f) / f).mid()))
        rounded = max(rounded, float(abs((q - f) / f).mid()))
    return coefficients, worst, rounded


def _generate(name: str, entry: dict) -> tuple[str, int, float]:
    previous = flint.ctx.prec
    flint.ctx.prec = int(entry.get("precision", PRECISION))
    try:
        return _generate_fit(name, entry)
    finally:
        flint.ctx.prec = previous


def _generate_fit(name: str, entry: dict) -> tuple[str, int, float]:
    breaks = [float(v) for v in entry["breaks"]]
    tolerance = float(entry["tolerance"])
    for degree in range(1, MAX_DEGREE + 1):
        fits = [_fit(entry, a, b, degree) for a, b in zip(breaks, breaks[1:], strict=False)]
        worst = max(error for _, error, _ in fits)
        if worst <= tolerance:
            break
    else:
        raise ArithmeticError(f"{name}: no degree up to {MAX_DEGREE} meets the tolerance")
    pieces = []
    rounded = max(error for _, _, error in fits)
    for (a, b), (coefficients, _, _) in zip(
        zip(breaks, breaks[1:], strict=False), fits, strict=True
    ):
        text = ", ".join(c.hex() for c in coefficients)
        pieces.append(f"        {{{(a + b) / 2!r}, {2 / (b - a)!r}, {{{text}}}}},")
    count, size = len(breaks) - 1, degree + 1
    ident = _ident(name)
    breaks_text = ", ".join(repr(v) for v in breaks)
    text = (
        f"// {name}: {entry['f']} with x = {entry.get('x', 't')}; "
        f"degree {degree}, relative error {worst:.2e} ({rounded:.2e} with float64 coefficients).\n"
        f"inline constexpr Piecewise<{count}, {size}> {ident}{{\n"
        f"    {{{breaks_text}}},\n"
        f"    {{{{\n" + "\n".join(pieces) + "\n    }},\n};\n"
    )
    return text, degree, rounded


def _debye(name: str, entry: dict) -> str:
    """The Debye polynomials u_k(t), k < terms, exactly in rationals then rounded: u_0 = 1,
    u_(k+1)(t) = t^2 (1 - t^2) u_k'(t) / 2 + (1/8) integral_0^t (1 - 5 s^2) u_k(s) ds."""
    from fractions import Fraction

    def mul(p: list, q: list) -> list:
        r = [Fraction(0)] * (len(p) + len(q) - 1)
        for i, a in enumerate(p):
            for j, b in enumerate(q):
                r[i + j] += a * b
        return r

    polys = [[Fraction(1)]]
    for _ in range(entry["terms"] - 1):
        u = polys[-1]
        derivative = [i * c for i, c in enumerate(u)][1:] or [Fraction(0)]
        first = mul(
            [Fraction(0), Fraction(0), Fraction(1, 2), Fraction(0), Fraction(-1, 2)], derivative
        )
        integrand = mul([Fraction(1), Fraction(0), Fraction(-5)], u)
        second = [Fraction(0)] + [c / (8 * (i + 1)) for i, c in enumerate(integrand)]
        n = max(len(first), len(second))
        polys.append(
            [
                (first[i] if i < len(first) else 0) + (second[i] if i < len(second) else 0)
                for i in range(n)
            ]
        )
    width = max(len(q) for q in polys)
    rows = []
    for q in polys:
        values = [float(c) for c in q] + [0.0] * (width - len(q))
        rows.append("    {" + ", ".join(v.hex() for v in values) + "},")
    kind = f"std::array<std::array<double, {width}>, {len(polys)}>"
    return (
        f"// {name}: Debye polynomials u_k(t), coefficients of t^0 .. t^{width - 1}.\n"
        f"inline constexpr {kind} {_ident(name)}{{{{\n" + "\n".join(rows) + "\n}};\n"
    )


def _complex_taylor(name: str, entry: dict) -> tuple[str, float]:
    terms = entry["terms"]
    step = float(entry["step"])
    x0, x1 = (float(v) for v in entry["x"])
    y0, y1 = (float(v) for v in entry["y"])
    nx, ny = round((x1 - x0) / step), round((y1 - y0) / step)
    half = step / 2
    flint.ctx.cap = terms + 12
    rows = []
    worst = 0.0
    for i in range(nx):
        for j in range(ny):
            centre = flint.acb(x0 + (i + 0.5) * step, y0 + (j + 0.5) * step)
            s = flint.acb_series([centre, flint.acb(half)], prec=terms + 12)
            if entry["f"] == "erfcx":
                series = (s * s).exp() * s.erfc()
            elif entry["f"] == "rgamma":
                series = s.rgamma()
            else:
                raise ValueError(f"{name}: unknown function {entry['f']}")
            c = series.coeffs()
            for v in c:
                if v.rel_accuracy_bits() < 120:
                    raise ArithmeticError(f"{name}: coefficients not accurate enough")
            smallest = abs(c[0])
            for corner in (flint.acb(1, 1), flint.acb(1, -1), flint.acb(-1, 1), flint.acb(-1, -1)):
                value = flint.acb(0)
                for v in reversed(c):
                    value = value * corner + v
                smallest = min(smallest, abs(value))
            r = flint.arb(2).sqrt()
            tail = sum((abs(c[k]) * r**k for k in range(terms, len(c))), flint.arb(0))
            worst = max(worst, float((tail / smallest).mid()))
            re = ", ".join(float(v.real.mid()).hex() for v in c[:terms])
            im = ", ".join(float(v.imag.mid()).hex() for v in c[:terms])
            rows.append(f"        {{{re},\n         {im}}},")
    flint.ctx.cap = 10
    ident = _ident(name)
    text = (
        f"// {name}: Taylor polynomials of {entry['f']} on cells of side {step!r} over "
        f"[{x0!r}, {x1!r}] x [{y0!r}, {y1!r}] i; tail below {worst:.2e} relative.\n"
        f"inline constexpr TaylorGrid<{nx}, {ny}, {terms}> {ident}{{\n"
        f"    {x0!r}, {y0!r}, {step!r},\n"
        f"    {{{{\n" + "\n".join(rows) + "\n    }},\n};\n"
    )
    return text, worst


def _series_mul(p: list, q: list, n: int) -> list:
    from fractions import Fraction

    r = [Fraction(0)] * n
    for i, a in enumerate(p[:n]):
        if a:
            for j, b in enumerate(q[: n - i]):
                r[i + j] += a * b
    return r


def _temme_gamma(name: str, entry: dict) -> str:
    """Temme's coefficients (DLMF 8.12.8, 8.12.9) exactly in rationals, then rounded:
    c_0 = 1/(lambda - 1) - 1/eta and c_k = c_(k-1)'(eta) / eta + (-1)^k g_k / (lambda - 1), with
    eta^2 / 2 = lambda - 1 - log lambda and g_k the coefficients of Stirling's series of Gamma."""
    from fractions import Fraction
    from math import comb, factorial

    rows = entry["terms"]
    n = 2 * rows + 30
    # eta = mu sqrt(2 (mu - log1p mu) / mu^2), mu = lambda - 1; the square root of a series with
    # constant term 1 term by term.
    inner = [Fraction(2 * (-1) ** k, k + 2) for k in range(n)]
    root = [Fraction(1)] + [Fraction(0)] * (n - 1)
    for k in range(1, n):
        root[k] = (inner[k] - sum(root[j] * root[k - j] for j in range(1, k))) / 2
    eta_of_mu = [Fraction(0)] + root[: n - 1]
    # Reversion: mu(eta), term by term from eta(mu(eta)) = eta.
    mu = [Fraction(0), Fraction(1)] + [Fraction(0)] * (n - 2)
    for k in range(2, n):
        composed = [Fraction(0)] * (k + 1)
        power = [Fraction(1)] + [Fraction(0)] * k
        for j in range(1, k + 1):
            power = _series_mul(power, mu, k + 1)
            composed = [c + eta_of_mu[j] * v for c, v in zip(composed, power, strict=True)]
        mu[k] = -composed[k]
    # 1 / mu = (1 / eta) / (mu / eta): inv[j] is the coefficient of eta^(j - 1).
    ratio = mu[1:]
    inv = [Fraction(1)] + [Fraction(0)] * (n - 2)
    for k in range(1, n - 1):
        inv[k] = -sum(ratio[j] * inv[k - j] for j in range(1, k + 1))
    # Stirling's coefficients g_k: the exponential of sum B_2j / (2j (2j - 1)) w^(2j - 1).
    bern = [Fraction(1)]
    for k in range(1, 2 * rows + 2):
        bern.append(-sum(comb(k + 1, j) * bern[j] for j in range(k)) / (k + 1))
    log_series = [Fraction(0)] * (rows + 1)
    for j in range(1, rows + 1):
        if 2 * j - 1 <= rows:
            log_series[2 * j - 1] = bern[2 * j] / (2 * j * (2 * j - 1))
    g = [Fraction(1)] + [Fraction(0)] * rows
    term = [Fraction(1)] + [Fraction(0)] * rows
    for k in range(1, rows + 1):
        term = _series_mul(term, log_series, rows + 1)
        g = [a + b / factorial(k) for a, b in zip(g, term, strict=True)]
    coefficients = [inv[1:]]
    for k in range(1, rows):
        c = coefficients[-1]
        derivative = [i * c[i] for i in range(1, len(c))]
        if derivative[0] + (-1) ** k * g[k] != 0:
            raise ArithmeticError(f"{name}: c_{k} is not analytic at eta = 0")
        coefficients.append(
            [derivative[i + 1] + (-1) ** k * g[k] * inv[i + 1] for i in range(len(derivative) - 2)]
        )
    eta, a_min, threshold = float(entry["eta"]), float(entry["a_min"]), float(entry["threshold"])
    lengths = []
    for k, c in enumerate(coefficients):
        size = 0
        for i, v in enumerate(c):
            if abs(float(v)) * eta**i / a_min**k > threshold:
                size = i + 1
        if size >= len(c):
            raise ArithmeticError(f"{name}: c_{k} needs more terms")
        lengths.append(size)
    width = max(lengths)
    table = []
    for size, c in zip(lengths, coefficients, strict=True):
        values = [float(v) for v in c[:size]] + [0.0] * (width - size)
        table.append("    {" + ", ".join(v.hex() for v in values) + "},")
    kind = f"std::array<std::array<double, {width}>, {rows}>"
    sizes = ", ".join(str(v) for v in lengths)
    return (
        f"// {name}: Temme's c_k(eta), coefficients of eta^0 .. eta^{width - 1}, for |eta| <= {eta}"
        f" and a >= {a_min}.\n"
        f"inline constexpr {kind} {_ident(name)}{{{{\n" + "\n".join(table) + "\n}};\n"
        f"inline constexpr std::array<int, {rows}> {_ident(name)}Sizes{{{sizes}}};\n"
    )


def _ident(name: str) -> str:
    return "k" + "".join(part.capitalize() for part in name.split("_"))


def _constant(name: str, entry: dict) -> str:
    comment = f"// {name}: {entry.get('value') or entry.get('values')}\n"
    if "value" in entry:
        v = _evaluate(entry["value"])
        hi = float(v.mid())
        if entry.get("split"):
            lo = float((v - flint.arb(hi)).mid())
            return (
                comment
                + f"inline constexpr DoubleDouble {_ident(name)}{{{hi.hex()}, {lo.hex()}}};\n"
            )
        return comment + f"inline constexpr double {_ident(name)} = {hi.hex()};\n"
    first, last = entry["k"]
    balls = [_evaluate(entry["values"], k=flint.arb(k)) for k in range(first, last + 1)]
    if entry.get("split"):
        pairs = []
        for v in balls:
            hi = float(v.mid())
            pairs.append(f"{{{hi.hex()}, {float((v - flint.arb(hi)).mid()).hex()}}}")
        text = ",\n    ".join(pairs)
        return (
            comment + f"inline constexpr std::array<DoubleDouble, {len(pairs)}> "
            f"{_ident(name)}{{{{\n    {text},\n}}}};\n"
        )
    items = [float(v.mid()) for v in balls]
    text = ",\n    ".join(v.hex() for v in items)
    return (
        comment
        + f"inline constexpr std::array<double, {len(items)}> {_ident(name)}{{\n    {text},\n}};\n"
    )


def _render(spec_path: object) -> str:
    with spec_path.open("rb") as stream:
        spec = tomllib.load(stream)
    parts = ["// Generated by tools/approx.py from approx.toml; do not edit.\n"]
    for name, entry in spec.items():
        if "value" in entry or "values" in entry:
            parts.append(_constant(name, entry))
            continue
        if entry.get("kind") == "debye":
            parts.append(_debye(name, entry))
            continue
        if entry.get("kind") == "complex_taylor":
            text, worst = _complex_taylor(name, entry)
            print(f"{name}: tail {worst:.2e}", file=sys.stderr)
            parts.append(text)
            continue
        if entry.get("kind") == "temme_gamma":
            parts.append(_temme_gamma(name, entry))
            continue
        text, degree, worst = _generate(name, entry)
        print(f"{name}: degree {degree}, relative error {worst:.2e}", file=sys.stderr)
        parts.append(text)
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    flint.ctx.prec = PRECISION
    status = 0
    for spec_path in SPECS:
        output_path = spec_path.with_suffix(".inc")
        output = _render(spec_path)
        if args.check:
            current = output_path.read_text() if output_path.exists() else ""
            if current != output:
                name = output_path.relative_to(_cli.ROOT)
                print(f"{name} is not current; run tools/approx.py", file=sys.stderr)
                status = 1
            continue
        output_path.write_text(output)
    return status


if __name__ == "__main__":
    sys.exit(main())
