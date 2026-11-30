# SPDX-License-Identifier: MIT
"""Reference values: generation from the contract files, storage and loading.

Usage: .venv/bin/python tools/refs.py [MODULE ...] [--match PATTERN] [--jobs N] [--sweep] [--force]

Each contract entry with ``reference = "arb"`` is evaluated with ball arithmetic at increasing
precision until the result is known to better than 2^-60 relative (or below an absolute floor),
then rounded to float64. An entry with ``reference = "arb-root"`` describes an inverse function:
``expression`` is the forward function, monotone in the input named by ``unknown`` (a positive
number), and ``target`` names the input that holds the forward value. The reference is the
float64 nearest to the root, found by bisection over the float64 bit patterns with the sign of
``expression - target`` decided in ball arithmetic; ``bracket = [low, high]`` limits the search
(for example to (0, 1)). An entry with ``envelope`` (an expression) also stores the envelope of
an oscillating function, so that its error can be measured against the envelope. An entry with
``condition`` (an expression) also stores the condition number of the function, so that its
error can be measured relative to it where the problem is ill-conditioned.

An entry with ``tolerance_ulp_float32`` (real) or ``tolerance_ulp_complex64`` (complex) is also
measured in that dtype, as the entry ``<name>_<dtype>``: its domain boxes are clipped to the
float32 range, magnitudes are sampled down to the smallest float32 subnormal, and every sampled
input is rounded to float32 before the reference is evaluated, so that the reference belongs to
the input the function actually receives. A domain box with ``dtypes`` belongs only to the
entries of the dtypes it lists (for example a range whose results overflow in float32).

The small set (``points``) is stored in ``refs/data`` and committed; the sweep set
(``sweep_points``, ``--sweep``) goes to ``refs/cache`` and is not committed. Entries whose
value-determining contract fields and GENERATOR_VERSION have not changed are skipped.
"""

import array
import hashlib
import json
import math
import multiprocessing
import pathlib
import random
import struct
import sys
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass

import _cli

CONTRACTS = _cli.ROOT / "contracts"
DATA = _cli.ROOT / "refs" / "data"
CACHE = _cli.ROOT / "refs" / "cache"

START_BITS = 96
MAX_BITS = 8192
# Largest number of points per work unit of the reference pool.
CHUNK_POINTS = 32
# Precision at which a result that is still not finite is taken to be nan.
NONFINITE_BITS = 1536
RELATIVE_RADIUS = 2.0**-60
ABSOLUTE_FLOOR = 2.0**-1074
# Smallest magnitude of log-uniform sampling over an interval that contains zero; an interval
# with a positive lower bound samples down to that bound, subnormal numbers included.
SMALLEST_MAGNITUDE = 1e-300
FLOAT32_MAX = 3.4028234663852886e38
FLOAT32_SMALLEST = 2.0**-149
# The narrow dtypes in which an entry is measured a second time, by the key of its tolerance.
NARROW_DTYPES = {"tolerance_ulp_float32": "float32", "tolerance_ulp_complex64": "complex64"}


@dataclass
class Entry:
    module: str
    name: str
    table: dict

    @property
    def ident(self) -> str:
        return f"{self.module}/{self.name}"


def load_contracts(modules: list[str]) -> list[Entry]:
    files = sorted(CONTRACTS.glob("*.toml"))
    entries = []
    for path in files:
        if modules and path.stem not in modules:
            continue
        with path.open("rb") as stream:
            for name, table in tomllib.load(stream).items():
                check_keyword_inputs(f"{path.stem}/{name}", table)
                entries.append(Entry(path.stem, name, table))
                for key, dtype in NARROW_DTYPES.items():
                    if key in table:
                        narrow = {k: v for k, v in table.items() if k not in NARROW_DTYPES}
                        narrow.update(dtype=dtype, tolerance_ulp=table[key])
                        entries.append(Entry(path.stem, f"{name}_{dtype}", narrow))
    return entries


def is_narrow(table: dict) -> bool:
    """True for the float32 or complex64 variant of an entry."""
    return table.get("dtype") in ("float32", "complex64")


def entry_dtype(table: dict) -> str:
    """The dtype in which an entry is measured."""
    return table.get("dtype", "complex128" if table.get("argument") == "complex" else "float64")


def round_float32(value: float) -> float:
    """`value` rounded to the nearest float32 (ties to even), as a float; inf when it overflows."""
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def check_keyword_inputs(ident: str, table: dict) -> None:
    """Inputs passed by keyword are the last inputs, so that `inputs` stays in call order."""
    keywords = table.get("keyword_inputs", [])
    inputs = table.get("inputs", [])
    if keywords and inputs[len(inputs) - len(keywords) :] != keywords:
        raise ValueError(f"{ident}: keyword_inputs {keywords} are not the last inputs {inputs}")


# Bump when sampling or evaluation changes in a way that changes stored values. Formatting or
# refactoring this file must not invalidate the stored sets, so the file contents are not hashed.
GENERATOR_VERSION = 2
# Only these contract fields influence the stored values; tolerances and paths do not.
VALUE_FIELDS = (
    "reference",
    "expression",
    "inputs",
    "domain",
    "unknown",
    "target",
    "bracket",
    "envelope",
    "dtype",
    "condition",
)
# Expressions stored as extra columns next to the reference.
EXTRA_COLUMNS = ("envelope", "condition")


def entry_key(entry: Entry, sweep: bool) -> str:
    # Absent optional fields are left out, so adding a new optional field keeps existing keys.
    fields = {name: entry.table[name] for name in VALUE_FIELDS if name in entry.table}
    text = json.dumps([GENERATOR_VERSION, fields, sweep], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _seed(entry: Entry, index: int, sweep: bool) -> int:
    digest = hashlib.sha256(f"{entry.ident}/{index}/{sweep}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def _sample_interval(
    rng: random.Random,
    low: float,
    high: float,
    rule: str,
    smallest: float = SMALLEST_MAGNITUDE,
) -> float:
    if rule == "uniform":
        return rng.uniform(low, high)
    if low == high:
        return low
    if rule in ("log", "log-symmetric") and high <= 0.0:
        # A negative interval: magnitudes log-uniform in [|high|, |low|].
        return -_sample_interval(rng, -high, -low, rule, smallest)
    if rule in ("log", "log-symmetric"):
        sign = 1.0
        if rule == "log-symmetric" and low < 0.0 < high:
            sign = -1.0 if rng.random() < -low / (high - low) else 1.0
        top = abs(low) if sign < 0 else high
        # A one-signed interval keeps its own lower bound, so subnormal magnitudes can be asked
        # for; an interval through zero starts at `smallest`. Float32 sampling never goes below
        # the float32 subnormals.
        bottom = min(abs(low), abs(high)) if low * high > 0 else smallest
        if smallest > SMALLEST_MAGNITUDE:
            bottom = max(bottom, smallest)
            top = max(top, bottom)
        # exp of log(top) may round above top (to inf for the largest float64).
        value = min(top, math.exp(rng.uniform(math.log(bottom), math.log(top))))
        return sign * value
    raise ValueError(f"unknown sampling rule {rule!r}")


def _clip_float32(interval: list[float]) -> list[float]:
    return [min(max(float(v), -FLOAT32_MAX), FLOAT32_MAX) for v in interval]


def _narrow_points(
    entry: Entry, domain: dict, points: list[tuple[float, ...]]
) -> list[tuple[float, ...]]:
    """`points` rounded to float32, without those that rounding moves out of the box (onto a pole
    at its end, say) and, for a complex argument, those with a part that rounds to zero: that puts
    the point on an axis, where ball arithmetic does not carry the sign of zero (such points are
    left to the special-value tests)."""
    inputs = entry.table["inputs"]
    complex_argument = entry.table.get("argument") == "complex"
    kept = []
    for point in points:
        rounded = tuple(round_float32(v) for v in point)
        inside = all(
            domain[name][0] <= v <= domain[name][1] for name, v in zip(inputs, rounded, strict=True)
        )
        on_axis = complex_argument and any(
            a != 0.0 and b == 0.0 for a, b in zip(point, rounded, strict=True)
        )
        if inside and not on_axis:
            kept.append(rounded)
    return kept


def sample_points(entry: Entry, sweep: bool) -> list[tuple[float, ...]]:
    inputs = entry.table["inputs"]
    narrow = is_narrow(entry.table)
    smallest = FLOAT32_SMALLEST if narrow else SMALLEST_MAGNITUDE
    dtype = entry_dtype(entry.table)
    points: list[tuple[float, ...]] = []
    for index, original in enumerate(entry.table["domain"]):
        if dtype not in original.get("dtypes", [dtype]):
            continue
        domain = dict(original)
        if narrow:
            for name in inputs:
                domain[name] = _clip_float32(domain[name])
        rng = random.Random(_seed(entry, index, sweep))
        count = domain["sweep_points" if sweep else "points"]
        rule = domain.get("sampling", "uniform")
        # Boundaries, zero and +-1 inside the domain are always included.
        box: list[tuple[float, ...]] = []
        if len(inputs) == 1:
            low, high = domain[inputs[0]]
            for value in (low, high, 0.0, 1.0, -1.0):
                if low <= value <= high:
                    box.append((value,))
        integers = domain.get("integers", [])
        for _ in range(max(0, count - len(box))):
            point = (_sample_interval(rng, *domain[name], rule, smallest) for name in inputs)
            # Inputs listed in `integers` (orders, degrees) are rounded to whole numbers.
            box.append(
                tuple(
                    float(round(v)) if name in integers else v
                    for name, v in zip(inputs, point, strict=True)
                )
            )
        points += _narrow_points(entry, domain, box) if narrow else box
    return points


def _gamma_p(a: object, x: object) -> object:
    """Regularized lower incomplete gamma P(a, x) with a certified error bound.

    For x < a the power series x^a e^-x / Gamma(a + 1) * sum x^n / ((a + 1) ... (a + n)) is summed
    in ball arithmetic and the tail after the last term t, which decreases with ratio at most
    r = x / (a + n + 1), is bounded by t r / (1 - r). For x >= a, 1 - Q(a, x) loses nothing.
    (flint's own lower incomplete gamma is unreliable for large a.)
    """
    import flint

    arb = flint.arb
    if not float(x.mid()) < float(a.mid()):
        return 1 - x.gamma_upper(a, 1)
    target = arb(2) ** (-(flint.ctx.prec + 8))
    total, term, n = arb(1), arb(1), 0
    while True:
        n += 1
        term = term * x / (a + n)
        total += term
        ratio = x / (a + n + 1)
        if ratio < 1 and term < total * target:
            break
    bound = term * ratio / (1 - ratio)
    total += arb(0, float(bound.upper()) * 2)
    return (a * x.log() - x - (a + 1).lgamma()).exp() * total


def _beta_small_side_lower(x: object, a: object, b: object) -> bool:
    """True when I_x(a, b) is the smaller side (x below the mean a / (a + b))."""
    return float(x.mid()) < float((a / (a + b)).mid())


def _beta_i(x: object, a: object, b: object) -> object:
    """Regularized incomplete beta I_x(a, b) for the reference values.

    The smaller of I and 1 - I is evaluated directly by flint (I_x(a, b), or I_(1-x)(b, a) for the
    complement) and the larger one as 1 minus it: subtracting a tiny value from 1 is cheap in ball
    arithmetic, while recovering a tiny value from 1 minus something close to 1 needs as many bits
    as the value has leading zeros.
    """
    if _beta_small_side_lower(x, a, b):
        return _probability(x.beta_lower(a, b, 1))
    return 1 - _probability((1 - x).beta_lower(b, a, 1))


def _probability(value: object) -> object:
    """A regularized incomplete beta ball intersected with [0, 1]: at low precision flint may
    return balls of enormous radius for tiny parameters, whose midpoint can lie far outside."""
    import flint

    unit = flint.arb(0.5, 0.5)
    return value.intersection(unit) if value.overlaps(unit) else value


def _beta_j(x: object, a: object, b: object) -> object:
    """1 - I_x(a, b), likewise."""
    if _beta_small_side_lower(x, a, b):
        return 1 - _probability(x.beta_lower(a, b, 1))
    return _probability((1 - x).beta_lower(b, a, 1))


def _acb_real(name: str):
    """A flint.acb function of real arguments, returning its real part (an arb ball)."""

    def call(*args: object) -> object:
        import flint

        return getattr(flint.acb, name)(*(flint.acb(a) for a in args)).real

    return call


def _jacobi(which: int):
    """Jacobi sn, cn or dn (which = 0, 1, 2) of u with parameter 0 < m < 1, from theta functions:
    with tau = i K' / K and z = u / (2K), sn = theta3(0)/theta2(0) * theta1(z)/theta4(z),
    cn = theta4(0)/theta2(0) * theta2(z)/theta4(z), dn = theta4(0)/theta3(0) * theta3(z)/theta4(z)
    (flint's theta functions take the argument in units of pi)."""

    def call(u: object, m: object) -> object:
        import flint

        acb = flint.acb
        k = acb.elliptic_k(acb(m))
        kp = acb.elliptic_k(1 - acb(m))
        tau = acb(0, 1) * kp / k
        t1, t2, t3, t4 = acb.modular_theta(acb(u) / (2 * k), tau)
        _, s2, s3, s4 = acb.modular_theta(acb(0), tau)
        values = (s3 / s2 * t1 / t4, s4 / s2 * t2 / t4, s4 / s3 * t3 / t4)
        return values[which].real

    return call


def _owens_t(h: object, a: object) -> object:
    """Owen's T by rigorous integration for |a| <= 1, and for |a| > 1 by the identity
    T(h, a) = (Q(h) + Q(ah)) / 2 - Q(h) Q(ah) - T(ah, 1/a), Q the upper normal tail."""
    import flint

    arb = flint.arb
    h = abs(h)
    sign = -1 if float(a.mid()) < 0 else 1
    a = abs(a)
    if float(a.mid()) <= 1:
        value = flint.acb.integral(
            lambda x, _: (-(h * h) * (1 + x * x) / 2).exp() / (1 + x * x), 0, a
        ).real / (2 * arb.pi())
        return sign * value

    def q(x: object) -> object:
        return (x / arb(2).sqrt()).erfc() / 2

    qh, qah = q(h), q(a * h)
    return sign * ((qh + qah) / 2 - qh * qah - _owens_t(a * h, 1 / a))


def _log_abs_gamma(x: object) -> object:
    """log |Gamma(x)|, and the exact limit inf at the poles x = 0, -1, -2, ..., where ball
    arithmetic gives an unbounded ball. Negative x uses the reflection
    log pi - log |sin(pi x)| - log Gamma(1 - x)."""
    import flint

    if x.is_exact() and x.is_integer() and float(x.mid()) <= 0:
        return math.inf
    if float(x.mid()) > 0:
        return x.lgamma()
    return flint.arb.pi().log() - abs(x.sin_pi()).log() - (1 - x).lgamma()


def _elliptic_rg(x: object, y: object, z: object) -> object:
    """Carlson's R_G from R_F and R_D (DLMF 19.21.10) with the largest argument as z:
    2 R_G = z R_F - (x - z)(y - z) R_D / 3 + sqrt(x y / z). flint's own R_G loses all accuracy for
    very unequal arguments (it is not finite at (1, 0.1, 1e-300)); ball arithmetic absorbs the
    cancellation of the three terms by raising the precision."""
    x, y, z = sorted((x, y, z), key=lambda v: float(v.mid()))
    if x.is_zero() and y.is_zero():
        return z.sqrt() / 2
    rf = _acb_real("elliptic_rf")(x, y, z)
    rd = _acb_real("elliptic_rd")(x, y, z)
    return (z * rf - (x - z) * (y - z) * rd / 3 + (x * y / z).sqrt()) / 2


def _tiny_order(nu: object) -> object:
    return 0 * nu if abs(float(nu.mid())) < 1e-100 else nu


def _arb_namespace(flint_module: object) -> dict:
    arb = flint_module.arb  # type: ignore[attr-defined]

    class Methods(dict):
        def __missing__(self, key: str) -> object:
            if hasattr(arb, key):
                return lambda value, *rest: getattr(value, key)(*rest)
            raise NameError(key)

    namespace = Methods()
    namespace["gamma_p"] = _gamma_p
    namespace["beta_i"] = _beta_i
    namespace["beta_j"] = _beta_j
    namespace["lambertw_m1"] = lambda x: x.lambertw(-1)
    namespace["log_abs_gamma"] = _log_abs_gamma
    namespace["abs"] = abs
    namespace["atan2"] = lambda y, x: flint_module.arb.atan2(y, x)  # type: ignore[attr-defined]
    # The real cube root, odd in x.
    namespace["cbrt"] = lambda x: (
        x if x.is_zero() else (abs(x).root(3) if x > 0 else -abs(x).root(3))
    )
    # Complex arguments: cx(x, y) is x + i y; re and im take the parts of a complex ball.
    namespace["cx"] = flint_module.acb  # type: ignore[attr-defined]
    namespace["re"] = lambda value: value.real
    namespace["im"] = lambda value: value.imag
    namespace["erfcx"] = lambda z: (z * z).exp() * z.erfc()
    for name in (
        "elliptic_rf",
        "elliptic_rd",
        "elliptic_rj",
        "elliptic_k",
        "elliptic_e",
        "elliptic_pi",
        "elliptic_f",
        "elliptic_e_inc",
        "elliptic_pi_inc",
    ):
        namespace[name] = _acb_real(name)
    namespace["elliptic_rg"] = _elliptic_rg
    namespace["owens_t"] = _owens_t
    namespace["bessel_i_scaled"] = lambda x, nu: x.bessel_i(nu, scaled=True)
    # K is even and smooth in the order: below |nu| = 1e-100, K_nu = K_0 to far beyond float64
    # precision, and flint cannot evaluate such tiny non-zero orders.
    namespace["bessel_k_scaled"] = lambda x, nu: x.bessel_k(_tiny_order(nu), scaled=True)
    namespace["bessel_k_safe"] = lambda x, nu: x.bessel_k(_tiny_order(nu))
    namespace["jacobi_sn"] = _jacobi(0)
    namespace["jacobi_cn"] = _jacobi(1)
    namespace["jacobi_dn"] = _jacobi(2)
    return namespace


def evaluate(expression: str, inputs: list[str], point: tuple[float, ...]) -> float:
    """Evaluate `expression` at `point` to float64 with a certified error below the threshold."""
    import flint

    namespace = _arb_namespace(flint)
    bits = START_BITS
    while bits <= MAX_BITS:
        flint.ctx.prec = bits
        namespace["pi"] = flint.arb.pi()
        namespace["euler"] = flint.arb.const_euler()
        for name, value in zip(inputs, point, strict=True):
            namespace[name] = flint.arb(value)
        result = eval(expression, {"__builtins__": {}}, namespace)
        if isinstance(result, float):
            # An exact value from a helper of the namespace (an infinite limit at a pole).
            return result
        if not result.is_finite():
            # A ball may be unbounded only because the precision is too low; nan and poles stay
            # unbounded at every precision.
            if bits >= NONFINITE_BITS:
                return math.nan
            bits *= 2
            continue
        mid, rad = float(result.mid()), float(result.rad())
        if rad <= ABSOLUTE_FLOOR or (mid != 0.0 and rad <= RELATIVE_RADIUS * abs(mid)):
            return mid
        bits *= 2
    raise ArithmeticError(f"{expression} at {point} did not reach the target precision")


REFERENCE_KINDS = ("arb", "arb-root")


def _sign(expression: str, values: dict[str, object], target: float) -> int | None:
    """The sign of expression - target, decided with increasing precision (None if undecidable)."""
    import flint

    namespace = _arb_namespace(flint)
    bits = START_BITS
    while bits <= MAX_BITS:
        flint.ctx.prec = bits
        namespace["pi"] = flint.arb.pi()
        namespace["euler"] = flint.arb.const_euler()
        for name, value in values.items():
            namespace[name] = flint.arb(value)
        difference = eval(expression, {"__builtins__": {}}, namespace) - flint.arb(target)
        if difference.is_finite():
            if difference > 0:
                return 1
            if difference < 0:
                return -1
            if difference.is_zero():
                return 0
        bits *= 2
    return None


def _rises(
    expression: str, values: dict[str, float], unknown: str, low: float, high: float
) -> bool:
    """True when the expression is larger at `unknown = high` than at `low` (ball arithmetic with
    increasing precision; the two values may agree to far more than float64 precision)."""
    import flint

    namespace = _arb_namespace(flint)
    bits = START_BITS
    while bits <= MAX_BITS:
        flint.ctx.prec = bits
        namespace["pi"] = flint.arb.pi()
        namespace["euler"] = flint.arb.const_euler()
        for name, value in values.items():
            namespace[name] = flint.arb(value)
        ends = []
        for x in (low, high):
            namespace[unknown] = flint.arb(x)
            ends.append(eval(expression, {"__builtins__": {}}, namespace))
        difference = ends[1] - ends[0]
        if difference.is_finite() and (difference > 0 or difference < 0):
            return bool(difference > 0)
        bits *= 2
    return False


def evaluate_root(table: dict, point: tuple[float, ...]) -> float:
    """The float64 nearest to the root in `unknown` of expression(...) = target."""
    import struct

    inputs, unknown, target = table["inputs"], table["unknown"], table["target"]
    values = dict(zip(inputs, point, strict=True))
    goal = values.pop(target)
    if not math.isfinite(goal):
        return math.nan

    def sign_at(x: float) -> int:
        return _sign(table["expression"], {**values, unknown: x}, goal)

    def from_bits(b: int) -> float:
        return struct.unpack("<d", struct.pack("<Q", b))[0]

    def to_bits(v: float) -> int:
        return struct.unpack("<Q", struct.pack("<d", v))[0]

    # The search runs over the positive doubles inside `bracket` (default: all of them).
    bracket = table.get("bracket", [5e-324, 1.7976931348623157e308])
    low, high = to_bits(float(bracket[0])), to_bits(float(bracket[1]))
    s_low, s_high = sign_at(from_bits(low)), sign_at(from_bits(high))
    if s_low is not None and s_low == s_high and s_low != 0 and low == 1:
        # Both ends on one side of the target. When the function rises from the lower end
        # towards a target below it (or falls towards one above it), the root lies below the
        # smallest subnormal and rounds to 0 or to that number: the sign at their midpoint
        # 2^-1075 decides. A root beyond the upper end has no reference.
        if _rises(table["expression"], values, unknown, from_bits(low), from_bits(high)) == (
            s_low > 0
        ):
            import flint

            s_zero = _sign(table["expression"], {**values, unknown: flint.arb(2) ** -1075}, goal)
            return 0.0 if s_zero == s_low else from_bits(1)
    if s_low is None or s_high is None or s_low == 0 or s_high == 0 or s_low == s_high:
        return math.nan
    while high - low > 1:
        middle = (low + high) // 2
        s = sign_at(from_bits(middle))
        if s is None:
            return math.nan
        if s == 0:
            return from_bits(middle)
        if s == s_low:
            low = middle
        else:
            high = middle
    # The root lies between two adjacent doubles; the sign at their exact midpoint (an arb value)
    # picks the nearer one.
    import flint

    x_low, x_high = from_bits(low), from_bits(high)
    middle = (flint.arb(x_low) + flint.arb(x_high)) / 2
    s = _sign(table["expression"], {**values, unknown: middle}, goal)
    return x_high if s == s_low else x_low


def _evaluate_chunk(job: tuple[dict, list[tuple[float, ...]]]) -> list[float]:
    table, points = job
    if table["reference"] == "arb-root":
        return [evaluate_root(table, point) for point in points]
    return [evaluate(table["expression"], table["inputs"], point) for point in points]


def _chunks(items: list, size: int) -> Iterator[list]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def generate(entry: Entry, sweep: bool, jobs: int) -> pathlib.Path:
    points = sample_points(entry, sweep)
    inputs = entry.table["inputs"]
    # Small chunks handed out as workers become free: slow points (inverses, large parameters)
    # cluster in parts of the domain, and fixed shares would leave most workers idle.
    chunk = max(1, min(CHUNK_POINTS, len(points) // (jobs * 64)))
    with multiprocessing.Pool(jobs) as pool:
        results = list(
            pool.imap(_evaluate_chunk, [(entry.table, c) for c in _chunks(points, chunk)])
        )
    values = [v for part in results for v in part]
    columns = [array.array("d", (p[i] for p in points)) for i in range(len(inputs))]
    columns.append(array.array("d", values))
    names = [*inputs, "reference"]
    for extra in EXTRA_COLUMNS:
        if extra not in entry.table:
            continue
        # The local envelope of an oscillating function, against which its error is measured, or
        # the condition number of an ill-conditioned one, relative to which it is measured.
        table = {"reference": "arb", "expression": entry.table[extra], "inputs": inputs}
        with multiprocessing.Pool(jobs) as pool:
            parts = list(pool.imap(_evaluate_chunk, [(table, c) for c in _chunks(points, chunk)]))
        columns.append(array.array("d", [v for part in parts for v in part]))
        names.append(extra)
    directory = (CACHE if sweep else DATA) / entry.module
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{entry.name}.f64"
    with path.open("wb") as stream:
        for column in columns:
            if sys.byteorder != "little":
                column.byteswap()
            stream.write(column.tobytes())
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest[entry.name] = {
        "key": entry_key(entry, sweep),
        "count": len(points),
        "columns": names,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return path


def is_current(entry: Entry, sweep: bool) -> bool:
    manifest_path = (CACHE if sweep else DATA) / entry.module / "manifest.json"
    if not manifest_path.exists():
        return False
    record = json.loads(manifest_path.read_text()).get(entry.name)
    return record is not None and record["key"] == entry_key(entry, sweep)


def load(module: str, name: str, *, sweep: bool = False) -> tuple[list[array.array], array.array]:
    """Return the input columns and the reference column of one contract entry."""
    directory = (CACHE if sweep else DATA) / module
    record = json.loads((directory / "manifest.json").read_text())[name]
    data = array.array("d")
    data.frombytes((directory / f"{name}.f64").read_bytes())
    if sys.byteorder != "little":
        data.byteswap()
    count, names = record["count"], record["columns"]
    parts = (data[i * count : (i + 1) * count] for i in range(len(names)))
    columns = dict(zip(names, parts, strict=True))
    inputs = [columns[n] for n in names if n not in ("reference", *EXTRA_COLUMNS)]
    return inputs, columns["reference"]


def load_column(module: str, name: str, column: str, *, sweep: bool = False) -> array.array | None:
    """The extra column `column` ("envelope" or "condition") of an entry that has it, else None."""
    directory = (CACHE if sweep else DATA) / module
    record = json.loads((directory / "manifest.json").read_text())[name]
    if column not in record["columns"]:
        return None
    data = array.array("d")
    data.frombytes((directory / f"{name}.f64").read_bytes())
    if sys.byteorder != "little":
        data.byteswap()
    index = record["columns"].index(column)
    return data[index * record["count"] : (index + 1) * record["count"]]


def load_envelope(module: str, name: str, *, sweep: bool = False) -> array.array | None:
    """The envelope column of an entry that has one, else None."""
    return load_column(module, name, "envelope", sweep=sweep)


def main() -> int:
    parser = _cli.parser(__doc__.splitlines()[0], jobs=True)
    parser.add_argument("--sweep", action="store_true", help="generate the large sweep sets")
    parser.add_argument("--force", action="store_true", help="regenerate current entries too")
    args = parser.parse_args()
    entries = [e for e in load_contracts(args.modules) if _cli.matches(e.ident, args.match)]
    entries = [e for e in entries if e.table.get("reference") in REFERENCE_KINDS]
    if not entries:
        print("no contract entries selected", file=sys.stderr)
        return 1
    progress = _cli.Progress("refs", len(entries), " ".join(sys.argv[1:]) or "all modules")
    for entry in entries:
        if not args.force and is_current(entry, args.sweep):
            progress.step(f"{entry.ident}: current")
            continue
        path = generate(entry, args.sweep, args.jobs)
        progress.step(f"{entry.ident}: wrote {path.relative_to(_cli.ROOT)}")
    progress.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
