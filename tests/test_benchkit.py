# SPDX-License-Identifier: MIT
"""The output comparison of benchmark cases (docs/process.md 5.4, rule 7) and the input variants
the timing cycles through (rule 4)."""

import benchkit
import numpy as np
import pytest
import scipy.sparse as sp
from benchkit import Case, close, same_shape_and_dtype

import bench
import pystat

compare = close()


def test_close_accepts_equal_outputs_of_both_libraries():
    x = np.linspace(0.0, 1.0, 7)
    assert compare(pystat.asarray(x), x * (1 + 1e-9)) is None
    assert compare(pystat.asarray(np.arange(5)), np.arange(5, dtype=np.int32)) is None
    assert compare(pystat.array(["a", "b"]), np.array(["a", "b"], dtype=object)) is None
    assert compare((pystat.asarray(x), 3), (x, 3)) is None
    assert compare(np.array([np.nan, 1.0]), np.array([np.nan, 1.0])) is None


def test_close_reports_differences():
    x = np.linspace(1.0, 2.0, 4)
    assert "1 of 4 values differ" in compare(x, x + [0.0, 0.0, 1e-3, 0.0])
    assert "dtype" in compare(x, x.astype(np.float32))
    assert "shape" in compare(x, x[:3])
    assert "structure" in compare((x, x), (x,))
    assert "differ" in compare(np.array([1, 2]), np.array([1, 3]))
    assert compare(np.array([0.0]), np.array([1e-300])) is not None


def test_close_compares_sparse_matrices_by_components():
    dense = np.array([[1.0, 0.0], [0.0, 2.0]])
    ours = pystat.sparse.from_dense(pystat.asarray(dense))
    assert compare(ours, sp.csr_array(dense)) is None
    assert compare(ours, sp.coo_array(dense).tocsc()) is None
    assert "pattern" in compare(ours, sp.csr_array(dense + [[0.0, 1.0], [0.0, 0.0]]))


def test_same_shape_and_dtype_ignores_values():
    assert same_shape_and_dtype(np.zeros(3), np.ones(3)) is None
    assert same_shape_and_dtype(np.zeros(3), np.ones(3, dtype=np.float32)) is not None


def test_case_needs_a_reason_for_another_compare():
    impls = {"pystat": lambda d: lambda: d, "numpy": lambda d: lambda: d}
    kwargs = {"name": "x", "sizes": [1], "setup": int, "impls": impls, "reasons": {"numpy": "-"}}
    with pytest.raises(ValueError, match="compare_reason"):
        Case(**kwargs, compare=None)
    Case(**kwargs, compare=same_shape_and_dtype, compare_reason="random draws")


def _drawing_case(variants=None, reason=""):
    def setup(n):
        return benchkit.rng(5).uniform(0.0, 1.0, n)

    impls = {"pystat": lambda d: lambda: d}
    return Case(
        name="x", sizes=[8], setup=setup, impls=impls, variants=variants, variants_reason=reason
    )


def test_inputs_are_independent_draws_of_one_shape():
    inputs = _drawing_case().inputs(8)
    assert len(inputs) == benchkit.MAX_VARIANTS
    assert np.array_equal(inputs[0], np.random.default_rng(5).uniform(0.0, 1.0, 8))
    assert all(v.shape == (8,) for v in inputs)
    assert len({v.tobytes() for v in inputs}) == len(inputs)
    assert np.array_equal(_drawing_case().input(8, 3), inputs[3])


def test_one_pass_over_the_variants_holds_the_cycle_bytes():
    def count(n):
        return len(_drawing_case().inputs(n))

    assert count(benchkit.CYCLE_BYTES // 8 // 16) == 16
    assert count(benchkit.CYCLE_BYTES // 8) == benchkit.VARIANTS
    assert len(_drawing_case(3, "three fixed matrices").inputs(8)) == 3


def test_inputs_fall_to_one_variant():
    assert len(_drawing_case(1, "a fixed matrix with a known answer").inputs(8)) == 1
    assert len(_drawing_case().inputs(benchkit.VARIANT_BYTES // 8 + 1)) == 1
    fixed = Case(name="x", sizes=[8], setup=np.arange, impls={"pystat": lambda d: lambda: d})
    assert len(fixed.inputs(8)) == 1
    with pytest.raises(ValueError, match="variants_reason"):
        _drawing_case(2)
    with pytest.raises(ValueError, match="from 1 to"):
        _drawing_case(benchkit.MAX_VARIANTS + 1, "too many")


def test_timing_cycles_through_the_variants():
    seen = []
    functions = [lambda k=k: seen.append(k) for k in range(3)]
    best, median = bench.time_callable(functions, rounds=2)
    assert 0 < best <= median
    assert len(seen) % 3 == 0
    assert seen[:12] == [0, 1, 2] * 4


def test_case_files_draw_their_data_from_benchkit():
    for path in bench.CASES.glob("*.py"):
        lines = [line for line in path.read_text().splitlines() if "default_rng(" in line]
        # A comparator's own generator is state of the implementation, not input data.
        assert all('"numpy_pcg64"' in line for line in lines), path.name


def test_result_check_runs_on_a_case_with_automatic_variants():
    assert bench.check_case(_drawing_case()) == []


def test_rounds_of_the_implementations_alternate():
    order = []
    timed = {name: [lambda n=name: order.append(n)] for name in "ab"}
    result = bench.time_implementations(timed, rounds=3)
    assert set(result) == {"a", "b"}
    calibrated = order.index("b")
    rest = order[calibrated:]
    switches = sum(1 for x, y in zip(rest, rest[1:], strict=False) if x != y)
    assert switches >= 2
