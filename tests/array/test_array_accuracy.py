# SPDX-License-Identifier: MIT
"""The array core against contracts/array.toml.

Element-wise entries are measured on their committed reference sets (ball arithmetic), in float64,
float32, complex128 and complex64.
"""

import accuracy
import pytest

import refs

ENTRIES = refs.load_contracts(["array"])
REFERENCED = [e for e in ENTRIES if e.table.get("reference") in refs.REFERENCE_KINDS]


@pytest.mark.parametrize("entry", REFERENCED, ids=[e.name for e in REFERENCED])
def test_meets_the_contract_on_the_reference_set(entry):
    inputs, reference = refs.load(entry.module, entry.name)
    envelope = refs.load_envelope(entry.module, entry.name)
    values = accuracy.evaluate_entry(entry, inputs)
    dtype = entry.table.get("dtype", "float64")
    worst = 0.0
    for i in range(len(reference)):
        scale = None if envelope is None else envelope[i]
        worst = max(worst, accuracy.ulp_error(values[i], reference[i], scale, dtype))
    assert worst <= entry.table["tolerance_ulp"]
