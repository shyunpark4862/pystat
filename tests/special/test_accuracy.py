# SPDX-License-Identifier: MIT
"""pystat.special against the committed reference values of contracts/special.toml."""

import accuracy
import pytest

import refs

ENTRIES = [
    e for e in refs.load_contracts(["special"]) if e.table.get("reference") in refs.REFERENCE_KINDS
]


@pytest.mark.parametrize("entry", ENTRIES, ids=[e.name for e in ENTRIES])
def test_meets_the_contract_on_the_reference_set(entry):
    inputs, reference = refs.load(entry.module, entry.name)
    envelope = refs.load_envelope(entry.module, entry.name)
    function = accuracy.resolve(entry.table["function"])
    values = accuracy.evaluate_all(
        function, inputs, entry.table.get("options", {}), entry.table.get("output")
    )
    tolerance = float(entry.table["tolerance_ulp"])
    worst = 0.0
    for i in range(len(reference)):
        scale = None if envelope is None else envelope[i]
        worst = max(worst, accuracy.ulp_error(values[i], reference[i], scale))
    assert worst <= tolerance
