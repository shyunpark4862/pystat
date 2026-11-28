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
    function = accuracy.resolve(entry.table["function"])
    options = entry.table.get("options", {})
    tolerance = float(entry.table["tolerance_ulp"])
    worst = 0.0
    for i in range(len(reference)):
        value = function(*(c[i] for c in inputs), **options)
        worst = max(worst, accuracy.ulp_error(value, reference[i]))
    assert worst <= tolerance
