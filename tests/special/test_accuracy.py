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
    values = accuracy.evaluate_entry(entry, inputs)
    tolerance = float(entry.table["tolerance_ulp"])
    errors = accuracy.entry_errors(entry, values, reference, sweep=False)
    assert max(errors, default=0.0) <= tolerance
