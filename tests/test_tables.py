# SPDX-License-Identifier: MIT
"""Every generated table of constants in cpp/ matches the output of its generator in tools/."""

import importlib

import pytest

TABLES = ["decimal_table", "power_table", "ziggurat_table"]


@pytest.mark.parametrize("name", TABLES)
def test_table_matches_its_generator(name):
    tool = importlib.import_module(name)
    assert tool.TARGET.read_text() == tool.render()
