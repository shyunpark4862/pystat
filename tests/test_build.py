# SPDX-License-Identifier: MIT
"""The extension module builds, imports and reports how it was compiled."""

import pystat


def test_build_info_fields():
    info = pystat._core._build_info()
    assert set(info) == {"compiler", "cplusplus", "build_type", "sanitized"}
    assert info["cplusplus"] >= 202302
    assert isinstance(info["sanitized"], bool)
