# SPDX-License-Identifier: MIT
"""Positional forms of functions whose contract entries vary a keyword-only option.

The accuracy tools pass every input of a contract entry positionally; these forms pass the inputs
that are options of the public function by keyword. They are not part of the public API.
"""

from pystat import _core

_impl = _core.special


def elliptic_k_incomplete(m, phi):
    """F(phi | m) = elliptic_k(m, phi=phi)."""
    return _impl.elliptic_k(m, phi=phi)


def elliptic_e_incomplete(m, phi):
    """E(phi | m) = elliptic_e(m, phi=phi)."""
    return _impl.elliptic_e(m, phi=phi)


def elliptic_pi_incomplete(n, m, phi):
    """Pi(n; phi | m) = elliptic_pi(n, m, phi=phi)."""
    return _impl.elliptic_pi(n, m, phi=phi)


def hurwitz_zeta(s, q):
    """zeta(s, q=q)."""
    return _impl.zeta(s, q=q)
