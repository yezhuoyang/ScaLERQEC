"""General-purpose utilities for ScaLERQEC.

This package provides helper functions used throughout the ScaLERQEC
framework:

- **Binomial utilities** (:mod:`~scalerqec.util.binomial`):
  Compute binomial weights and subspace sizes for error-weight
  analysis.
- **Pauli algebra** (:mod:`~scalerqec.util.pauli`):
  Commutation checks and multiplication of Pauli strings.
- **Formatting** (:mod:`~scalerqec.util.printer`):
  Scientific notation with uncertainty for reporting results.
"""

# Re-export high-level components for easy access

from .binomial import binomial_weight, subspace_size
from .pauli import anticommute, commute, multiply_pauli_strings
from .printer import format_with_uncertainty

__all__ = [
    "anticommute",
    "binomial_weight",
    "commute",
    "format_with_uncertainty",
    "multiply_pauli_strings",
    "subspace_size",
]
