"""Perturbations turn a reference answer into a labeled variant.

Adding a perturbation:
  1. Create a new module in this directory implementing the Perturbation protocol
     (see evalharness.protocols.Perturbation).
  2. Register it in registry.py.

Every perturbation MUST declare its ExpectedEffect. That's what tells the metrics
whether drift on this variant is a bug (PRESERVE) or the correct behavior (MUTATE).
"""

from evalharness.perturbations.registry import (
    ALL_PERTURBATIONS,
    MUTATING_PERTURBATIONS,
    PRESERVING_PERTURBATIONS,
    get_perturbation,
)

__all__ = [
    "ALL_PERTURBATIONS",
    "MUTATING_PERTURBATIONS",
    "PRESERVING_PERTURBATIONS",
    "get_perturbation",
]
