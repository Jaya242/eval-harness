"""Plug-in interfaces. Perturbations, Evaluators, and Rubrics are all extensions.

Adding a new perturbation type, evaluator model, or rubric = one module file + one
line in the registry. No core code change.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from evalharness.types import Answer, EvalResult, PerturbedAnswer


@runtime_checkable
class Perturbation(Protocol):
    """Turns one reference answer into one perturbed variant.

    Implementations declare their expected effect (PRESERVE or MUTATE) via the
    PerturbedAnswer they return. Deterministic perturbations should honor the seed;
    LLM-backed perturbations may not be deterministic and that's fine — they are
    still tagged with expected effect.
    """

    name: str

    def apply(self, answer: Answer, seed: int = 0) -> PerturbedAnswer: ...


@runtime_checkable
class Evaluator(Protocol):
    """Scores an answer against the 4-criterion rubric. This is the object under test."""

    name: str

    def evaluate(self, answer: Answer) -> EvalResult: ...
