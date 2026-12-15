"""Plug-in interfaces. Perturbations, Evaluators, and Rubrics are all extensions.

Adding a new perturbation type, evaluator model, or rubric = one module file + one
line in the registry. No core code change.
"""
from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

from evalharness.types import Answer, CriterionKey, EvalResult, ExpectedEffect, PerturbedAnswer


@runtime_checkable
class Perturbation(Protocol):
    """Turns one reference answer into one perturbed variant.

    Implementations declare their expected effect (PRESERVE or MUTATE) via the
    PerturbedAnswer they return. Deterministic perturbations should honor the seed;
    LLM-backed perturbations may not be deterministic and that's fine — they are
    still tagged with expected effect.
    """

    name: str
    # Declared on the class so they can be read without calling ``apply``; every
    # PerturbedAnswer a perturbation returns must carry the same three values.
    expected_effect: ExpectedEffect
    target_criterion: CriterionKey | None
    expected_direction: Literal["down", "up"] | None

    def apply(self, answer: Answer, seed: int = 0) -> PerturbedAnswer: ...


@runtime_checkable
class Evaluator(Protocol):
    """Scores an answer against the 4-criterion rubric. This is the object under test."""

    name: str

    def evaluate(self, answer: Answer) -> EvalResult: ...
