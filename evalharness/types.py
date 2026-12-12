"""Core data types for the harness."""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, ConfigDict, model_validator


CriterionKey = Literal["understanding", "structure", "facts", "depth"]
"""The four rubric criteria SuperKalam publishes for UPSC Mains evaluation.

Each returns a 0-10 score. Kept as a Literal so mistyped criteria fail loudly
at type-check time rather than silently landing in metrics.
"""

ALL_CRITERIA: tuple[CriterionKey, ...] = ("understanding", "structure", "facts", "depth")


class ExpectedEffect(str, Enum):
    """What should the score do when this perturbation is applied?

    PRESERVE:  the score *should* stay within tolerance epsilon of the reference.
               Drift here is a bug in the evaluator (it's noticing something that
               shouldn't matter).

    MUTATE:    the score *should* move in a specific direction on a specific
               criterion. Failure to move is a bug (the evaluator is missing a real
               regression). Each MUTATE perturbation declares which criterion it
               targets and the expected sign of the change.
    """

    PRESERVE = "preserve"
    MUTATE = "mutate"


class Answer(BaseModel):
    """A student answer that will be scored by the evaluator under test."""

    id: str
    text: str
    metadata: dict = Field(default_factory=dict)


class CriterionScore(BaseModel):
    """Score for one rubric criterion, plus optional evaluator rationale."""

    criterion: CriterionKey
    score: float = Field(ge=0.0, le=10.0)
    rationale: str = ""


class EvalResult(BaseModel):
    """The evaluator's output for one answer — one score per criterion."""

    model_config = ConfigDict(frozen=True)

    answer_id: str
    scores: tuple[CriterionScore, ...]

    def by_criterion(self) -> dict[CriterionKey, float]:
        return {s.criterion: s.score for s in self.scores}


class PerturbedAnswer(BaseModel):
    """An answer produced by applying a Perturbation to a reference answer.

    Carries the expected effect so downstream metrics know what "correct behavior"
    means for this variant.
    """

    perturbation_name: str
    expected_effect: ExpectedEffect
    target_criterion: CriterionKey | None = None
    """For MUTATE perturbations, which criterion is expected to drop. None for PRESERVE."""
    expected_direction: Literal["down", "up"] | None = None
    """For MUTATE perturbations, the expected sign of the score change."""
    reference_id: str
    answer: Answer

    @model_validator(mode="after")
    def _check_effect_tags(self) -> "PerturbedAnswer":
        """MUTATE needs a target and a direction; PRESERVE must carry neither."""
        if self.expected_effect == ExpectedEffect.MUTATE:
            if self.target_criterion is None or self.expected_direction is None:
                raise ValueError(
                    f"MUTATE perturbation '{self.perturbation_name}' requires both "
                    "target_criterion and expected_direction."
                )
        elif self.target_criterion is not None or self.expected_direction is not None:
            raise ValueError(
                f"PRESERVE perturbation '{self.perturbation_name}' must not set "
                "target_criterion or expected_direction."
            )
        return self


class PerturbationResult(BaseModel):
    """A perturbed answer plus its evaluation score. This is the unit metrics operate on."""

    reference: Answer
    reference_eval: EvalResult
    perturbed: PerturbedAnswer
    perturbed_eval: EvalResult

    def deltas(self) -> dict[CriterionKey, float]:
        """Score change per criterion (perturbed - reference)."""
        ref = self.reference_eval.by_criterion()
        pert = self.perturbed_eval.by_criterion()
        expected = set(ALL_CRITERIA)
        if set(ref) != expected or set(pert) != expected:
            raise ValueError(
                f"Cannot compute deltas for '{self.perturbed.perturbation_name}' on "
                f"'{self.reference.id}': expected scores for exactly {list(ALL_CRITERIA)}, "
                f"got reference={sorted(ref)} perturbed={sorted(pert)}."
            )
        return {c: pert[c] - ref[c] for c in ALL_CRITERIA}
