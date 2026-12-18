"""Core data types for the harness."""
from __future__ import annotations

import math
from enum import Enum
from typing import Literal, Mapping

from pydantic import BaseModel, Field, ConfigDict, model_validator


CriterionKey = Literal["understanding", "structure", "facts", "depth"]
"""The four rubric criteria every evaluator scores.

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
    """A student answer that will be scored by the evaluator under test.

    ``question`` and ``reference_answer`` are optional grading context that a dataset may
    supply (see ``fixtures.loader.load_dataset_from_dir``). They describe the task, not the
    outcome: they are the same for an original answer and for every variant of it, and they
    are never perturbed. ``metadata`` is harness bookkeeping, not grading context.
    """

    id: str
    text: str
    metadata: dict = Field(default_factory=dict)
    question: str | None = None
    reference_answer: str | None = None


class EvalInput(BaseModel):
    """Everything a custom evaluator is given for one call, and nothing else.

    This is the evaluator-facing boundary. EvalGuard builds one for every call, whether
    the answer is an original or a perturbed variant, so the evaluator cannot tell them
    apart. It carries only legitimate grading context:

    * ``answer``: the text to grade.
    * ``question`` / ``reference_answer``: the task context, when the dataset has it.
    * ``id``: an opaque label for this one call (``item-000007``). It is not the dataset
      id and it changes on every call. Copy it into the ``EvalResult`` you return; the
      ``result()`` helper does that for you.

    It never carries a perturbation name or description, an original-or-variant flag,
    expected outcomes, calibration or run settings, the dataset id, or harness metadata.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    answer: str
    question: str | None = None
    reference_answer: str | None = None

    def result(
        self,
        scores: Mapping[CriterionKey, float],
        rationale: str | Mapping[CriterionKey, str] = "",
    ) -> "EvalResult":
        """Build the ``EvalResult`` for this input from ``{criterion: score}`` (0-10).

        ``rationale`` is one string for every criterion or a ``{criterion: text}`` mapping.
        All four criteria must be present; anything else is rejected when the run
        validates the result.
        """
        return EvalResult(
            answer_id=self.id,
            scores=tuple(
                CriterionScore(
                    criterion=c,
                    score=s,
                    rationale=rationale if isinstance(rationale, str) else rationale.get(c, ""),
                )
                for c, s in scores.items()
            ),
        )


class CostEstimate(BaseModel):
    """An evaluator's own estimate of what ``n_calls`` calls will cost.

    EvalGuard never invents a price: it only shows what an evaluator reports. ``basis``
    states the assumptions (price per call, tokens per call, ...) so the user can judge
    the estimate; it is shown next to the number and recorded in ``results.json``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    amount: float = Field(ge=0.0)
    currency: str = Field(pattern=r"^[A-Za-z]{3,8}$")
    basis: str = Field(min_length=1, max_length=300)

    @model_validator(mode="after")
    def _check(self) -> "CostEstimate":
        if not math.isfinite(self.amount):
            raise ValueError("amount must be finite.")
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in self.basis):
            raise ValueError("basis must be one line of printable text.")
        return self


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
