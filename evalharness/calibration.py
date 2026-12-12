"""Noise-floor calibration.

Any LLM-backed evaluator is stochastic. Before we can flag a perturbation as
causing "real drift," we need to know how much score variance the evaluator
already produces on IDENTICAL input. That's the noise floor.

Procedure: for each of N held-out reference answers, run the evaluator K times
with no perturbation. Compute the per-criterion standard deviation sigma across
those runs. The invariance tolerance epsilon is set to 3*sigma per criterion —
any within-epsilon drift under semantic-preserving perturbation is indistinguishable
from noise and does NOT count as a bug.

Default: K=5 runs, N=10 reference answers.

Persisted to a Calibration.json (or in-memory Calibration object) — downstream
metrics read epsilon from here, they never hardcode it.
"""
from __future__ import annotations
import math
import statistics
import warnings
from pathlib import Path
from typing import Iterable

from pydantic import BaseModel, Field, ValidationError, model_validator

from evalharness.protocols import Evaluator
from evalharness.types import ALL_CRITERIA, Answer, CriterionKey, EvalResult


class Calibration(BaseModel):
    """Per-criterion noise floor derived from repeated evaluations of identical inputs."""

    evaluator_name: str
    n_reference_answers: int = Field(ge=1)
    k_runs_per_answer: int = Field(ge=2)
    sigma_per_criterion: dict[str, float]
    epsilon_per_criterion: dict[str, float] = Field(
        description="3-sigma tolerance derived from sigma_per_criterion.",
    )

    @model_validator(mode="after")
    def _check_consistency(self) -> "Calibration":
        if not self.evaluator_name.strip():
            raise ValueError("evaluator_name must be a non-empty string.")
        for label, values in (
            ("sigma_per_criterion", self.sigma_per_criterion),
            ("epsilon_per_criterion", self.epsilon_per_criterion),
        ):
            if set(values) != set(ALL_CRITERIA):
                raise ValueError(
                    f"{label} must have exactly the criteria {list(ALL_CRITERIA)}, "
                    f"got {sorted(values)}."
                )
            for c, v in values.items():
                if not math.isfinite(v) or v < 0:
                    raise ValueError(f"{label}['{c}'] must be finite and >= 0, got {v}.")
        for c in ALL_CRITERIA:
            if not math.isclose(
                self.epsilon_per_criterion[c],
                3.0 * self.sigma_per_criterion[c],
                rel_tol=1e-9,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    f"epsilon_per_criterion['{c}']={self.epsilon_per_criterion[c]} "
                    f"is not 3 x sigma ({3.0 * self.sigma_per_criterion[c]})."
                )
        if all(e == 0 for e in self.epsilon_per_criterion.values()):
            warnings.warn(
                "All calibration epsilon values are 0: the evaluator returned identical "
                "scores on every repeated run (deterministic or cached?). Any score "
                "change under a meaning-preserving perturbation will count as a "
                "violation, so the invariance rate is not meaningful.",
                UserWarning,
                stacklevel=2,
            )
        return self

    def epsilon(self, criterion: CriterionKey) -> float:
        return self.epsilon_per_criterion[criterion]

    def save(self, path: Path) -> None:
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        try:
            return cls.model_validate_json(path.read_text(encoding="utf-8"))
        except ValidationError as exc:
            raise ValueError(f"Invalid calibration file '{path}': {exc}") from exc


def evaluate_checked(evaluator: Evaluator, answer: Answer, context: str = "") -> EvalResult:
    """Run the evaluator once and validate its output.

    The single boundary for evaluator output, used by calibrate() and cli.run().
    Raises ValueError for malformed output (wrong type, answer_id mismatch,
    unexpected/duplicate/missing criteria, non-finite or out-of-range scores) and
    RuntimeError if the evaluator itself raises. Every message names the evaluator,
    the answer id and `context` (e.g. "run 2 of 5") so a failure can be located.
    """
    name = _evaluator_name(evaluator)
    where = f"for answer '{answer.id}'" + (f", {context}" if context else "")

    def bad(label: str, detail: str) -> ValueError:
        return ValueError(f"{label} from evaluator '{name}' {where}: {detail}")

    try:
        result = evaluator.evaluate(answer)
    except Exception as exc:
        raise RuntimeError(
            f"Evaluator '{name}' failed {where}: {type(exc).__name__}: {exc}"
        ) from exc

    if not isinstance(result, EvalResult):
        raise bad("Invalid return type", f"expected EvalResult, got {type(result).__name__}")
    if result.answer_id != answer.id:
        raise bad("Mismatched answer_id", f"expected '{answer.id}', got '{result.answer_id}'")

    seen: set[str] = set()
    for cs in result.scores:
        criterion = cs.criterion
        if criterion not in ALL_CRITERIA:
            raise bad("Unexpected criterion", repr(criterion))
        if criterion in seen:
            raise bad("Duplicate criterion", repr(criterion))
        seen.add(criterion)
        score = cs.score
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise bad("Invalid score", f"{criterion}={score!r} is not a number")
        if not math.isfinite(score):
            raise bad("Non-finite score", f"{criterion}={score}")
        if not 0.0 <= score <= 10.0:
            raise bad("Out-of-range score", f"{criterion}={score} (must be within 0-10)")

    missing = [c for c in ALL_CRITERIA if c not in seen]
    if missing:
        raise bad("Missing criteria", str(missing))
    return result


def _evaluator_name(evaluator: Evaluator) -> str:
    name = getattr(evaluator, "name", None)
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Evaluator must have a non-empty string 'name' attribute.")
    return name


def calibrate(
    evaluator: Evaluator,
    reference_answers: Iterable[Answer],
    k_runs: int = 5,
) -> Calibration:
    """Measure evaluator noise using repeated evaluations of identical answers."""
    if isinstance(k_runs, bool) or not isinstance(k_runs, int) or k_runs < 2:
        raise ValueError("k_runs must be an integer greater than or equal to 2.")

    evaluator_name = _evaluator_name(evaluator)

    reference_list = list(reference_answers)
    if not reference_list:
        raise ValueError("Need at least one reference answer to calibrate.")

    ids = [a.id for a in reference_list]
    duplicate_ids = sorted({i for i in ids if ids.count(i) > 1})
    if duplicate_ids:
        raise ValueError(f"Duplicate reference answer ids: {duplicate_ids}")

    per_answer_sigmas: dict[CriterionKey, list[float]] = {c: [] for c in ALL_CRITERIA}

    for answer in reference_list:
        per_criterion_runs: dict[CriterionKey, list[float]] = {c: [] for c in ALL_CRITERIA}
        for run_number in range(k_runs):
            result = evaluate_checked(
                evaluator, answer, context=f"run {run_number + 1} of {k_runs}"
            )
            for cs in result.scores:
                per_criterion_runs[cs.criterion].append(cs.score)

        # Calculate standard deviation separately for each answer.
        for criterion in ALL_CRITERIA:
            runs = per_criterion_runs[criterion]
            per_answer_sigmas[criterion].append(statistics.stdev(runs))

    # Average the per-answer standard deviations.
    sigma_per_criterion = {
        c: statistics.mean(per_answer_sigmas[c])
        for c in ALL_CRITERIA
    }

    # Three-sigma tolerance.
    epsilon_per_criterion = {
        c: 3.0 * sigma_per_criterion[c]
        for c in ALL_CRITERIA
    }

    return Calibration(
        evaluator_name=evaluator_name,
        n_reference_answers=len(reference_list),
        k_runs_per_answer=k_runs,
        sigma_per_criterion=sigma_per_criterion,
        epsilon_per_criterion=epsilon_per_criterion,
    )
