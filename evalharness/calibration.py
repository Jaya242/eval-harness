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

import json
import statistics
from pathlib import Path
from typing import Iterable

from pydantic import BaseModel, Field

from evalharness.protocols import Evaluator
from evalharness.types import ALL_CRITERIA, Answer, CriterionKey


class Calibration(BaseModel):
    """Per-criterion noise floor derived from repeated evaluations of identical inputs."""

    evaluator_name: str
    n_reference_answers: int
    k_runs_per_answer: int
    sigma_per_criterion: dict[str, float]
    epsilon_per_criterion: dict[str, float] = Field(
        description="3-sigma tolerance derived from sigma_per_criterion.",
    )

    def epsilon(self, criterion: CriterionKey) -> float:
        return self.epsilon_per_criterion[criterion]

    def save(self, path: Path) -> None:
        path.write_text(self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        return cls.model_validate_json(path.read_text())


def calibrate(
    evaluator: Evaluator,
    reference_answers: Iterable[Answer],
    k_runs: int = 5,
) -> Calibration:
    """Run the evaluator k_runs times on each reference answer without any
    perturbation and compute the per-criterion sigma across identical-input runs.

    We aggregate WITHIN each answer first (compute sigma across the K runs for
    that answer), then average across answers. This means a single high-variance
    answer doesn't dominate the noise floor — a robust across-answer signal.
    """
    reference_list = list(reference_answers)
    if not reference_list:
        raise ValueError("Need at least one reference answer to calibrate.")

    per_answer_sigmas: dict[CriterionKey, list[float]] = {c: [] for c in ALL_CRITERIA}

    for answer in reference_list:
        per_criterion_runs: dict[CriterionKey, list[float]] = {c: [] for c in ALL_CRITERIA}
        for _ in range(k_runs):
            result = evaluator.evaluate(answer)
            for cs in result.scores:
                per_criterion_runs[cs.criterion].append(cs.score)

        for c in ALL_CRITERIA:
            runs = per_criterion_runs[c]
            if len(runs) >= 2:
                per_answer_sigmas[c].append(statistics.stdev(runs))
            else:
                per_answer_sigmas[c].append(0.0)

    sigma_per_criterion = {
        c: (statistics.mean(per_answer_sigmas[c]) if per_answer_sigmas[c] else 0.0)
        for c in ALL_CRITERIA
    }
    epsilon_per_criterion = {c: 3.0 * sigma_per_criterion[c] for c in ALL_CRITERIA}

    return Calibration(
        evaluator_name=evaluator.name,
        n_reference_answers=len(reference_list),
        k_runs_per_answer=k_runs,
        sigma_per_criterion=sigma_per_criterion,
        epsilon_per_criterion=epsilon_per_criterion,
    )
