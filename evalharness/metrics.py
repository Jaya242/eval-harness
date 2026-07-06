"""The two headline metrics the harness reports.

1. Invariance rate
   On semantic-preserving perturbations, the fraction of variants where EVERY
   criterion score stays within epsilon of the reference. Epsilon comes from
   calibration (3*sigma). Higher = better.

2. Regression detection precision @ recall = 0.9
   On semantic-mutating perturbations, whether the evaluator's score moves in
   the expected direction on the expected criterion by a large-enough magnitude
   to be flagged as a detected regression.

   Method: we score each mutating variant with a "regression signal" =
     max(0, expected_direction_sign * (reference_score - perturbed_score) on
     target_criterion)
   Sweep a threshold over that signal; for every operating point compute
   precision (frac of flagged variants that were true mutations) and recall
   (frac of true mutations flagged). Pick the operating point where recall is
   closest to 0.9 and report precision there.

   True-negative controls come from PRESERVING variants: they should NOT be
   flagged. Their regression signal is (score change on the target-like
   criteria); flagging them is a false positive.

   If 0.9 recall is genuinely unachievable (e.g., fixture data too weak), we
   report the maximum achievable recall alongside precision and mark the metric
   as `unachieved`. Never silently substitute a different recall target.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Iterable

from evalharness.calibration import Calibration
from evalharness.types import (
    ALL_CRITERIA,
    CriterionKey,
    ExpectedEffect,
    PerturbationResult,
)


TARGET_RECALL = 0.9


@dataclass(frozen=True)
class InvarianceOutcome:
    total: int
    within_tolerance: int
    per_perturbation_rate: dict[str, float]
    violations: list[PerturbationResult]

    @property
    def rate(self) -> float:
        return self.within_tolerance / self.total if self.total else 0.0


@dataclass(frozen=True)
class RegressionOutcome:
    achieved_recall: float
    precision_at_operating_point: float
    achieved_target: bool
    threshold: float
    true_positives: int
    false_positives: int
    false_negatives: int
    per_perturbation_flag_rate: dict[str, float]
    missed: list[PerturbationResult]


def invariance_rate(
    preserving_results: Iterable[PerturbationResult],
    calibration: Calibration,
) -> InvarianceOutcome:
    """Fraction of preserving variants that stayed within epsilon on ALL criteria."""
    results = list(preserving_results)
    within = 0
    violations: list[PerturbationResult] = []
    per_perturbation_counts: dict[str, tuple[int, int]] = {}  # name -> (within, total)

    for r in results:
        deltas = r.deltas()
        ok = all(abs(deltas[c]) <= calibration.epsilon(c) for c in ALL_CRITERIA)
        if ok:
            within += 1
        else:
            violations.append(r)

        name = r.perturbed.perturbation_name
        w, t = per_perturbation_counts.get(name, (0, 0))
        per_perturbation_counts[name] = (w + int(ok), t + 1)

    per_perturbation_rate = {
        name: (w / t if t else 0.0) for name, (w, t) in per_perturbation_counts.items()
    }
    return InvarianceOutcome(
        total=len(results),
        within_tolerance=within,
        per_perturbation_rate=per_perturbation_rate,
        violations=violations,
    )


def _regression_signal(r: PerturbationResult) -> float:
    """Positive value = evidence of a regression on the expected criterion in the
    expected direction. Larger = stronger evidence.

    For preserving variants (no expected criterion), we take the max drop across
    all criteria as their signal — flagging them is a false positive.
    """
    if r.perturbed.expected_effect == ExpectedEffect.MUTATE:
        c = r.perturbed.target_criterion
        assert c is not None, "MUTATE perturbation missing target_criterion"
        delta = r.deltas()[c]  # perturbed - reference
        # expected_direction "down" means we expect delta < 0.
        if r.perturbed.expected_direction == "down":
            return max(0.0, -delta)
        else:  # "up"
            return max(0.0, delta)
    # preserving: signal = magnitude of the largest drop on any criterion.
    return max(0.0, max(-d for d in r.deltas().values()))


def regression_precision_at_recall(
    all_results: Iterable[PerturbationResult],
    target_recall: float = TARGET_RECALL,
) -> RegressionOutcome:
    """Compute precision at the operating point where recall is closest to target.

    Positives = variants where the evaluator flagged the perturbation as a
    regression (signal >= threshold). Ground truth positive = MUTATE variant.
    """
    results = list(all_results)
    mutating = [r for r in results if r.perturbed.expected_effect == ExpectedEffect.MUTATE]
    preserving = [r for r in results if r.perturbed.expected_effect == ExpectedEffect.PRESERVE]

    total_positives = len(mutating)
    if total_positives == 0:
        return RegressionOutcome(
            achieved_recall=0.0,
            precision_at_operating_point=0.0,
            achieved_target=False,
            threshold=0.0,
            true_positives=0,
            false_positives=0,
            false_negatives=0,
            per_perturbation_flag_rate={},
            missed=[],
        )

    scored: list[tuple[float, bool]] = []
    for r in mutating:
        scored.append((_regression_signal(r), True))
    for r in preserving:
        scored.append((_regression_signal(r), False))
    scored.sort(key=lambda x: -x[0])

    # Sweep thresholds by walking down the sorted signals.
    best_recall = 0.0
    best_precision = 0.0
    best_threshold = float("inf")
    best_tp = best_fp = 0
    best_gap = float("inf")

    tp = fp = 0
    for i, (sig, is_pos) in enumerate(scored):
        if is_pos:
            tp += 1
        else:
            fp += 1
        recall = tp / total_positives
        precision = tp / (tp + fp)
        # Pick operating point closest to target_recall (prefer meeting or exceeding it).
        gap = abs(recall - target_recall)
        if recall >= target_recall and gap < best_gap:
            best_gap = gap
            best_recall = recall
            best_precision = precision
            best_threshold = sig
            best_tp, best_fp = tp, fp
        elif recall < target_recall and (best_recall < target_recall):
            # Track max-achieved recall in case we never hit target.
            if recall > best_recall:
                best_recall = recall
                best_precision = precision
                best_threshold = sig
                best_tp, best_fp = tp, fp

    achieved_target = best_recall >= target_recall

    # Per-perturbation flag rate at the chosen threshold.
    per_perturbation_flag_rate: dict[str, tuple[int, int]] = {}
    missed: list[PerturbationResult] = []
    for r in mutating:
        name = r.perturbed.perturbation_name
        flagged = _regression_signal(r) >= best_threshold
        f, t = per_perturbation_flag_rate.get(name, (0, 0))
        per_perturbation_flag_rate[name] = (f + int(flagged), t + 1)
        if not flagged:
            missed.append(r)

    per_pert_rate = {
        name: (f / t if t else 0.0) for name, (f, t) in per_perturbation_flag_rate.items()
    }
    false_negatives = total_positives - best_tp

    return RegressionOutcome(
        achieved_recall=best_recall,
        precision_at_operating_point=best_precision,
        achieved_target=achieved_target,
        threshold=best_threshold,
        true_positives=best_tp,
        false_positives=best_fp,
        false_negatives=false_negatives,
        per_perturbation_flag_rate=per_pert_rate,
        missed=missed,
    )


def per_criterion_drift(
    results: Iterable[PerturbationResult],
) -> dict[str, dict[CriterionKey, float]]:
    """Mean absolute delta per (perturbation, criterion) — the heatmap for the report."""
    grouped: dict[str, dict[CriterionKey, list[float]]] = {}
    for r in results:
        name = r.perturbed.perturbation_name
        grouped.setdefault(name, {c: [] for c in ALL_CRITERIA})
        for c, d in r.deltas().items():
            grouped[name][c].append(abs(d))
    return {
        name: {c: (statistics.mean(v) if v else 0.0) for c, v in per_c.items()}
        for name, per_c in grouped.items()
    }
