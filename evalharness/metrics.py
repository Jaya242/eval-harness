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
   Sweep a threshold over that signal. A variant is FLAGGED when its signal is
   >= the threshold. Variants with equal signals are always flagged together
   (the sweep moves over distinct signal values, never between tied ones), and
   a signal of 0 (no movement in the expected direction) is never flagged. For
   every operating point, precision (frac of flagged variants that were true
   mutations) and recall (frac of true mutations flagged) are computed from the
   actual flagged set. We report the operating point with the smallest recall
   that still meets the target (0.9); recall below the target is never rounded
   up or reported as meeting it.

   True-negative controls come from PRESERVING variants: they should NOT be
   flagged. Their regression signal is the largest score drop on any criterion;
   flagging them is a false positive.

   If the target recall is unachievable (e.g., fixture data too weak, or some
   mutations produce no signal at all), we report the maximum achievable recall
   (at the operating point with the best precision among those) alongside its
   precision and set `achieved_target=False`. Never silently substitute a
   different recall target. If nothing can be flagged, the threshold is +inf and
   TP = FP = 0.
"""
from __future__ import annotations

import math
import statistics
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

from evalharness.calibration import Calibration
from evalharness.types import (
    ALL_CRITERIA,
    Answer,
    CriterionKey,
    ExpectedEffect,
    PerturbationResult,
    PerturbedAnswer,
)


TARGET_RECALL = 0.9

# Scores are rounded to 2 decimals, so differences of "equal" drops differ in the
# last float bits (e.g. 1.0-0.7 vs 1.12-0.82). Comparisons use this many decimals
# so mathematically equal signals tie, and |delta| == epsilon counts as within.
_SIGNAL_DECIMALS = 9


@dataclass(frozen=True)
class InvarianceOutcome:
    total: int
    within_tolerance: int
    per_perturbation_rate: dict[str, float]
    violations: list[PerturbationResult]

    @property
    def rate(self) -> float:
        """Fraction within tolerance, or NaN when there were no variants.

        With zero variants the rate is undefined; 0.0 would read as "everything
        failed" and 1.0 as "everything passed", so we return NaN instead.
        """
        return self.within_tolerance / self.total if self.total else math.nan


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


@dataclass(frozen=True)
class SkippedVariant:
    """A perturbed variant that was left out of every metric, and why."""

    reference_id: str
    perturbation_name: str
    reason: str


def noop_reason(reference: Answer, perturbed: PerturbedAnswer) -> str | None:
    """Why this variant carries no signal, or None if it really changed the answer.

    A variant is a no-op if the perturbation reported an identity fallback (it
    could not apply, e.g. no number to alter) or if its text equals the reference.
    Scoring it would measure evaluator noise only, so it must not count as a
    missed regression (MUTATE) or a free invariance pass (PRESERVE).
    """
    fallback = perturbed.answer.metadata.get("identity_fallback")
    if fallback:
        return f"identity_fallback: {fallback}"
    if perturbed.answer.text == reference.text:
        return "text_unchanged"
    return None


def _reject_duplicate_records(results: Sequence[PerturbationResult]) -> None:
    """Each (reference answer, perturbation) pair must appear exactly once.

    That pair is what the pipeline produces (one variant per answer per registered
    perturbation) and what the variant's own id encodes. A repeated pair would be
    counted twice in every rate, so it is an error, never silently deduplicated.
    """
    counts = Counter((r.reference.id, r.perturbed.perturbation_name) for r in results)
    duplicates = sorted((k, n) for k, n in counts.items() if n > 1)
    if duplicates:
        shown = ", ".join(f"({ref!r}, {name!r}) x{n}" for (ref, name), n in duplicates[:5])
        more = f" and {len(duplicates) - 5} more" if len(duplicates) > 5 else ""
        raise ValueError(
            f"Duplicate perturbation results for (reference id, perturbation): "
            f"{shown}{more}. Each pair may appear only once."
        )


def invariance_rate(
    preserving_results: Iterable[PerturbationResult],
    calibration: Calibration,
) -> InvarianceOutcome:
    """Fraction of preserving variants that stayed within epsilon on ALL criteria.

    An empty input yields total=0, no violations and an undefined (NaN) rate.
    """
    results = list(preserving_results)
    for r in results:
        if r.perturbed.expected_effect != ExpectedEffect.PRESERVE:
            raise ValueError(
                f"invariance_rate accepts only PRESERVE variants, got "
                f"{r.perturbed.expected_effect.value} variant "
                f"'{r.perturbed.perturbation_name}' for '{r.reference.id}'."
            )
    _reject_duplicate_records(results)
    if not results:
        return InvarianceOutcome(
            total=0,
            within_tolerance=0,
            per_perturbation_rate={},
            violations=[],
        )
    within = 0
    violations: list[PerturbationResult] = []
    per_perturbation_counts: dict[str, tuple[int, int]] = {}  # name -> (within, total)

    for r in results:
        deltas = r.deltas()
        ok = all(
            round(abs(deltas[c]), _SIGNAL_DECIMALS)
            <= round(calibration.epsilon(c), _SIGNAL_DECIMALS)
            for c in ALL_CRITERIA
        )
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


def regression_signal(r: PerturbationResult) -> float:
    """Positive value = evidence of a regression on the expected criterion in the
    expected direction. Larger = stronger evidence.

    For preserving variants (no expected criterion), we take the max drop across
    all criteria as their signal — flagging them is a false positive.
    """
    if r.perturbed.expected_effect == ExpectedEffect.MUTATE:
        c = r.perturbed.target_criterion
        direction = r.perturbed.expected_direction
        if c is None or direction not in ("down", "up"):
            raise ValueError(
                f"MUTATE variant '{r.perturbed.perturbation_name}' for "
                f"'{r.reference.id}' needs target_criterion and expected_direction "
                f"('down' or 'up'); got {c!r} and {direction!r}."
            )
        delta = r.deltas()[c]  # perturbed - reference
        # expected_direction "down" means we expect delta < 0.
        signal = -delta if direction == "down" else delta
        return round(max(0.0, signal), _SIGNAL_DECIMALS)
    # preserving: signal = magnitude of the largest drop on any criterion.
    return round(max(0.0, max(-d for d in r.deltas().values())), _SIGNAL_DECIMALS)


# Historical private name, kept so existing imports keep working.
_regression_signal = regression_signal


def regression_precision_at_recall(
    all_results: Iterable[PerturbationResult],
    target_recall: float = TARGET_RECALL,
) -> RegressionOutcome:
    """Compute precision at the lowest-recall operating point meeting target_recall.

    Positives = variants where the evaluator flagged the perturbation as a
    regression (signal >= threshold, signal > 0). Ground truth positive = MUTATE
    variant. Tied signals are flagged as a group. TP/FP/FN, precision and recall
    are all derived from the flagged set at the reported threshold.

    If no operating point reaches target_recall, the operating point with the
    highest recall (ties broken by higher precision, i.e. the higher threshold)
    is reported and `achieved_target` is False.
    """
    if not 0.0 < target_recall <= 1.0:
        raise ValueError("target_recall must be in the interval (0, 1].")

    results = list(all_results)
    _reject_duplicate_records(results)
    mutating = [r for r in results if r.perturbed.expected_effect == ExpectedEffect.MUTATE]
    preserving = [r for r in results if r.perturbed.expected_effect == ExpectedEffect.PRESERVE]

    total_positives = len(mutating)
    if total_positives == 0:
        # Recall is undefined without positives; nothing is flagged.
        return RegressionOutcome(
            achieved_recall=0.0,
            precision_at_operating_point=0.0,
            achieved_target=False,
            threshold=math.inf,
            true_positives=0,
            false_positives=0,
            false_negatives=0,
            per_perturbation_flag_rate={},
            missed=[],
        )

    mutating_signals = [_regression_signal(r) for r in mutating]
    preserving_signals = [_regression_signal(r) for r in preserving]

    def counts_at(threshold: float) -> tuple[int, int]:
        tp = sum(1 for sig in mutating_signals if sig >= threshold)
        fp = sum(1 for sig in preserving_signals if sig >= threshold)
        return tp, fp

    # Candidate thresholds are the distinct positive signal values, highest first.
    # Each candidate flags EVERY variant tied at that value, so a tied group is
    # never split across the operating point.
    candidates = sorted(
        {sig for sig in mutating_signals + preserving_signals if sig > 0.0},
        reverse=True,
    )

    # Default: flag nothing.
    best_threshold = math.inf
    best_tp = best_fp = 0
    best_recall = 0.0
    best_precision = 0.0
    achieved_target = False

    for threshold in candidates:
        tp, fp = counts_at(threshold)
        recall = tp / total_positives
        precision = tp / (tp + fp)  # tp + fp >= 1: at least one signal == threshold
        if recall >= target_recall:
            # Recall only grows as the threshold drops, so the first candidate
            # that meets the target has the best precision among those that do.
            best_threshold, best_tp, best_fp = threshold, tp, fp
            best_recall, best_precision = recall, precision
            achieved_target = True
            break
        if recall > best_recall:
            # Strict improvement only: on equal recall keep the higher threshold.
            best_threshold, best_tp, best_fp = threshold, tp, fp
            best_recall, best_precision = recall, precision

    # Per-perturbation flag rate at the chosen threshold.
    flag_counts: dict[str, tuple[int, int]] = {}
    missed: list[PerturbationResult] = []
    for r, sig in zip(mutating, mutating_signals):
        name = r.perturbed.perturbation_name
        flagged = sig >= best_threshold
        f, t = flag_counts.get(name, (0, 0))
        flag_counts[name] = (f + int(flagged), t + 1)
        if not flagged:
            missed.append(r)

    return RegressionOutcome(
        achieved_recall=best_recall,
        precision_at_operating_point=best_precision,
        achieved_target=achieved_target,
        threshold=best_threshold,
        true_positives=best_tp,
        false_positives=best_fp,
        false_negatives=total_positives - best_tp,
        per_perturbation_flag_rate={
            name: (f / t if t else 0.0) for name, (f, t) in flag_counts.items()
        },
        missed=missed,
    )


def per_criterion_drift(
    results: Iterable[PerturbationResult],
) -> dict[str, dict[CriterionKey, float]]:
    """Mean absolute delta per (perturbation, criterion) — the heatmap for the report."""
    results = list(results)
    _reject_duplicate_records(results)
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
