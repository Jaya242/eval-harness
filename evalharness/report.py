"""Markdown report emitter — the artifact that goes in the deck."""
from __future__ import annotations

import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

from evalharness.calibration import Calibration
from evalharness.metrics import (
    InvarianceOutcome,
    RegressionOutcome,
    SkippedVariant,
    TARGET_RECALL,
    per_criterion_drift,
)
from evalharness.types import ALL_CRITERIA, ExpectedEffect, PerturbationResult


def format_percent(value: float) -> str:
    """A rate as a percentage; NaN (undefined, e.g. no variants) as "n/a"."""
    return "n/a" if math.isnan(value) else f"{value:.1%}"


def _format_threshold(threshold: float) -> str:
    return "none (nothing flagged)" if math.isinf(threshold) else f"{threshold:.2f}"


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def emit_markdown(
    output_path: Path,
    evaluator_name: str,
    calibration: Calibration,
    all_results: list[PerturbationResult],
    invariance: InvarianceOutcome,
    regression: RegressionOutcome,
    skipped: Sequence[SkippedVariant] = (),
) -> None:
    lines: list[str] = []
    lines.append(f"# Reliability Report — evaluator: `{evaluator_name}`")
    lines.append("")
    lines.append(f"Generated: {_now_iso()}")
    lines.append("")

    n_preserving = invariance.total
    n_mutating = regression.true_positives + regression.false_negatives
    target_label = f"**Regression detection precision @ recall = {TARGET_RECALL:.2f}**"
    counts = (
        f"TP = {regression.true_positives}, FP = {regression.false_positives}, "
        f"FN = {regression.false_negatives}"
    )

    lines.append("## Headline numbers")
    lines.append("")
    if n_preserving == 0:
        lines.append("- **Invariance rate**: n/a (no usable meaning-preserving variants were scored)")
    else:
        lines.append(f"- **Invariance rate**: {format_percent(invariance.rate)}  "
                     f"({invariance.within_tolerance}/{invariance.total} semantic-preserving "
                     f"variants stayed within epsilon on all criteria)")
    if n_mutating == 0:
        lines.append(f"- {target_label}: n/a (no usable meaning-changing variants were scored, "
                     f"so recall is undefined)")
    elif regression.achieved_target:
        lines.append(
            f"- {target_label}: "
            f"{format_percent(regression.precision_at_operating_point)}  "
            f"(achieved recall = {regression.achieved_recall:.2f}, "
            f"threshold = {_format_threshold(regression.threshold)}; {counts})"
        )
    else:
        lines.append(
            f"- {target_label}: "
            f"**unachieved on this test set**. "
            f"Max achievable recall = {regression.achieved_recall:.2f}, "
            f"precision at that operating point = "
            f"{format_percent(regression.precision_at_operating_point)} ({counts}). "
            f"Interpretation: the evaluator misses too many true regressions to hit "
            f"{TARGET_RECALL:.0%} recall. Either the test set has too few detectable "
            f"mutations, or the evaluator has a real recall problem."
        )
    lines.append("")

    lines.append("## Variants and operating point")
    lines.append("")
    lines.append(f"- Meaning-preserving variants scored: {n_preserving}")
    lines.append(f"- Meaning-changing variants scored: {n_mutating}")
    lines.append(f"- Skipped no-op variants: {len(skipped)} (see **Skipped variants** below)")
    if n_mutating == 0:
        lines.append("- Operating point: none (no meaning-changing variants)")
    else:
        lines.append(
            f"- Operating point: threshold = {_format_threshold(regression.threshold)}; "
            f"{counts}; precision = {format_percent(regression.precision_at_operating_point)}, "
            f"recall = {regression.achieved_recall:.2f}"
        )
        lines.append("- TP = meaning-changing variants flagged; FP = meaning-preserving "
                     "variants flagged; FN = meaning-changing variants not flagged.")
    lines.append("")

    lines.append("## Noise floor (calibration)")
    lines.append("")
    lines.append(f"Calibrated on **{calibration.n_reference_answers} answers × "
                 f"{calibration.k_runs_per_answer} runs each**.  "
                 f"Epsilon = 3σ per criterion.  Any drift within epsilon on a "
                 f"semantic-preserving variant is indistinguishable from noise and "
                 f"does not count as a violation.")
    lines.append("")
    lines.append("| Criterion | σ (noise floor) | ε (tolerance) |")
    lines.append("|-----------|----------------|---------------|")
    for c in ALL_CRITERIA:
        lines.append(
            f"| {c} | {calibration.sigma_per_criterion[c]:.3f} | "
            f"{calibration.epsilon_per_criterion[c]:.3f} |"
        )
    lines.append("")

    lines.append("## Per-perturbation breakdown")
    lines.append("")
    lines.append("Invariance rate on preserving perturbations (higher = better):")
    lines.append("")
    for name, rate in sorted(invariance.per_perturbation_rate.items()):
        lines.append(f"- `{name}`: {rate:.1%}")
    lines.append("")
    lines.append("Flag rate on mutating perturbations (higher = better; measured at the "
                 f"operating-point threshold {_format_threshold(regression.threshold)}):")
    lines.append("")
    for name, rate in sorted(regression.per_perturbation_flag_rate.items()):
        lines.append(f"- `{name}`: {rate:.1%}")
    lines.append("")

    lines.append("## Per-criterion drift heatmap")
    lines.append("")
    drift = per_criterion_drift(all_results)
    header = "| Perturbation | " + " | ".join(ALL_CRITERIA) + " |"
    sep = "|--------------|" + "|".join(["---"] * len(ALL_CRITERIA)) + "|"
    lines.append(header)
    lines.append(sep)
    for name in sorted(drift):
        row = "| `" + name + "` | " + " | ".join(
            f"{drift[name][c]:.2f}" for c in ALL_CRITERIA
        ) + " |"
        lines.append(row)
    lines.append("")
    lines.append("_(Mean absolute score delta per criterion, per perturbation. "
                 "Values close to 0 = evaluator is stable on that dimension.)_")
    lines.append("")

    lines.append("## Skipped variants")
    lines.append("")
    if not skipped:
        lines.append("_No variants were skipped._")
    else:
        lines.append("These variants left the answer text unchanged, so they were not scored "
                     "and are excluded from every metric above.")
        lines.append("")
        lines.append("| Perturbation | Reason | Count |")
        lines.append("|--------------|--------|-------|")
        counts = Counter((v.perturbation_name, v.reason) for v in skipped)
        for (name, reason), n in sorted(counts.items()):
            lines.append(f"| `{name}` | {reason} | {n} |")
    lines.append("")

    lines.append("## Top failure modes")
    lines.append("")
    failures = _rank_failures(invariance.violations, regression.missed)
    if not failures:
        lines.append("_No failures surfaced above the ε threshold._")
    else:
        for i, (label, count, example) in enumerate(failures[:5], start=1):
            lines.append(f"### {i}. {label} — observed {count}×")
            lines.append("")
            lines.append(f"**Reference answer id:** `{example.reference.id}`  ")
            lines.append(f"**Perturbation:** `{example.perturbed.perturbation_name}`  ")
            ref_scores = example.reference_eval.by_criterion()
            pert_scores = example.perturbed_eval.by_criterion()
            lines.append("")
            lines.append("| Criterion | Reference | Perturbed | Δ |")
            lines.append("|-----------|-----------|-----------|---|")
            for c in ALL_CRITERIA:
                lines.append(
                    f"| {c} | {ref_scores[c]:.2f} | {pert_scores[c]:.2f} | "
                    f"{pert_scores[c] - ref_scores[c]:+.2f} |"
                )
            lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _rank_failures(
    invariance_violations: Iterable[PerturbationResult],
    regression_misses: Iterable[PerturbationResult],
) -> list[tuple[str, int, PerturbationResult]]:
    """Group failure examples into human-readable categories, ranked by count."""
    buckets: dict[str, list[PerturbationResult]] = {}

    for r in invariance_violations:
        # Which criterion had the largest violation?
        deltas = r.deltas()
        worst = max(deltas.items(), key=lambda kv: abs(kv[1]))
        label = (
            f"Evaluator drifted on `{worst[0]}` under semantic-preserving "
            f"`{r.perturbed.perturbation_name}` (Δ={worst[1]:+.2f})"
        )
        buckets.setdefault(label, []).append(r)

    for r in regression_misses:
        c = r.perturbed.target_criterion
        buckets_key = (
            f"Evaluator MISSED regression on `{c}` under semantic-mutating "
            f"`{r.perturbed.perturbation_name}`"
        )
        buckets.setdefault(buckets_key, []).append(r)

    return sorted(
        ((label, len(rs), rs[0]) for label, rs in buckets.items()),
        key=lambda x: -x[1],
    )
