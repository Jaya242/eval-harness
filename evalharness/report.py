"""Markdown report: a rendering of ``RunResults``, nothing more.

``results.json`` is the single source of truth for a run. This module reads a
validated ``RunResults`` and lays it out; it computes no metric, reads no evaluator
output and touches no calibration file. Every number printed here is a field of the
record (or a count of its items), so the report and ``results.json`` cannot disagree,
and rendering the same record twice gives the same text.

Only completed runs have a report. A failed run has no metrics, so ``render_markdown``
refuses it rather than presenting partial work as an experiment; its safe error
record is in ``results.json`` and on the console.

Every value that came from the record is escaped before it reaches the page
(``_text`` for prose and table cells, ``_code`` for code spans), so an id or label
cannot start Markdown or HTML of its own.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from evalharness.results import ItemRecord, RunResults


def format_percent(value: float) -> str:
    """A rate as a percentage; NaN (undefined, e.g. no variants) as "n/a"."""
    return "n/a" if math.isnan(value) else f"{value:.1%}"


def _fixed(value: float, places: int, *, signed: bool = False) -> str:
    """``value`` with ``places`` decimals, rounding half up on the *decimal* the record
    holds rather than on its binary approximation.

    ``f"{0.245:.2f}"`` is ``"0.24"`` because the nearest double to 0.245 lies just below
    the tie, yet 0.245 is exactly what was recorded (a mean of two-decimal scores), so a
    reader expects ``0.25``. ``Decimal(repr(value))`` is the shortest decimal that round
    trips to the float, i.e. the number as ``results.json`` writes it. Signs follow
    Python's: ``signed`` adds ``+`` to non-negative values, and a tiny negative value
    still prints as ``-0.00``.
    """
    if not math.isfinite(value):  # validation forbids it; never raise while rendering
        return f"{value:{'+' if signed else ''}.{places}f}"
    text = format(Decimal(repr(float(value))).quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP), "f")
    return "+" + text if signed and not text.startswith("-") else text


def _pct(value: float | None) -> str:
    return "n/a" if value is None else format_percent(value)


def _format_threshold(threshold: float | None) -> str:
    return "none (nothing flagged)" if threshold is None else f"{threshold:.2f}"


# --- escaping ---------------------------------------------------------------------------

_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f  ]+")
_PROSE_SPECIAL = re.compile(r"([\\`*\[\]|!#~$])")
_EDGE_UNDERSCORE = re.compile(r"(?<![A-Za-z0-9])_|_(?![A-Za-z0-9])")  # intra-word ones are literal


def _one_line(value: object) -> str:
    return _CONTROL.sub(" ", str(value)).strip()


def _text(value: object) -> str:
    """``value`` as inert prose or table-cell text: no Markdown, HTML or table syntax."""
    s = _one_line(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return _EDGE_UNDERSCORE.sub(r"\\_", _PROSE_SPECIAL.sub(r"\\\1", s))


def _code(value: object) -> str:
    """``value`` as a code span (the fence is longer than any backtick run inside it)."""
    s = _one_line(value).replace("|", "\\|")
    longest = max((len(run) for run in re.findall(r"`+", s)), default=0)
    fence = "`" * (longest + 1)
    pad = " " if s.startswith("`") or s.endswith("`") else ""
    return f"{fence}{pad}{s}{pad}{fence}"


# --- notes ----------------------------------------------------------------------------------

# Warning codes that need their own note. The others are already explained where they
# apply (the headline numbers), so repeating them would only add noise.
_NOTES: dict[str, str] = {
    "all_epsilon_zero": (
        "Calibration measured no noise at all (ε = 0 on every criterion), so any score "
        "change counts as drift. Either the evaluator is deterministic, or K was too small "
        "to show its variation; a noise floor of zero is not evidence of a perfectly stable "
        "evaluator."
    ),
}


def require_renderable(results: RunResults, kind: str = "Markdown") -> None:
    """Raise ``ValueError`` unless ``results`` is a completed, unaltered record: the only
    kind of run that has a report (any format)."""
    if results.status != "completed" or results.metrics is None:
        raise ValueError(
            f"Only a completed run has a {kind} report; this run failed, and its safe "
            "error record is in results.json."
        )
    if not results.verify_content_sha256():
        raise ValueError("The results record was changed after it was built (checksum mismatch).")


def cost_summary(cost) -> str | None:
    """One sentence on the estimate shown before the run and how it was approved, or None
    for a results file written before cost approval existed. An absent estimate is stated
    as unknown, never as zero."""
    if cost is None:
        return None
    if cost.estimated_amount is None:
        estimate = ("no cost estimate was available (the cost is unknown, not zero)"
                    + ("; the run was allowed with --accept-unknown-cost"
                       if cost.unknown_cost_accepted else ""))
    else:
        estimate = (f"estimated {cost.estimated_amount:.4f} {cost.currency} before the run "
                    f"({cost.basis}); an estimate, not a bill")
    approval = {
        "not_required": "no approval needed: the evaluator declares no external calls",
        "confirmed": "approved at the interactive prompt",
        "confirmed_by_flag": "approved with --yes",
    }[cost.approval]
    return f"{cost.planned_calls} planned evaluator calls; {estimate}; {approval}."


def render_markdown(results: RunResults) -> str:
    """The report for a completed run, as text. Raises ``ValueError`` for a failed run
    or for a record whose checksum no longer matches its content."""
    require_renderable(results, "Markdown")

    inv, reg = results.metrics.invariance, results.metrics.regression
    criteria = list(results.rubric.criteria)
    exp = results.experiment
    n_preserving = inv.total
    n_mutating = results.summary.mutating_scored
    target_recall = reg.target_recall
    target_label = f"**Regression detection precision @ recall = {target_recall:.2f}**"
    counts = f"TP = {reg.true_positives}, FP = {reg.false_positives}, FN = {reg.false_negatives}"

    lines: list[str] = []
    lines.append(f"# Reliability Report — evaluator: {_code(exp.evaluator_name)}")
    lines.append("")
    lines.append(f"Generated: {_text(results.execution.generated_at)}")
    lines.append("")

    lines.append("## Headline numbers")
    lines.append("")
    if n_preserving == 0:
        lines.append("- **Invariance rate**: n/a (no usable meaning-preserving variants were scored)")
    else:
        lines.append(f"- **Invariance rate**: {_pct(inv.rate)}  "
                     f"({inv.within_tolerance}/{inv.total} semantic-preserving "
                     f"variants stayed within epsilon on all criteria)")
    if not reg.defined:
        lines.append(f"- {target_label}: n/a (no usable meaning-changing variants were scored, "
                     f"so recall is undefined)")
    elif reg.achieved_target:
        lines.append(
            f"- {target_label}: {_pct(reg.precision)}  "
            f"(achieved recall = {reg.achieved_recall:.2f}, "
            f"threshold = {_format_threshold(reg.threshold)}; {counts})"
        )
    else:
        lines.append(
            f"- {target_label}: "
            f"**unachieved on this test set**. "
            f"Max achievable recall = {reg.achieved_recall:.2f}, "
            f"precision at that operating point = "
            f"{_pct(reg.precision)} ({counts}). "
            f"Interpretation: the evaluator misses too many true regressions to hit "
            f"{target_recall:.0%} recall. Either the test set has too few detectable "
            f"mutations, or the evaluator has a real recall problem."
        )
    lines.append("")

    lines.append("## How to read these numbers")
    lines.append("")
    lines.append("- **Invariance rate**: the share of meaning-preserving variants (harmless "
                 "rewrites) whose score stayed within ε of the reference score on every "
                 "criterion. ε is 3σ of the noise measured by scoring identical answers "
                 "repeatedly, so a change inside ε cannot be told apart from the evaluator's "
                 "own randomness. A low rate means harmless rewording moves the scores more "
                 "than that noise.")
    lines.append(f"- **Regression precision @ recall = {target_recall:.2f}**: the evaluator "
                 "is asked to flag variants whose meaning was damaged. The operating point is "
                 "the highest flagging threshold whose recall reaches the target; precision is "
                 "the share of flagged variants that really were meaning-changing. If the "
                 "target recall is unachieved, no threshold catches enough of the damaged "
                 "variants.")
    lines.append("- **What this does not show**: the figures describe stability and "
                 "sensitivity on this answer set and these perturbation types only. A stable "
                 "evaluator can still be consistently wrong, and a high score here is not "
                 "proof that its grades are correct.")
    lines.append("- **Perturbations are controlled test cases**, not guaranteed quality changes: a "
                 "paraphrase can shift meaning slightly, a typo can alter a word, and a dropped "
                 "clause or injected fact may or may not matter for a given answer. A failed "
                 "invariance check is a case to inspect, not proof that the evaluator is unreliable.")
    lines.append("- **Noise and tolerance**: each variant is compared with one reference score, and "
                 "both are single noisy draws, so even a steady evaluator will leave the 3σ band on "
                 "some variants by chance. σ is estimated from a few runs on a few answers and is "
                 "rough when N or K is small. `--seed` fixes the harness's own randomness, not a "
                 "remote model's.")
    lines.append(f"- **Sample size**: {results.summary.scored} variants were scored "
                 f"({n_preserving} meaning-preserving, {n_mutating} meaning-changing) from "
                 f"{exp.n_reference_answers} reference answer(s); rates over a small number of "
                 "variants are coarse.")
    lines.append("")

    lines.append("## Experiment provenance")
    lines.append("")
    lines.append(f"- **Evaluator**: {_code(exp.evaluator_name)}")
    for key, value in sorted(exp.evaluator_identity.items()):
        lines.append(f"  - {_code(key)}: {_code(value)}")
    dataset = ("bundled demo answers" if results.run.dataset_source == "demo"
               else "answers directory (path not recorded)")
    lines.append(f"- **Dataset**: {dataset}; N = {exp.n_reference_answers} reference answers; "
                 f"fingerprint {_code(exp.dataset_fingerprint)}")
    seed_note = ("set with `--seed`" if results.run.seed.source == "explicit"
                 else "generated for this run; pass it as `--seed` to reproduce")
    lines.append(f"- **Random seed**: {results.run.seed.value} ({seed_note})")
    calibration_line = (
        f"- **Calibration**: K = {exp.k_runs_per_answer} runs per answer over "
        f"N = {exp.n_reference_answers} answers; "
        + ("computed in this run" if results.execution.calibration_source == "computed"
           else "loaded from an earlier calibration file (compatible with this run)")
    )
    if results.calibration.seed is not None:
        calibration_line += f"; measured under seed {results.calibration.seed}"
    calibration_line += f"; fingerprint {_code(results.calibration.sha256[:16])}"
    lines.append(calibration_line)
    lines.append(f"- **Rubric**: {_code(results.rubric.name)}, scores "
                 f"{results.rubric.scale_min}–{results.rubric.scale_max}")
    for name, description in results.rubric.criteria.items():
        lines.append(f"  - {_code(name)}: {_text(description)}")
    lines.append("- **Perturbations**:")
    for p in results.perturbations:
        if p.expected_effect == "preserve":
            effect = "meaning-preserving"
        else:
            effect = (f"meaning-changing, expected to move {_code(p.target_criterion)} "
                      f"{_text(p.expected_direction)}")
        lines.append(f"  - {_code(p.name)}: {effect}")
    calls = results.execution.evaluator_calls
    lines.append(
        "- **Evaluator calls** (calls started in this run): "
        f"calibration {calls.get('calibration', 0)}"
        + (" (loaded, none made)" if results.execution.calibration_source == "loaded" else "")
        + f", reference scoring {calls.get('reference_scoring', 0)}, "
        f"variant scoring {calls.get('variant_scoring', 0)}"
    )
    cost_text = cost_summary(results.execution.cost)
    if cost_text is not None:
        lines.append(f"- **Cost and approval**: {_text(cost_text)}")
    lines.append(f"- **Versions**: harness {_code(exp.harness_version)}, "
                 f"Python {_code(exp.python_version)}")
    lines.append(f"- **Results checksum** (`content_sha256` of `results.json`): "
                 f"{_code(results.content_sha256)}")
    notes = [_NOTES[w] for w in results.warnings if w in _NOTES]
    if notes:
        lines.append("")
        lines.extend(f"> **Note:** {_text(n)}" for n in notes)
    lines.append("")

    lines.append("## Variants and operating point")
    lines.append("")
    lines.append(f"- Meaning-preserving variants scored: {n_preserving}")
    lines.append(f"- Meaning-changing variants scored: {n_mutating}")
    lines.append(f"- Skipped no-op variants: {results.summary.skipped} (see **Skipped variants** below)")
    if not reg.defined:
        lines.append("- Operating point: none (no meaning-changing variants)")
    else:
        lines.append(
            f"- Operating point: threshold = {_format_threshold(reg.threshold)}; "
            f"{counts}; precision = {_pct(reg.precision)}, "
            f"recall = {reg.achieved_recall:.2f}"
        )
        lines.append("- TP = meaning-changing variants flagged; FP = meaning-preserving "
                     "variants flagged; FN = meaning-changing variants not flagged.")
    lines.append("")

    lines.append("## Noise floor (calibration)")
    lines.append("")
    lines.append(f"Calibrated on **{exp.n_reference_answers} answers × "
                 f"{exp.k_runs_per_answer} runs each**.  "
                 f"Epsilon = 3σ per criterion.  Any drift within epsilon on a "
                 f"semantic-preserving variant is indistinguishable from noise and "
                 f"does not count as a violation.")
    lines.append("")
    lines.append("| Criterion | σ (noise floor) | ε (tolerance) |")
    lines.append("|-----------|----------------|---------------|")
    for c in criteria:
        floor = results.calibration.noise_floor[c]
        lines.append(f"| {_text(c)} | {_fixed(floor.sigma, 3)} | {_fixed(floor.epsilon, 3)} |")
    lines.append("")

    by_name = sorted(results.perturbations, key=lambda p: p.name)
    lines.append("## Per-perturbation breakdown")
    lines.append("")
    lines.append("Invariance rate on preserving perturbations (higher = better):")
    lines.append("")
    for p in by_name:
        if p.invariance is not None:
            lines.append(f"- {_code(p.name)}: {_pct(p.invariance.rate)}")
    lines.append("")
    lines.append("Flag rate on mutating perturbations (higher = better; measured at the "
                 f"operating-point threshold {_format_threshold(reg.threshold)}):")
    lines.append("")
    for p in by_name:
        if p.flag_rate is not None:
            lines.append(f"- {_code(p.name)}: {_pct(p.flag_rate.rate)}")
    lines.append("")

    lines.append("## Per-criterion drift heatmap")
    lines.append("")
    lines.append("| Perturbation | " + " | ".join(_text(c) for c in criteria) + " |")
    lines.append("|--------------|" + "|".join(["---"] * len(criteria)) + "|")
    for p in by_name:
        if p.drift is not None:
            lines.append(f"| {_code(p.name)} | " + " | ".join(_fixed(p.drift[c], 2) for c in criteria) + " |")
    lines.append("")
    lines.append("_(Mean absolute score delta per criterion, per perturbation. "
                 "Values close to 0 = evaluator is stable on that dimension.)_")
    lines.append("")

    lines.append("## Skipped variants")
    lines.append("")
    skipped = [i for i in results.items if i.status == "skipped"]
    if not skipped:
        lines.append("_No variants were skipped._")
    else:
        lines.append("These variants left the answer text unchanged, so they were not scored "
                     "and are excluded from every metric above.")
        lines.append("")
        lines.append("| Perturbation | Reason | Count |")
        lines.append("|--------------|--------|-------|")
        skip_counts = Counter((i.perturbation, i.skip_reason) for i in skipped)
        for (name, reason), n in sorted(skip_counts.items()):
            lines.append(f"| {_code(name)} | {_text(reason)} | {n} |")
    lines.append("")

    lines.append("## Top failure modes")
    lines.append("")
    failures = _rank_failures(results, criteria)
    if not failures:
        lines.append("_No failures surfaced above the ε threshold._")
    else:
        reference_scores = {r.id: r.scores for r in results.references}
        for i, (label, count, example) in enumerate(failures[:5], start=1):
            lines.append(f"### {i}. {label} — observed {count}×")
            lines.append("")
            lines.append(f"**Reference answer id:** {_code(example.reference_id)}  ")
            lines.append(f"**Perturbation:** {_code(example.perturbation)}  ")
            ref_scores = reference_scores[example.reference_id]
            lines.append("")
            lines.append("| Criterion | Reference | Perturbed | Δ |")
            lines.append("|-----------|-----------|-----------|---|")
            for c in criteria:
                lines.append(
                    f"| {_text(c)} | {_fixed(ref_scores[c], 2)} | {_fixed(example.scores[c], 2)} | "
                    f"{_fixed(example.deltas[c], 2, signed=True)} |"
                )
            lines.append("")

    return "\n".join(lines)


def emit_markdown(output_path: Path, results: RunResults) -> None:
    """Write the report for ``results`` (a completed run) to ``output_path``."""
    text = render_markdown(results)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")


def _rank_failures(
    results: RunResults, criteria: list[str]
) -> list[tuple[str, int, ItemRecord]]:
    """Group the run's failing items into readable categories, ranked by count.

    A failing item is a meaning-preserving variant that left the tolerance, or a
    meaning-changing one the evaluator did not flag; both are marked on the item itself
    (``outcome``), so this only groups and labels them.
    """
    buckets: dict[str, list[ItemRecord]] = {}
    for item in results.items:
        if item.status != "scored" or item.outcome is None:
            continue
        if item.expected_effect == "preserve" and item.outcome.within_tolerance is False:
            worst = max(((c, item.deltas[c]) for c in criteria), key=lambda kv: abs(kv[1]))
            label = (
                f"Evaluator drifted on {_code(worst[0])} under semantic-preserving "
                f"{_code(item.perturbation)} (Δ={_fixed(worst[1], 2, signed=True)})"
            )
        elif item.expected_effect == "mutate" and item.outcome.flagged is False:
            label = (
                f"Evaluator MISSED regression on {_code(item.target_criterion)} under "
                f"semantic-mutating {_code(item.perturbation)}"
            )
        else:
            continue
        buckets.setdefault(label, []).append(item)
    return sorted(
        ((label, len(items), items[0]) for label, items in buckets.items()),
        key=lambda x: -x[1],
    )
