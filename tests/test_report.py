"""Report content: degenerate inputs, TP/FP/FN agreement, skipped variants, encoding."""
import itertools
import math

import pytest

from evalharness.calibration import Calibration
from evalharness.metrics import (
    SkippedVariant,
    invariance_rate,
    per_criterion_drift,
    regression_precision_at_recall,
)
from evalharness.report import emit_markdown, format_percent
from evalharness.types import (
    ALL_CRITERIA,
    Answer,
    CriterionScore,
    EvalResult,
    ExpectedEffect,
    PerturbationResult,
    PerturbedAnswer,
)


def _cal(eps=0.6):
    return Calibration(
        evaluator_name="σ-judge", n_reference_answers=2, k_runs_per_answer=2,
        sigma_per_criterion={c: eps / 3 for c in ALL_CRITERIA},
        epsilon_per_criterion={c: eps for c in ALL_CRITERIA},
    )


_ids = itertools.count()


def _res(effect, facts_ref, facts_pert, name=None, ref_id=None):
    rid = ref_id or f"r{next(_ids)}"

    def ev(f):
        return EvalResult(answer_id=rid, scores=tuple(
            CriterionScore(criterion=c, score=f if c == "facts" else 5.0) for c in ALL_CRITERIA))
    mut = effect == ExpectedEffect.MUTATE
    return PerturbationResult(
        reference=Answer(id=rid, text="x"), reference_eval=ev(facts_ref),
        perturbed=PerturbedAnswer(
            perturbation_name=name or ("mut" if mut else "pres"), expected_effect=effect,
            target_criterion="facts" if mut else None, expected_direction="down" if mut else None,
            reference_id=rid, answer=Answer(id=f"{rid}::p", text="y")),
        perturbed_eval=ev(facts_pert),
    )


def _report(tmp_path, results, skipped=()):
    cal = _cal()
    pres = [r for r in results if r.perturbed.expected_effect == ExpectedEffect.PRESERVE]
    inv = invariance_rate(pres, cal)
    reg = regression_precision_at_recall(results)
    path = tmp_path / "r.md"
    emit_markdown(path, "σ-judge", cal, results, inv, reg, skipped=skipped)
    return path.read_text(encoding="utf-8"), inv, reg


def test_format_percent():
    assert format_percent(0.5) == "50.0%"
    assert format_percent(1.0) == "100.0%"
    assert format_percent(math.nan) == "n/a"


def test_report_shows_tp_fp_fn_matching_the_metrics(tmp_path):
    results = [
        _res(ExpectedEffect.MUTATE, 5, 2), _res(ExpectedEffect.MUTATE, 5, 3),
        _res(ExpectedEffect.MUTATE, 5, 5),                      # undetected
        _res(ExpectedEffect.PRESERVE, 5, 4), _res(ExpectedEffect.PRESERVE, 5, 5),
    ]
    text, inv, reg = _report(tmp_path, results)
    expected = f"TP = {reg.true_positives}, FP = {reg.false_positives}, FN = {reg.false_negatives}"
    assert expected in text
    assert f"Meaning-preserving variants scored: {inv.total}" in text
    assert f"Meaning-changing variants scored: {reg.true_positives + reg.false_negatives}" in text
    assert "unachieved" in text  # 2 of 3 mutations detectable -> recall 0.67 < 0.9


def test_report_with_no_variants_has_no_nan_or_misleading_text(tmp_path):
    text, inv, reg = _report(tmp_path, [])
    assert "nan" not in text.lower().replace("none", "")
    assert "n/a" in text
    assert "misses too many" not in text      # no mutating variants: nothing to blame on the evaluator
    assert "unachieved" not in text
    assert "Operating point: none" in text
    assert "inf" not in text.replace("information", "")


def test_report_zero_mutating_variants_still_reports_invariance(tmp_path):
    text, inv, reg = _report(tmp_path, [_res(ExpectedEffect.PRESERVE, 5, 5)])
    assert "**Invariance rate**: 100.0%" in text
    assert "recall is undefined" in text
    assert "misses too many" not in text


def test_report_zero_preserving_variants(tmp_path):
    text, inv, reg = _report(tmp_path, [_res(ExpectedEffect.MUTATE, 5, 1)])
    assert "**Invariance rate**: n/a" in text
    assert "nan" not in text.lower()
    assert "achieved recall = 1.00" in text


def test_report_nothing_flagged_threshold_is_not_printed_as_inf(tmp_path):
    # Mutating variant whose score went UP -> no signal -> nothing can be flagged.
    text, inv, reg = _report(tmp_path, [_res(ExpectedEffect.MUTATE, 5, 8), _res(ExpectedEffect.PRESERVE, 5, 5)])
    assert math.isinf(reg.threshold)
    assert "inf" not in text.replace("information", "")
    assert "none (nothing flagged)" in text
    assert "TP = 0, FP = 0, FN = 1" in text


def test_report_lists_skipped_variants_with_reasons_and_counts(tmp_path):
    skipped = [
        SkippedVariant("a", "dropped_clause", "identity_fallback: single_sentence"),
        SkippedVariant("b", "dropped_clause", "identity_fallback: single_sentence"),
        SkippedVariant("a", "paraphrase", "text_unchanged"),
    ]
    text, _, _ = _report(tmp_path, [_res(ExpectedEffect.MUTATE, 5, 2)], skipped)
    assert "Skipped no-op variants: 3" in text
    assert "| `dropped_clause` | identity_fallback: single_sentence | 2 |" in text
    assert "| `paraphrase` | text_unchanged | 1 |" in text


def test_report_without_skipped_says_so(tmp_path):
    text, _, _ = _report(tmp_path, [_res(ExpectedEffect.MUTATE, 5, 2)])
    assert "_No variants were skipped._" in text


def test_report_is_written_as_utf8(tmp_path):
    _report(tmp_path, [_res(ExpectedEffect.MUTATE, 5, 2)])
    raw = (tmp_path / "r.md").read_bytes()
    assert "σ".encode("utf-8") in raw and "ε".encode("utf-8") in raw


def test_per_criterion_drift_is_mean_absolute_delta():
    results = [_res(ExpectedEffect.MUTATE, 5, 2, name="p"), _res(ExpectedEffect.MUTATE, 5, 6, name="p")]
    drift = per_criterion_drift(results)
    assert drift["p"]["facts"] == pytest.approx((3 + 1) / 2)
    assert drift["p"]["depth"] == 0.0
    assert per_criterion_drift([]) == {}
