"""Report content for degenerate and hand-made runs: every case is a real ``RunResults``
(built with ``build_results``) rendered by ``emit_markdown``."""
import math
import re

import pytest

from evalharness.report import emit_markdown, format_percent, render_markdown
from tests.results_helpers import MUTATING, PRESERVING, synthetic_results


def _report(tmp_path, grid, **kw):
    res = synthetic_results(grid, **kw)
    path = tmp_path / "r.md"
    emit_markdown(path, res)
    return path.read_text(encoding="utf-8"), res


def test_format_percent():
    assert format_percent(0.5) == "50.0%"
    assert format_percent(1.0) == "100.0%"
    assert format_percent(math.nan) == "n/a"


def test_report_shows_tp_fp_fn_matching_the_metrics(tmp_path):
    text, res = _report(tmp_path, {
        "r0": {"mut": (5, 2), "pres": (5, 4)},
        "r1": {"mut": (5, 3), "pres": (5, 5)},
        "r2": {"mut": (5, 5), "pres": (5, 5)},   # r2's mutation is undetected
    })
    reg, inv = res.metrics.regression, res.metrics.invariance
    assert f"TP = {reg.true_positives}, FP = {reg.false_positives}, FN = {reg.false_negatives}" in text
    assert f"Meaning-preserving variants scored: {inv.total}" in text
    assert f"Meaning-changing variants scored: {reg.true_positives + reg.false_negatives}" in text
    assert "unachieved on this test set" in text  # 2 of 3 mutations detectable -> recall 0.67 < 0.9


def test_report_with_no_scored_variants_has_no_nan_or_misleading_text(tmp_path):
    text, _ = _report(tmp_path, {"r0": {"mut": "text_unchanged", "pres": "text_unchanged"}})
    assert not re.search(r"\bnan\b", text.lower())
    assert "n/a" in text
    assert "misses too many" not in text      # no mutating variants: nothing to blame on the evaluator
    assert "unachieved on this test set" not in text
    assert "Operating point: none" in text
    assert not re.search(r"\binf\b", text)


def test_report_zero_mutating_variants_still_reports_invariance(tmp_path):
    text, _ = _report(tmp_path, {"r0": {"mut": "text_unchanged", "pres": (5, 5)}})
    assert "**Invariance rate**: 100.0%" in text
    assert "recall is undefined" in text
    assert "misses too many" not in text


def test_report_zero_preserving_variants(tmp_path):
    text, _ = _report(tmp_path, {"r0": {"mut": (5, 1), "pres": "text_unchanged"}})
    assert "**Invariance rate**: n/a" in text
    assert not re.search(r"\bnan\b", text.lower())
    assert "achieved recall = 1.00" in text


def test_report_nothing_flagged_threshold_is_not_printed_as_inf(tmp_path):
    # The mutating variant's score went UP -> no signal -> nothing can be flagged.
    text, res = _report(tmp_path, {"r0": {"mut": (5, 8), "pres": (5, 5)}})
    assert res.metrics.regression.threshold is None
    assert not re.search(r"\binf\b", text)
    assert "none (nothing flagged)" in text
    assert "TP = 0, FP = 0, FN = 1" in text


def test_report_lists_skipped_variants_with_reasons_and_counts(tmp_path):
    perts = (("paraphrase", "preserve", None, None), ("dropped_clause", "mutate", "facts", "down"))
    text, res = _report(tmp_path, {
        "a": {"dropped_clause": "identity_fallback: single_sentence", "paraphrase": "text_unchanged"},
        "b": {"dropped_clause": "identity_fallback: single_sentence", "paraphrase": (5, 5)},
        "c": {"dropped_clause": (5, 2), "paraphrase": (5, 5)},
    }, perturbations=perts)
    assert "Skipped no-op variants: 3" in text
    assert "| `dropped_clause` | identity_fallback: single_sentence | 2 |" in text
    assert "| `paraphrase` | text_unchanged | 1 |" in text


def test_report_without_skipped_says_so(tmp_path):
    text, _ = _report(tmp_path, {"r0": {"mut": (5, 2), "pres": (5, 5)}})
    assert "_No variants were skipped._" in text


def test_report_is_written_as_utf8(tmp_path):
    _report(tmp_path, {"r0": {"mut": (5, 2), "pres": (5, 5)}})
    raw = (tmp_path / "r.md").read_bytes()
    assert "σ".encode("utf-8") in raw and "ε".encode("utf-8") in raw


def test_drift_is_the_recorded_mean_absolute_delta(tmp_path):
    text, res = _report(tmp_path, {
        "r0": {"mut": (5, 2), "pres": (5, 5)},
        "r1": {"mut": (5, 6), "pres": (5, 5)},
    })
    mut = next(p for p in res.perturbations if p.name == "mut")
    assert mut.drift["facts"] == pytest.approx((3 + 1) / 2) and mut.drift["depth"] == 0.0
    assert "| `mut` | 0.00 | 0.00 | 2.00 | 0.00 |" in text


def test_a_failed_run_has_no_report(tmp_path):
    from tests.results_helpers import run_pipeline
    from evalharness.results import build_results

    failed = build_results(**run_pipeline(seed=2, n=3, fail_variant=("gs2-federalism-01", "paraphrase")))
    assert failed.status == "failed"
    with pytest.raises(ValueError, match="Only a completed run"):
        render_markdown(failed)
    with pytest.raises(ValueError):
        emit_markdown(tmp_path / "never.md", failed)
    assert not (tmp_path / "never.md").exists()
