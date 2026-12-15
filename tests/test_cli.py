"""CLI behaviour. Uses the fixture evaluator; only deterministic facts are asserted
(the fixture evaluator's noise and the CLI's hash-derived seeds vary run to run)."""
import re

import pytest
from typer.testing import CliRunner

from evalharness.cli import app

runner = CliRunner()

RICH = (
    "The Constitution is important because it defines rights. "
    "However, judicial review provides many checks. "
    "Moreover, the 42nd Amendment in 1976 altered its balance significantly. "
    "For example, 25 fundamental duties were introduced."
)
DEGENERATE = "Democracy is a form of government."  # one sentence, no number, no synonym


def _answers_dir(tmp_path, **files):
    d = tmp_path / "answers"
    d.mkdir()
    for stem, text in files.items():
        (d / f"{stem}.txt").write_text(text, encoding="utf-8")
    return d


def _run(tmp_path, answers_dir, *extra):
    report_dir = tmp_path / "out"
    result = runner.invoke(app, [
        "run", "--answers", str(answers_dir), "--report", str(report_dir),
        "--calibration-path", str(tmp_path / "cal.json"), "--k-runs", "2", *extra,
    ])
    return result, report_dir / "reliability_report.md"


def test_noop_variants_are_skipped_and_reported(tmp_path):
    d = _answers_dir(tmp_path, rich=RICH, degenerate=DEGENERATE)
    result, report = _run(tmp_path, d)
    assert result.exit_code == 0, result.output
    text = report.read_text(encoding="utf-8")
    assert "## Skipped variants" in text
    # Deterministic skips for the degenerate answer:
    assert re.search(r"\| `dropped_clause` \| identity_fallback: single_sentence \| 1 \|", text)
    assert re.search(r"\| `injected_false_fact` \| identity_fallback: no_numeric_fact_found \| 1 \|", text)
    assert re.search(r"\| `paraphrase` \| text_unchanged \| 1 \|", text)
    # The rich answer's mutating variants were scored, so they never appear as skipped.
    assert text.count("identity_fallback: single_sentence") == 1
    assert "Skipped" in result.output and "no-op" in result.output


def test_noop_variants_are_not_counted_as_missed_regressions(tmp_path):
    # Only the degenerate answer: every MUTATE variant is a no-op, so there is
    # nothing to measure. It must not be reported as "0% recall, evaluator misses".
    d = _answers_dir(tmp_path, degenerate=DEGENERATE)
    result, report = _run(tmp_path, d)
    assert result.exit_code == 0, result.output
    text = report.read_text(encoding="utf-8")
    assert "Evaluator MISSED regression" not in text


# --- Day 3: input validation and clean errors -----------------------------------------


def _invoke(*args):
    return runner.invoke(app, list(args))


@pytest.mark.parametrize("args", [
    ["calibrate", "--demo", "--n-answers", "0"],
    ["calibrate", "--demo", "--n-answers", "-1"],   # used to silently drop the last answer
    ["calibrate", "--demo", "--k-runs", "1"],
    ["calibrate", "--demo", "--k-runs", "0"],
    ["run", "--demo", "--k-runs", "1"],
])
def test_invalid_numeric_options_are_usage_errors(tmp_path, args):
    result = _invoke(*args, *(["--out", str(tmp_path / "c.json")] if args[0] == "calibrate" else []))
    assert result.exit_code == 2
    assert "Traceback" not in result.output
    assert not (tmp_path / "c.json").exists()


def test_calibrate_demo_works_and_saves(tmp_path):
    out = tmp_path / "cal.json"
    result = _invoke("calibrate", "--demo", "--n-answers", "3", "--k-runs", "2", "--out", str(out))
    assert result.exit_code == 0, result.output
    assert out.exists()


def test_corrupt_calibration_file_is_a_clean_error(tmp_path):
    bad = tmp_path / "cal.json"
    bad.write_text('{"evaluator_name": "fixture"', encoding="utf-8")
    result = _invoke("run", "--demo", "--calibration-path", str(bad), "--report", str(tmp_path / "o"))
    assert result.exit_code == 1
    assert "Invalid calibration file" in result.output
    assert "Traceback" not in result.output


def test_semantically_invalid_calibration_file_is_a_clean_error(tmp_path):
    bad = tmp_path / "cal.json"
    bad.write_text(
        '{"evaluator_name":"fixture","n_reference_answers":0,"k_runs_per_answer":5,'
        '"sigma_per_criterion":{},"epsilon_per_criterion":{}}', encoding="utf-8")
    result = _invoke("run", "--demo", "--calibration-path", str(bad), "--report", str(tmp_path / "o"))
    assert result.exit_code == 1 and "Invalid calibration file" in result.output


def test_empty_answers_directory_is_a_clean_error(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    result, _ = _run(tmp_path, empty)
    assert result.exit_code == 1
    assert "No .txt files found" in result.output
    assert "Traceback" not in result.output


def test_missing_answers_directory_is_a_clean_error(tmp_path):
    result, _ = _run(tmp_path, tmp_path / "nope")
    assert result.exit_code == 1 and "not found" in result.output


def test_blank_answer_file_is_a_clean_error(tmp_path):
    d = _answers_dir(tmp_path, blank="   \n")
    result, _ = _run(tmp_path, d)
    assert result.exit_code == 1
    assert "blank.txt" in result.output and "empty" in result.output


def test_non_utf8_answer_file_is_a_clean_error(tmp_path):
    d = _answers_dir(tmp_path)
    (d / "bad.txt").write_bytes(b"\xff\xfe\x00bad")
    result, _ = _run(tmp_path, d)
    assert result.exit_code == 1 and "not valid UTF-8" in result.output


def test_unknown_evaluator_is_a_clean_error(tmp_path):
    d = _answers_dir(tmp_path, rich=RICH)
    result, _ = _run(tmp_path, d, "--evaluator", "nope")
    assert result.exit_code == 1
    assert "Unknown evaluator: nope" in result.output
    assert "Traceback" not in result.output


def test_live_evaluator_without_key_is_a_clean_error(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    d = _answers_dir(tmp_path, rich=RICH)
    result, _ = _run(tmp_path, d, "--evaluator", "superkalam")
    assert result.exit_code == 1 and "ANTHROPIC_API_KEY" in result.output


def test_malformed_evaluator_output_is_reported_with_answer_and_context(tmp_path, monkeypatch):
    """A custom evaluator dropping a criterion must fail cleanly and say where."""
    from evalharness import cli
    from evalharness.types import EvalResult

    class Broken:
        name = "broken"

        def evaluate(self, answer):
            from evalharness.evaluators.fixture import FixtureEvaluator
            full = FixtureEvaluator().evaluate(answer)
            return EvalResult(answer_id=answer.id, scores=full.scores[:3])

    monkeypatch.setattr(cli, "get_evaluator", lambda name, seed=None: Broken())
    d = _answers_dir(tmp_path, rich=RICH)
    result, _ = _run(tmp_path, d)
    assert result.exit_code == 1
    # Where it failed is named; what the evaluator returned (and its message) is not.
    assert "calibration failed (invalid_evaluator_output: InvalidEvaluatorOutput)" in " ".join(result.output.split())
    assert "reference 'rich'" in result.output
    assert "Missing criteria" not in result.output
    assert "Traceback" not in result.output


def test_evaluator_failure_while_scoring_variants_names_the_perturbation(tmp_path, monkeypatch):
    from evalharness import cli
    from evalharness.evaluators.fixture import FixtureEvaluator

    class FailsOnVariants(FixtureEvaluator):
        def evaluate(self, answer):
            if "::" in answer.id:
                raise TimeoutError("api timeout")
            return super().evaluate(answer)

    monkeypatch.setattr(cli, "get_evaluator", lambda name, seed=None: FailsOnVariants())
    d = _answers_dir(tmp_path, rich=RICH)
    result, _ = _run(tmp_path, d)
    assert result.exit_code == 1
    out = " ".join(result.output.split())
    assert "Experiment failed during variant_scoring (evaluator_raised: TimeoutError)" in out
    assert "reference 'rich', perturbation '" in out
    assert "api timeout" not in out


def test_cli_summary_shows_counts_and_tp_fp_fn(tmp_path):
    d = _answers_dir(tmp_path, rich=RICH, other=RICH.replace("1976", "1975"))
    result, report = _run(tmp_path, d)
    assert result.exit_code == 0, result.output
    assert "Variants scored:" in result.output
    assert re.search(r"TP=\d+\s+FP=\d+\s+FN=\d+", result.output)


def test_report_written_is_utf8(tmp_path):
    d = _answers_dir(tmp_path, rich=RICH)
    _, report = _run(tmp_path, d)
    assert "σ" in report.read_bytes().decode("utf-8")
