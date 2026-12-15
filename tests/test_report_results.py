"""Step 5c: the Markdown report is a rendering of ``RunResults`` and nothing else."""
import ast
import copy
import json
import re
from pathlib import Path

import pytest
from markdown_it import MarkdownIt
from typer.testing import CliRunner

from evalharness import cli, report
from evalharness.report import emit_markdown, render_markdown
from evalharness.results import ExecutionInfo, RunResults, build_results
from evalharness.results_io import RESULTS_FILENAME
from tests.results_helpers import EXECUTION, MUTATING, PRESERVING, run_pipeline, synthetic_results
from tests.test_cli_results import DIRECTORY_ANSWERS, make_dataset

runner = CliRunner()
GOLDEN = Path(__file__).parent / "golden"
GENERATED = re.compile(r"^Generated: .*$", re.MULTILINE)
VERSIONS = re.compile(r"^(- \*\*Versions\*\*: ).*$", re.MULTILINE)


def half_up(value, places):
    """Independent of the renderer: the recorded decimal, rounded half up."""
    from decimal import ROUND_HALF_UP, Decimal
    return str(Decimal(str(value)).quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP))


def mask(md):
    return VERSIONS.sub(r"\1<masked>", GENERATED.sub("Generated: <masked>", md))


@pytest.fixture(scope="module")
def completed():
    return build_results(**run_pipeline(seed=7, n=6))


def cli_run(tmp_path, *args, answers=None):
    out, cal = tmp_path / "out", tmp_path / "cal.json"
    cmd = ["run", "--report", str(out), "--calibration-path", str(cal), *args]
    cmd += ["--answers", str(answers)] if answers else ["--demo"]
    result = runner.invoke(cli.app, cmd)
    assert result.exit_code == 0, result.output
    return out


# --- the report is a function of the record -------------------------------------------------

def test_cli_report_is_exactly_the_rendering_of_results_json(tmp_path):
    out = cli_run(tmp_path, "--seed", "7", "--k-runs", "2")
    saved = RunResults.from_json((out / RESULTS_FILENAME).read_text(encoding="utf-8"))
    assert (out / "reliability_report.md").read_text(encoding="utf-8") == render_markdown(saved)


def test_rendering_is_deterministic_and_survives_a_json_round_trip(completed):
    first = render_markdown(completed)
    assert render_markdown(completed) == first
    assert render_markdown(RunResults.from_json(completed.to_json())) == first


def test_the_report_needs_nothing_but_the_record(completed, monkeypatch):
    """No metric function, calibration, answer or evaluator is reachable from the renderer."""
    from evalharness import metrics, results as results_module

    def boom(*a, **k):
        raise AssertionError("the renderer recalculated something")

    for module in (metrics, results_module):
        for name in ("invariance_rate", "regression_precision_at_recall", "per_criterion_drift",
                     "regression_signal", "noop_reason"):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, boom)
    loaded = RunResults.from_json(completed.to_json())  # only a file's worth of information
    assert render_markdown(loaded) == render_markdown(completed)


def test_report_module_imports_only_what_a_renderer_needs():
    tree = ast.parse(Path(report.__file__).read_text(encoding="utf-8"))
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    imported |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not {m for m in imported if m.startswith("evalharness") and m != "evalharness.results"}
    assert not any(isinstance(n, ast.Name) and n.id in {"statistics", "sum"} for n in ast.walk(tree))


def test_the_rendered_numbers_are_the_recorded_numbers(completed):
    md = render_markdown(completed)
    m, s = completed.metrics, completed.summary
    inv, reg = m.invariance, m.regression
    assert f"({inv.within_tolerance}/{inv.total} semantic-preserving" in md
    assert f"TP = {reg.true_positives}, FP = {reg.false_positives}, FN = {reg.false_negatives}" in md
    assert f"- Meaning-preserving variants scored: {s.preserving_scored}" in md
    assert f"- Meaning-changing variants scored: {s.mutating_scored}" in md
    assert f"- Skipped no-op variants: {s.skipped}" in md
    for c, floor in completed.calibration.noise_floor.items():
        assert f"| {c} | {half_up(floor.sigma, 3)} | {half_up(floor.epsilon, 3)} |" in md
    for p in completed.perturbations:
        rate = (p.invariance or p.flag_rate).rate
        assert f"- `{p.name}`: {rate:.1%}" in md
        assert f"| `{p.name}` | " + " | ".join(half_up(p.drift[c], 2) for c in p.drift) + " |" in md


def test_a_changed_record_is_not_rendered(completed):
    forged = completed.model_copy(update={"summary": completed.summary.model_copy(update={"scored": 999})})
    with pytest.raises(ValueError, match="checksum"):
        render_markdown(forged)


# --- provenance -------------------------------------------------------------------------------------

def execution(source="computed", calls=None):
    return ExecutionInfo(generated_at="2026-12-14T09:30:00+00:00", duration_seconds=1.0,
                         calibration_source=source,
                         evaluator_calls=calls or {"calibration": 9, "reference_scoring": 3, "variant_scoring": 10})


def test_provenance_shows_the_experiment_configuration(completed):
    md = render_markdown(completed)
    exp = completed.experiment
    assert f"- **Evaluator**: `{exp.evaluator_name}`" in md
    for key, value in exp.evaluator_identity.items():
        assert f"  - `{key}`: `{value}`" in md
    assert f"N = {exp.n_reference_answers} reference answers; fingerprint `{exp.dataset_fingerprint}`" in md
    assert f"K = {exp.k_runs_per_answer} runs per answer over N = {exp.n_reference_answers} answers" in md
    assert f"**Random seed**: {completed.run.seed.value} (set with `--seed`)" in md
    assert f"- **Versions**: harness `{exp.harness_version}`, Python `{exp.python_version}`" in md
    assert f"`{completed.content_sha256}`" in md
    for name, description in completed.rubric.criteria.items():
        assert f"  - `{name}`: {description}" in md
    for p in completed.perturbations:
        assert f"  - `{p.name}`: " in md
    assert "bundled demo answers" in md and "path not recorded" not in md


def test_calibration_source_is_computed_or_loaded():
    base = run_pipeline(seed=7, n=3)
    computed = render_markdown(build_results(**{**base, "execution": execution("computed")}))
    loaded = render_markdown(build_results(**{**base, "execution": execution("loaded", {
        "calibration": 0, "reference_scoring": 3, "variant_scoring": 10})}))
    assert "computed in this run" in computed and "loaded from an earlier calibration file" not in computed
    assert "loaded from an earlier calibration file" in loaded and "computed in this run" not in loaded
    assert "calibration 9, reference scoring 3, variant scoring 10" in computed
    assert "calibration 0 (loaded, none made), reference scoring 3, variant scoring 10" in loaded


def test_seed_source_and_dataset_source_are_reported():
    base = run_pipeline(seed=7, n=3)
    generated = render_markdown(build_results(**{**base, "seed_explicit": False, "dataset_source": "directory"}))
    assert "generated for this run; pass it as `--seed` to reproduce" in generated
    assert "answers directory (path not recorded)" in generated


def test_cli_call_counts_in_the_report_are_the_measured_ones(tmp_path):
    out = cli_run(tmp_path, "--seed", "7", "--k-runs", "2")
    res = RunResults.from_json((out / RESULTS_FILENAME).read_text(encoding="utf-8"))
    calls = res.execution.evaluator_calls
    md = (out / "reliability_report.md").read_text(encoding="utf-8")
    assert (f"calibration {calls['calibration']}, reference scoring {calls['reference_scoring']}, "
            f"variant scoring {calls['variant_scoring']}") in md
    assert calls == {"calibration": 24, "reference_scoring": 12, "variant_scoring": 48}
    again = runner.invoke(cli.app, ["run", "--demo", "--report", str(out), "--calibration-path",
                                    str(tmp_path / "cal.json"), "--seed", "7", "--k-runs", "2"])
    assert again.exit_code == 0
    md = (out / "reliability_report.md").read_text(encoding="utf-8")
    assert "calibration 0 (loaded, none made), reference scoring 12, variant scoring 48" in md
    assert "loaded from an earlier calibration file" in md


def test_all_zero_noise_floor_gets_its_note():
    base = run_pipeline(seed=7, n=3)
    zero = base["calibration"].model_copy(update={
        "sigma_per_criterion": {c: 0.0 for c in base["calibration"].sigma_per_criterion},
        "epsilon_per_criterion": {c: 0.0 for c in base["calibration"].epsilon_per_criterion}})
    from evalharness.metrics import invariance_rate
    pres = [r for r in base["results"] if r.perturbed.expected_effect.value == "preserve"]
    res = build_results(**{**base, "calibration": zero, "invariance": invariance_rate(pres, zero)})
    assert "all_epsilon_zero" in res.warnings
    assert "> **Note:** Calibration measured no noise at all" in render_markdown(res)
    assert "> **Note:**" not in render_markdown(build_results(**base))


def test_the_explanation_does_not_overclaim(completed):
    md = render_markdown(completed)
    assert "is not proof that its grades are correct" in md
    assert "consistently wrong" in md


# --- skipped variants -----------------------------------------------------------------------------------

def test_skipped_variants_are_represented_from_the_record():
    res = synthetic_results({
        "a": {"mut": "identity_fallback: single_sentence", "pres": "text_unchanged"},
        "b": {"mut": "identity_fallback: single_sentence", "pres": (5, 5)},
        "c": {"mut": (5, 2), "pres": (5, 5)},
    })
    md = render_markdown(res)
    recorded = [(i.perturbation, i.skip_reason) for i in res.items if i.status == "skipped"]
    assert len(recorded) == res.summary.skipped == 3
    assert "- Skipped no-op variants: 3" in md
    assert "| `mut` | identity_fallback: single_sentence | 2 |" in md
    assert "| `pres` | text_unchanged | 1 |" in md
    # skipped variants are in no rate: only b and c's preserving variants count
    assert res.metrics.invariance.total == 2 and "(2/2 semantic-preserving" in md


# --- unsafe values cannot inject Markdown or HTML --------------------------------------------------------

HOSTILE = "ev`\n# Injected heading\n<script>alert(1)</script>|[x](http://evil.example)![i](http://evil.example/i.png)<b>"


def with_experiment(res, **update):
    """A record whose experiment holds values validation would refuse: what a hostile or
    hand-edited object could carry. The checksum is recomputed so rendering accepts it."""
    changed = res.model_copy(update={"experiment": res.experiment.model_copy(update=update)})
    return changed.model_copy(update={"content_sha256": changed.compute_content_sha256()})


def assert_inert(md):
    html = MarkdownIt("commonmark").enable("table").render(md)
    assert "<script" not in html and "<b>" not in html and "<img" not in html
    assert "<a " not in html and "<a>" not in html  # no link or image anywhere
    assert html.count("<h1>") == 1  # only the title
    headings = re.sub(r"<code>.*?</code>", "", "".join(re.findall(r"<h[1-6]>.*?</h[1-6]>", html, flags=re.S)), flags=re.S)
    assert "Injected heading" not in headings  # only ever inside a code span
    assert not re.search(r"(?m)^# Injected", md)


def test_hostile_evaluator_name_and_identity_are_inert(completed):
    res = with_experiment(completed, evaluator_name=HOSTILE,
                          evaluator_identity={HOSTILE: HOSTILE, "plain": "`` ` ``"})
    md = render_markdown(res)
    assert_inert(md)
    # the hostile values add no lines of their own: only the identity lines change in number
    assert len(md.splitlines()) == len(render_markdown(completed).splitlines()) - len(
        completed.experiment.evaluator_identity) + 2


def test_hostile_ids_perturbation_names_rubric_and_skip_reasons_are_inert():
    res = synthetic_results(
        {HOSTILE: {HOSTILE + "p": (5, 2), HOSTILE + "q": "text_unchanged"}},
        perturbations=((HOSTILE + "p", "mutate", "facts", "down"), (HOSTILE + "q", "preserve", None, None)))
    # ids and names are unvalidated by the renderer's own inputs here, so this is the worst case
    res = res.model_copy(update={"rubric": res.rubric.model_copy(update={
        "criteria": {**res.rubric.criteria, "facts": HOSTILE}})})
    res = res.model_copy(update={"content_sha256": res.compute_content_sha256()})
    assert_inert(render_markdown(res))


def test_table_cells_cannot_break_out(completed):
    res = with_experiment(completed, evaluator_name="a|b\n| x | y |")
    md = render_markdown(res)
    assert "\n| x | y |" not in md


@pytest.mark.parametrize("value,expected", [
    ("plain_name", "plain_name"), ("_lead", "\\_lead"), ("trail_", "trail\\_"),
    ("a&b", "a&amp;b"), ("<i>", "&lt;i&gt;"), ("*x*", "\\*x\\*"), ("a\nb", "a b"),
])
def test_prose_escaping(value, expected):
    assert report._text(value) == expected


@pytest.mark.parametrize("value", ["plain", "with`tick", "``", "`", "a|b", "line\nbreak"])
def test_code_spans_round_trip_through_a_real_parser(value):
    html = MarkdownIt("commonmark").render(f"x {report._code(value)} y")
    inner = re.search(r"<code>(.*)</code>", html, flags=re.S).group(1)
    import html as html_lib
    expected = " ".join(value.replace("|", "\\|").split()) if "\n" in value else value.replace("|", "\\|")
    assert html_lib.unescape(inner).strip() == expected.strip()


# --- failed runs --------------------------------------------------------------------------------------------

def test_failed_results_are_never_rendered_as_an_experiment():
    failed = build_results(**run_pipeline(seed=2, n=3, fail_variant=("gs2-federalism-01", "paraphrase")))
    assert failed.status == "failed" and failed.metrics is None
    with pytest.raises(ValueError) as info:
        render_markdown(failed)
    assert "Only a completed run" in str(info.value)
    assert "gs2-federalism" not in str(info.value)


def test_a_failed_cli_run_writes_no_report_and_keeps_an_earlier_one(tmp_path, monkeypatch):
    out = cli_run(tmp_path, "--seed", "7", "--k-runs", "2")
    before = (out / "reliability_report.md").read_bytes()
    from evalharness.evaluators.fixture import FixtureEvaluator
    calls = {"n": 0}
    real = FixtureEvaluator.evaluate

    def flaky(self, answer):
        calls["n"] += 1
        if calls["n"] == 5:
            raise ConnectionError("down")
        return real(self, answer)

    monkeypatch.setattr(FixtureEvaluator, "evaluate", flaky)
    result = runner.invoke(cli.app, ["run", "--demo", "--report", str(out), "--calibration-path",
                                     str(tmp_path / "cal.json"), "--seed", "7", "--k-runs", "2"])
    assert result.exit_code == 1
    assert (out / "reliability_report.md").read_bytes() == before  # not touched, not replaced by a failure
    fresh = tmp_path / "fresh"
    calls["n"] = 0
    result = runner.invoke(cli.app, ["run", "--demo", "--report", str(fresh), "--calibration-path",
                                     str(tmp_path / "cal.json"), "--seed", "7", "--k-runs", "2"])
    assert result.exit_code == 1 and not (fresh / "reliability_report.md").exists()
    assert json.loads((fresh / RESULTS_FILENAME).read_text(encoding="utf-8"))["status"] == "failed"


# --- golden reports --------------------------------------------------------------------------------------------

def test_golden_report_demo(tmp_path):
    out = cli_run(tmp_path, "--seed", "7", "--k-runs", "2")
    got = mask((out / "reliability_report.md").read_text(encoding="utf-8"))
    assert got == (GOLDEN / "report_5c_demo_seed7_k2.md").read_text(encoding="utf-8")


def test_golden_report_directory(tmp_path):
    out = cli_run(tmp_path, "--seed", "11", "--k-runs", "2", answers=make_dataset(tmp_path))
    got = mask((out / "reliability_report.md").read_text(encoding="utf-8"))
    assert got == (GOLDEN / "report_5c_dir_seed11_k2.md").read_text(encoding="utf-8")
    assert "secret-dataset-dir" not in got and str(tmp_path) not in got


def test_the_report_is_rendered_from_the_very_record_that_was_saved(tmp_path, monkeypatch):
    saved, rendered = [], []
    real_save, real_emit = cli.save_results, cli.emit_markdown
    monkeypatch.setattr(cli, "save_results", lambda r, p: (saved.append(r), real_save(r, p))[1])
    monkeypatch.setattr(cli, "emit_markdown", lambda p, r: (rendered.append(r), real_emit(p, r))[1])
    cli_run(tmp_path, "--seed", "7", "--k-runs", "2")
    assert len(saved) == len(rendered) == 1 and rendered[0] is saved[0]


# --- decimal half-up formatting of fixed-point values -----------------------------------------

@pytest.mark.parametrize("value,places,expected", [
    (0.245, 2, "0.25"), (1.595, 2, "1.60"), (0.285, 2, "0.29"),          # decimal ties go up
    (0.2449999, 2, "0.24"), (0.2450001, 2, "0.25"),                       # ... and only ties
    (0.0, 2, "0.00"), (5, 2, "5.00"), (10.0, 2, "10.00"),
    (0.3, 3, "0.300"), (0.8795, 3, "0.880"), (0.1005, 3, "0.101"),
    (-0.245, 2, "-0.25"), (-0.001, 2, "-0.00"), (-0.0, 2, "-0.00"),       # negative zero as Python shows it
])
def test_fixed_rounds_the_recorded_decimal_half_up(value, places, expected):
    assert report._fixed(value, places) == expected


@pytest.mark.parametrize("value,expected", [
    (0.245, "+0.25"), (0.0, "+0.00"), (-0.245, "-0.25"), (-0.004, "-0.00"), (1.0, "+1.00"), (-1.595, "-1.60"),
])
def test_signed_deltas_keep_an_explicit_sign(value, expected):
    assert report._fixed(value, 2, signed=True) == expected


@pytest.mark.parametrize("value", [0.1234, 3.14159, 7.5, -2.71828, 0.0, 9.99, -0.004, 5.125])
def test_fixed_agrees_with_python_formatting_away_from_ties(value):
    expected = f"{value:.2f}"
    if value == 5.125:  # an exact binary tie: Python rounds it half-even, the report half-up
        assert (expected, report._fixed(value, 2)) == ("5.12", "5.13")
    else:
        assert report._fixed(value, 2) == expected


def test_a_tie_cell_in_a_rendered_report():
    res = synthetic_results({
        "r0": {"mut": (5, 2), "pres": (5, 5)}, "r1": {"mut": (5, 2.49), "pres": (5, 5)},
    })
    # facts drift for 'mut' = mean(3, 2.51) = 2.755 exactly: Python's "%.2f" gives 2.75
    assert "| `mut` | 0.00 | 0.00 | 2.76 | 0.00 |" in render_markdown(res)


def test_percentages_are_formatted_as_before():
    assert report.format_percent(0.0625) == "6.2%"   # Python's rule, deliberately unchanged
    assert report.format_percent(0.125) == "12.5%"


# --- a stale report after a failed run -------------------------------------------------------

STALE = "Existing reliability_report.md is from an earlier run and was not updated; see results.json (status: failed)."


def fail_at(monkeypatch, n):
    from evalharness.evaluators.fixture import FixtureEvaluator
    calls = {"n": 0}
    real = FixtureEvaluator.evaluate

    def flaky(self, answer):
        calls["n"] += 1
        if calls["n"] == n:
            raise ConnectionError("down")
        return real(self, answer)

    monkeypatch.setattr(FixtureEvaluator, "evaluate", flaky)
    return calls


def failed_run(tmp_path, out):
    return runner.invoke(cli.app, ["run", "--demo", "--report", str(out), "--calibration-path",
                                   str(tmp_path / "cal.json"), "--seed", "7", "--k-runs", "2"])


def squash(result):
    return " ".join(result.output.split())


def test_stale_report_is_flagged_when_failed_results_are_saved(tmp_path, monkeypatch):
    cli_run(tmp_path, "--seed", "7", "--k-runs", "2")  # makes the calibration
    out = tmp_path / "out2"
    out.mkdir()
    (out / "reliability_report.md").write_text("old report", encoding="utf-8")
    fail_at(monkeypatch, 5)
    result = failed_run(tmp_path, out)
    assert result.exit_code == 1
    assert "status: failed" in squash(result) and STALE in squash(result)
    assert (out / "reliability_report.md").read_text(encoding="utf-8") == "old report"  # untouched
    assert json.loads((out / RESULTS_FILENAME).read_text(encoding="utf-8"))["status"] == "failed"
    assert sorted(p.name for p in out.iterdir()) == ["reliability_report.md", "results.json"]


def test_no_stale_warning_without_an_earlier_report(tmp_path, monkeypatch):
    cli_run(tmp_path, "--seed", "7", "--k-runs", "2")
    fail_at(monkeypatch, 5)
    result = failed_run(tmp_path, tmp_path / "fresh")
    assert result.exit_code == 1 and "Partial results written" in squash(result)
    assert "Existing reliability_report.md" not in squash(result)


def test_no_stale_warning_when_a_completed_result_was_preserved(tmp_path, monkeypatch):
    out = cli_run(tmp_path, "--seed", "7", "--k-runs", "2")  # completed results + report
    before = {n: (out / n).read_bytes() for n in ("results.json", "reliability_report.md")}
    fail_at(monkeypatch, 5)
    result = failed_run(tmp_path, out)
    assert result.exit_code == 1
    assert "Previous completed results kept; partial results not saved." in squash(result)
    assert "Existing reliability_report.md" not in squash(result)
    assert {n: (out / n).read_bytes() for n in before} == before


def test_no_stale_warning_when_the_failed_results_could_not_be_saved(tmp_path, monkeypatch):
    from evalharness import results_io
    cli_run(tmp_path, "--seed", "7", "--k-runs", "2")
    out = tmp_path / "out3"
    out.mkdir()
    (out / "reliability_report.md").write_text("old report", encoding="utf-8")
    fail_at(monkeypatch, 5)
    monkeypatch.setattr(results_io, "_create_exclusive", lambda *a, **k: (_ for _ in ()).throw(OSError(28, "full")))
    result = failed_run(tmp_path, out)
    assert result.exit_code == 1 and "Partial results were not saved (OSError)" in squash(result)
    assert "Existing reliability_report.md" not in squash(result)
    assert (out / "reliability_report.md").read_text(encoding="utf-8") == "old report"
    assert not (out / RESULTS_FILENAME).exists()


def test_noise_floor_cells_round_half_up_too():
    res = synthetic_results({"r0": {"mut": (5, 2), "pres": (5, 5)}}, eps=0.0045)
    assert f"{0.0045:.3f}" == "0.004"  # Python's answer for the same recorded number
    assert "| facts | 0.001 | 0.005 |" in render_markdown(res)
