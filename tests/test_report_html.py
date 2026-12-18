"""Step 5d: the HTML report is a rendering of ``RunResults`` and nothing else."""
import json
import os
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evalharness import cli, report_html
from evalharness.report import _fixed, format_percent
from evalharness.report_html import _e, emit_html, render_html
from evalharness.results import RunResults, build_results
from evalharness.results_io import RESULTS_FILENAME
from tests.results_helpers import run_pipeline, synthetic_results
from tests.test_cli_results import make_dataset
from tests.test_report_results import half_up

runner = CliRunner()
GOLDEN = Path(__file__).parent / "golden"
HTML_NAME = "reliability_report.html"

FORBIDDEN_TAGS = {"script", "iframe", "object", "embed", "img", "a", "link", "form", "input", "button",
                  "base", "video", "audio", "source", "frame", "meta_refresh"}
FORBIDDEN_ATTRS = {"href", "src", "srcset", "action", "formaction", "data", "xlink:href"}
SECTION_IDS = {"overview", "perturbations", "criteria", "failures", "provenance"}  # the only ids, all static
ALLOWED_ATTRS = {"lang", "charset", "name", "content", "http-equiv", "id", "class", "role", "aria-label", "style",
                 "viewbox", "cx", "cy", "r", "x", "y", "x1", "y1", "x2", "y2", "points", "text-anchor", "transform"}
STYLE_VALUE = re.compile(r"^(width:[0-9.]+%|background:hsl\([0-9 .%]+\))$")


class Page(HTMLParser):
    """Collects what a browser would act on: tags, attributes, text."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tags, self.attrs, self.text, self.styles = [], [], [], 0

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attrs.extend((tag, k, v) for k, v in attrs)
        self.styles += tag == "style"

    handle_startendtag = handle_starttag

    def handle_data(self, data):
        self.text.append(data)


def parse(doc):
    page = Page()
    page.feed(doc)
    page.close()
    return page


def assert_safe(doc):
    """Nothing in ``doc`` can run code, load a resource or follow a link."""
    page = parse(doc)
    assert not FORBIDDEN_TAGS & set(page.tags), FORBIDDEN_TAGS & set(page.tags)
    assert page.styles == 1  # exactly the built-in stylesheet
    for tag, name, value in page.attrs:
        assert not name.startswith("on"), (tag, name)
        assert name not in FORBIDDEN_ATTRS, (tag, name)
        assert name in ALLOWED_ATTRS, (tag, name)  # injected text never creates an attribute of its own
        if name == "id":
            assert tag == "section" and value in SECTION_IDS, value
        if name == "style":
            assert STYLE_VALUE.match(value), value
    return page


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


# --- pure rendering ----------------------------------------------------------------------------

def test_rendering_is_deterministic_and_survives_a_json_round_trip(completed):
    first = render_html(completed)
    assert render_html(completed) == first
    assert render_html(RunResults.from_json(completed.to_json())) == first


def test_the_document_is_self_contained_and_scriptless(completed):
    doc = render_html(completed)
    page = assert_safe(doc)
    assert doc.startswith("<!DOCTYPE html>") and '<html lang="en">' in doc
    assert "<script" not in doc.lower() and "javascript:" not in doc.lower()
    assert not re.search(r"https?:|//[a-z]|url\(|@import|<link|src=|href=|srcset", doc)
    csp = next(v for t, k, v in page.attrs if t == "meta" and k == "content" and "default-src" in v)
    assert "default-src 'none'" in csp and "script" not in csp.replace("default-src", "")
    assert 'name="viewport"' in doc and "<title>EvalHarness report — fixture</title>" in doc


def test_the_page_says_consistency_is_not_correctness(completed):
    text = " ".join("".join(parse(render_html(completed)).text).split())
    assert "Consistency is not correctness" in text
    assert "not proof that its grades are correct" in text


def test_the_page_has_the_expected_sections(completed):
    doc = render_html(completed)
    for ident in ("overview", "perturbations", "criteria", "failures", "provenance"):
        assert f'<section id="{ident}">' in doc
    assert "<h1>EvalHarness experiment report</h1>" in doc


# --- values: charts show the recorded numbers ---------------------------------------------------------

def texts(doc, cls):
    return re.findall(rf'class="{cls}">(.*?)</', doc, flags=re.S)


def test_key_numbers_are_the_recorded_numbers(completed):
    doc = render_html(completed)
    m, s = completed.metrics, completed.summary
    values = texts(doc, "value")
    assert values[0] == format_percent(m.invariance.rate)
    assert values[1] == format_percent(m.regression.precision)
    assert values[2] == f"{m.regression.achieved_recall:.2f}"
    assert values[3] == str(s.scored)
    assert f"{m.invariance.within_tolerance} of {m.invariance.total} meaning-preserving" in doc


def test_rate_bars_carry_the_recorded_rates_and_widths(completed):
    doc = render_html(completed)
    for p in completed.perturbations:
        rate = p.invariance or p.flag_rate
        label = f"{p.name}: {format_percent(rate.rate)} ({rate.hits}/{rate.total})"
        assert f'aria-label="{label}"' in doc
        width = f"{rate.rate * 100:.2f}".rstrip("0").rstrip(".")
        assert f'style="width:{width}%"' in doc


def test_noise_floor_bars_use_half_up_values(completed):
    doc = render_html(completed)
    for c, f in completed.calibration.noise_floor.items():
        assert f'aria-label="{c} sigma: {half_up(f.sigma, 3)}"' in doc
        assert f'aria-label="{c} epsilon: {half_up(f.epsilon, 3)}"' in doc


def test_heatmap_cells_are_the_recorded_drift(completed):
    doc = render_html(completed)
    for p in completed.perturbations:
        row = re.search(rf"<tr><th>{p.name}</th>(.*?)</tr>", doc, flags=re.S).group(1)
        cells = re.findall(r">([0-9.]+)</td>", row)
        assert cells == [half_up(p.drift[c], 2) for c in completed.rubric.criteria]


def test_outcome_bars_count_the_stored_outcomes(completed):
    doc = render_html(completed)
    for p in completed.perturbations:
        items = [i for i in completed.items if i.perturbation == p.name]
        if p.expected_effect == "preserve":
            good = sum(i.outcome.within_tolerance is True for i in items if i.status == "scored")
            bad = sum(i.outcome.within_tolerance is False for i in items if i.status == "scored")
        else:
            good = sum(i.outcome.flagged is True for i in items if i.status == "scored")
            bad = sum(i.outcome.flagged is False for i in items if i.status == "scored")
        skipped = sum(i.status == "skipped" for i in items)
        assert f'aria-label="{p.name}: {good} / {bad} / {skipped} skipped"' in doc


def test_scatter_has_one_mark_per_scored_variant_and_criterion(completed):
    doc = render_html(completed)
    scored = [i for i in completed.items if i.status == "scored"]
    figures = re.findall(r"<figure.*?</figure>", doc, flags=re.S)
    assert len(figures) == len(completed.rubric.criteria)
    for fig, c in zip(figures, completed.rubric.criteria):
        assert len(re.findall(r"<circle |<polygon ", fig)) == len(scored)
        assert f"{len(scored)} scored variants" in fig
    ref = {r.id: r.scores for r in completed.references}
    item = scored[0]
    tip = (f"{item.reference_id} · {item.perturbation}: reference {half_up(ref[item.reference_id]['facts'], 2)} "
           f"→ variant {half_up(item.scores['facts'], 2)}")
    facts_figure = figures[list(completed.rubric.criteria).index("facts")]
    assert f"<title>{tip}</title>" in facts_figure


def test_marks_use_two_shapes_for_the_two_kinds(completed):
    fig = re.findall(r"<figure.*?</figure>", render_html(completed), flags=re.S)[0]
    assert fig.count("<circle ") == completed.summary.preserving_scored
    assert fig.count("<polygon ") == completed.summary.mutating_scored


def test_failure_modes_table_comes_from_the_outcomes(completed):
    doc = render_html(completed)
    flagged_wrong = [i for i in completed.items if i.status == "scored" and (
        (i.expected_effect == "preserve" and i.outcome.within_tolerance is False)
        or (i.expected_effect == "mutate" and i.outcome.flagged is False))]
    rows = re.findall(r'<tr><td>\d</td><td>.*?</td><td class="n">(\d+)</td>', doc)
    assert rows and sum(map(int, rows)) <= len(flagged_wrong)
    assert max(map(int, rows)) >= 1 and list(map(int, rows)) == sorted(map(int, rows), reverse=True)


# --- missing and undefined values -----------------------------------------------------------------------

def test_undefined_rates_have_no_bar_and_are_not_zero():
    res = synthetic_results({"r0": {"mut": "text_unchanged", "pres": (5, 5)}})
    doc = render_html(res)
    assert_safe(doc)
    assert 'aria-label="mut: not defined"' in doc and '<span class="bar-value na">n/a</span>' in doc
    assert not re.search(r"\b(nan|inf)\b", doc.lower())
    values = texts(doc, "value")
    assert values[0] == "100.0%" and values[1] == "n/a" and values[2] == "n/a"
    assert "recall is undefined" in doc
    assert "0%" in doc  # axis ticks only: there is no bar for the undefined rate


def test_a_run_with_nothing_scored_renders_honestly():
    res = synthetic_results({"r0": {"mut": "text_unchanged", "pres": "identity_fallback: single_sentence"}})
    doc = render_html(res)
    assert_safe(doc)
    assert texts(doc, "value")[:3] == ["n/a", "n/a", "n/a"]
    assert "No drift was recorded" in doc
    assert "0 scored variants" in doc
    assert "No failures surfaced above the ε threshold." in doc
    assert "identity_fallback: single_sentence" in doc and "text_unchanged" in doc
    assert not re.search(r"\b(nan|inf)\b", doc.lower())
    assert "bar-fill f-preserve" not in doc and "bar-fill f-mutate" not in doc  # no bar for an undefined rate


def test_nothing_flagged_threshold_is_spelled_out():
    res = synthetic_results({"r0": {"mut": (5, 8), "pres": (5, 5)}})
    assert res.metrics.regression.threshold is None
    assert "none (nothing flagged)" in render_html(res)


def test_unreached_target_recall_is_called_out(completed):
    res = synthetic_results({"r0": {"mut": (5, 2), "pres": (5, 4)}, "r1": {"mut": (5, 5), "pres": (5, 5)}})
    doc = render_html(res)
    assert "did not reach the target recall" in doc and "unachieved" in doc
    assert "did not reach the target recall" not in render_html(
        synthetic_results({"r0": {"mut": (5, 1), "pres": (5, 5)}}))


# --- refusals -----------------------------------------------------------------------------------------------

def test_failed_results_are_refused(tmp_path):
    failed = build_results(**run_pipeline(seed=2, n=3, fail_variant=("gs2-federalism-01", "paraphrase")))
    assert failed.status == "failed"
    with pytest.raises(ValueError, match="Only a completed run has a HTML report"):
        render_html(failed)
    with pytest.raises(ValueError):
        emit_html(tmp_path / HTML_NAME, failed)
    assert not (tmp_path / HTML_NAME).exists() and list(tmp_path.iterdir()) == []


def test_a_changed_record_is_refused(completed, tmp_path):
    forged = completed.model_copy(update={"summary": completed.summary.model_copy(update={"scored": 999})})
    with pytest.raises(ValueError, match="checksum"):
        render_html(forged)
    with pytest.raises(ValueError, match="checksum"):
        emit_html(tmp_path / HTML_NAME, forged)
    assert list(tmp_path.iterdir()) == []


# --- injection resistance -------------------------------------------------------------------------------------

HOSTILE = ('"><script>alert(1)</script><img src=x onerror=alert(2)>\' onmouseover=\'alert(3)\' '
           "style=\"background:url(http://evil.example/x)\" [x](http://evil.example) <svg onload=alert(4)>"
           "‮​ &amp;&lt;b&gt;")


def rewrite(res, **renames):
    """A valid record in which the given ids (references, perturbations, criteria) have
    hostile names. Everything is renamed consistently, then re-validated and re-hashed."""
    def sub(o, old, new):
        if isinstance(o, dict):
            return {sub(k, old, new): sub(v, old, new) for k, v in o.items()}
        if isinstance(o, list):
            return [sub(v, old, new) for v in o]
        if isinstance(o, str):
            return "::".join(new if part == old else part for part in o.split("::"))
        return o

    data = res.model_dump(mode="json")
    for old, new in renames.items():
        data = sub(data, old, new)
    out = RunResults.model_validate(data)
    return out.model_copy(update={"content_sha256": out.compute_content_sha256()})


def with_experiment(res, **update):
    changed = res.model_copy(update={"experiment": res.experiment.model_copy(update=update)})
    return changed.model_copy(update={"content_sha256": changed.compute_content_sha256()})


def assert_inert(doc):
    page = assert_safe(doc)
    assert "<script" not in doc and "<img" not in doc and "<svg onload" not in doc
    assert not re.search(r"[‮​ ]", doc)  # format characters are removed
    return page


def test_hostile_evaluator_name_and_identity_are_inert(completed):
    res = with_experiment(completed, evaluator_name=HOSTILE, evaluator_identity={HOSTILE: HOSTILE})
    doc = render_html(res)
    assert_inert(doc)
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in doc  # shown as text, escaped


def test_hostile_ids_perturbations_and_criteria_are_inert():
    base = synthetic_results({"r0": {"mut": (5, 2), "pres": (5, 5)}, "r1": {"mut": (5, 3), "pres": (5, 4)}})
    res = rewrite(base, mut=HOSTILE + "M", pres=HOSTILE + "P", facts=HOSTILE + "F", r0=HOSTILE + "R")
    doc = render_html(res)
    page = assert_inert(doc)
    assert len(re.findall(r"<figure", doc)) == 4
    assert any(HOSTILE[:12] in "".join(page.text) for _ in [0])  # the names are visible, as text


def test_hostile_rubric_name_and_descriptions_are_inert(completed):
    crit = {c: HOSTILE for c in completed.rubric.criteria}
    res = completed.model_copy(update={"rubric": completed.rubric.model_copy(update={"name": HOSTILE, "criteria": crit})})
    res = res.model_copy(update={"content_sha256": res.compute_content_sha256()})
    assert_inert(render_html(res))


def test_hostile_skip_reasons_and_error_free_text_are_inert():
    res = synthetic_results({"r0": {"mut": "text_unchanged", "pres": (5, 5)}})
    items = [i.model_copy(update={"skip_reason": HOSTILE}) if i.status == "skipped" else i for i in res.items]
    res = res.model_copy(update={"items": items})
    res = res.model_copy(update={"content_sha256": res.compute_content_sha256()})
    assert_inert(render_html(res))


@pytest.mark.parametrize("value,expected", [
    ("plain", "plain"), ("<b>&\"'", "&lt;b&gt;&amp;&quot;&#x27;"), ("a\nb\tc", "a b c"),
    ("a‮b​c﻿d", "abcd"), ("emoji 😀 and é", "emoji 😀 and é"), ("lone\ud800surrogate", "lonesurrogate"),
    ("\x00nul\x07bell", "nul bell"),
])
def test_escaping_unicode_and_markup(value, expected):
    assert _e(value) == expected


def test_unicode_names_are_written_as_utf8(completed, tmp_path):
    res = with_experiment(completed, evaluator_name="σ-judge 😀 \ud800")
    emit_html(tmp_path / HTML_NAME, res)
    raw = (tmp_path / HTML_NAME).read_bytes().decode("utf-8")
    assert "σ-judge 😀" in raw and "\ud800" not in raw


# --- provenance, privacy ---------------------------------------------------------------------------------------

def test_provenance_is_complete(completed):
    doc = render_html(completed)
    exp = completed.experiment
    for label in ("Evaluator", "Dataset", "Dataset fingerprint", "Random seed", "Calibration", "Calibration fingerprint",
                  "Rubric", "Perturbations", "Evaluator calls", "Versions", "Results checksum", "Generated"):
        assert f"<dt>{label}</dt>" in doc
    for needle in (exp.evaluator_name, exp.dataset_fingerprint, exp.harness_version, exp.python_version,
                   completed.content_sha256, f"N = {exp.n_reference_answers}", f"K = {exp.k_runs_per_answer}",
                   completed.run.seed.value.__str__(), "set with --seed", "computed in this run",
                   completed.execution.generated_at, completed.calibration.sha256[:16]):
        assert needle in doc, needle
    for k, v in exp.evaluator_identity.items():
        assert f"<code>{k}</code>: <code>{v}</code>" in doc
    for name, description in completed.rubric.criteria.items():
        assert f"<li><code>{name}</code>: {description}</li>" in doc
    for p in completed.perturbations:
        assert f"<li><code>{p.name}</code>: " in doc
    calls = completed.execution.evaluator_calls
    assert (f"calibration {calls['calibration']}, reference scoring {calls['reference_scoring']}, "
            f"variant scoring {calls['variant_scoring']}") in doc
    assert "bundled demo answers" in doc


def test_loaded_calibration_and_generated_seed_are_reported():
    from evalharness.results import ExecutionInfo
    base = run_pipeline(seed=7, n=3)
    execution = ExecutionInfo(generated_at="2026-12-14T09:30:00+00:00", duration_seconds=1.0,
                              calibration_source="loaded",
                              evaluator_calls={"calibration": 0, "reference_scoring": 3, "variant_scoring": 10})
    doc = render_html(build_results(**{**base, "execution": execution, "seed_explicit": False,
                                       "dataset_source": "directory"}))
    assert "loaded from an earlier calibration file" in doc and "calibration 0 (loaded, none made)" in doc
    assert "generated for this run" in doc and "answers directory (path not recorded)" in doc


def test_no_answer_text_paths_or_secrets_in_the_page(tmp_path, monkeypatch):
    monkeypatch.setenv("EVALHARNESS_CANARY", "env-secret-value-123")
    answers = make_dataset(tmp_path)
    out = cli_run(tmp_path, "--seed", "11", "--k-runs", "2", answers=answers)
    doc = (out / HTML_NAME).read_text(encoding="utf-8")
    for needle in ("Federalism in India is quasi-federal", "Inflation depends on food prices",
                   "Climate policy needs finance", "secret-dataset-dir", str(tmp_path), "/private", "/Users",
                   "env-secret-value-123", "Traceback", "EVAL_JUDGE"):
        assert needle not in doc, needle
    assert "answers directory (path not recorded)" in doc


# --- writing ---------------------------------------------------------------------------------------------------------

def test_emit_html_writes_exactly_the_rendering(completed, tmp_path):
    path = tmp_path / "nested" / HTML_NAME
    emit_html(path, completed)
    assert path.read_text(encoding="utf-8") == render_html(completed)
    assert [p.name for p in path.parent.iterdir()] == [HTML_NAME]
    assert (path.stat().st_mode & 0o777) == 0o644


def test_a_failed_write_leaves_the_previous_report_and_no_temp_file(completed, tmp_path, monkeypatch):
    path = tmp_path / HTML_NAME
    path.write_text("previous report", encoding="utf-8")

    def boom(*a, **k):
        raise OSError(28, "disk full CANARY")

    monkeypatch.setattr(report_html.os, "replace", boom)
    with pytest.raises(OSError):
        emit_html(path, completed)
    assert path.read_text(encoding="utf-8") == "previous report"
    assert [p.name for p in tmp_path.iterdir()] == [HTML_NAME]


# --- the CLI ---------------------------------------------------------------------------------------------------------

def test_cli_writes_three_files_that_agree(tmp_path):
    out = cli_run(tmp_path, "--seed", "7", "--k-runs", "2")
    assert sorted(p.name for p in out.iterdir()) == [HTML_NAME, "reliability_report.md", RESULTS_FILENAME]
    saved = RunResults.from_json((out / RESULTS_FILENAME).read_text(encoding="utf-8"))
    assert (out / HTML_NAME).read_text(encoding="utf-8") == render_html(saved)
    from evalharness.report import render_markdown
    assert (out / "reliability_report.md").read_text(encoding="utf-8") == render_markdown(saved)


def test_cli_renders_all_three_from_the_very_same_record(tmp_path, monkeypatch):
    seen = {}

    def spy(name, index):
        real = getattr(cli, name)

        def wrapper(*args):
            seen[name] = args[index]
            return real(*args)

        monkeypatch.setattr(cli, name, wrapper)

    spy("save_results", 0)  # save_results(results, path)
    spy("emit_markdown", 1)  # emit_*(path, results)
    spy("emit_html", 1)
    cli_run(tmp_path, "--seed", "7", "--k-runs", "2")
    assert seen["save_results"] is seen["emit_markdown"] is seen["emit_html"]


def test_cli_announces_the_html_report(tmp_path):
    out, cal = tmp_path / "out", tmp_path / "cal.json"
    result = runner.invoke(cli.app, ["run", "--demo", "--report", str(out), "--calibration-path", str(cal),
                                     "--seed", "7", "--k-runs", "2"])
    squashed = "".join(result.output.split())
    assert f"HTMLreportwrittento{out / HTML_NAME}" in squashed


def test_html_failure_keeps_results_and_markdown_and_says_so(tmp_path, monkeypatch):
    def broken(path, results):
        raise OSError(28, "CANARY sk-canary /Users/jane/secret")

    monkeypatch.setattr(cli, "emit_html", broken)
    out, cal = tmp_path / "out", tmp_path / "cal.json"
    result = runner.invoke(cli.app, ["run", "--demo", "--report", str(out), "--calibration-path", str(cal),
                                     "--seed", "7", "--k-runs", "2"])
    text = " ".join(result.output.split())
    assert result.exit_code == 1
    assert "the HTML report could not be generated (OSError)" in text and "status: completed" in text
    assert "CANARY" not in text and "sk-canary" not in text and "/Users/jane" not in text
    saved = RunResults.from_json((out / RESULTS_FILENAME).read_text(encoding="utf-8"))
    assert saved.status == "completed" and saved.verify_content_sha256()
    assert (out / "reliability_report.md").exists() and not (out / HTML_NAME).exists()


def test_html_failure_chains_the_original_exception(tmp_path, monkeypatch):
    import typer
    original = OSError(28, "boom")
    monkeypatch.setattr(cli, "emit_html", lambda p, r: (_ for _ in ()).throw(original))
    with pytest.raises(typer.Exit) as info:
        cli.run.__wrapped__(evaluator="fixture", demo=True, answers=None, report=tmp_path / "out",
                            calibration_path=tmp_path / "cal.json", k_runs=2, seed=7, recalibrate=False,
                            dataset=None, perturbations=None, estimate=False, yes=False,
                            accept_unknown_cost=False)
    assert info.value.exit_code == 1 and info.value.__cause__ is original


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


def rerun(tmp_path, out):
    return runner.invoke(cli.app, ["run", "--demo", "--report", str(out), "--calibration-path",
                                   str(tmp_path / "cal.json"), "--seed", "7", "--k-runs", "2"])


def test_a_failed_run_writes_no_html_and_keeps_an_earlier_one(tmp_path, monkeypatch):
    out = cli_run(tmp_path, "--seed", "7", "--k-runs", "2")
    before = {n: (out / n).read_bytes() for n in (HTML_NAME, "reliability_report.md", RESULTS_FILENAME)}
    calls = fail_at(monkeypatch, 5)
    result = rerun(tmp_path, out)
    assert result.exit_code == 1 and "Previous completed results kept" in " ".join(result.output.split())
    assert {n: (out / n).read_bytes() for n in before} == before
    calls["n"] = 0
    fresh = tmp_path / "fresh"
    result = rerun(tmp_path, fresh)
    assert result.exit_code == 1 and not (fresh / HTML_NAME).exists()
    assert json.loads((fresh / RESULTS_FILENAME).read_text(encoding="utf-8"))["status"] == "failed"
    assert [p.name for p in fresh.iterdir()] == [RESULTS_FILENAME]


def test_a_stale_html_report_is_flagged_after_a_failed_run(tmp_path, monkeypatch):
    cli_run(tmp_path, "--seed", "7", "--k-runs", "2")  # makes the calibration
    out = tmp_path / "out2"
    out.mkdir()
    (out / HTML_NAME).write_text("old html", encoding="utf-8")
    fail_at(monkeypatch, 5)
    text = " ".join(rerun(tmp_path, out).output.split())
    assert f"Existing {HTML_NAME} is from an earlier run and was not updated; see results.json (status: failed)." in text
    assert "Existing reliability_report.md" not in text
    assert (out / HTML_NAME).read_text(encoding="utf-8") == "old html"


def test_no_stale_html_warning_without_an_html_report(tmp_path, monkeypatch):
    cli_run(tmp_path, "--seed", "7", "--k-runs", "2")
    fail_at(monkeypatch, 5)
    assert "Existing" not in rerun(tmp_path, tmp_path / "fresh").output


def test_a_markdown_failure_stops_before_the_html(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "emit_markdown", lambda *a: (_ for _ in ()).throw(OSError(28, "x")))
    out = tmp_path / "out"
    result = runner.invoke(cli.app, ["run", "--demo", "--report", str(out), "--calibration-path",
                                     str(tmp_path / "cal.json"), "--seed", "7", "--k-runs", "2"])
    assert result.exit_code == 1 and [p.name for p in out.iterdir()] == [RESULTS_FILENAME]


# --- golden page ---------------------------------------------------------------------------------------------------------

def mask(doc, res):
    for literal, token in ((res.execution.generated_at, "<GENERATED>"), (res.experiment.python_version, "<PYTHON>"),
                           (res.experiment.harness_version, "<HARNESS>")):
        doc = doc.replace(literal, token)
    return doc


def test_golden_html_demo(tmp_path):
    out = cli_run(tmp_path, "--seed", "7", "--k-runs", "2")
    saved = RunResults.from_json((out / RESULTS_FILENAME).read_text(encoding="utf-8"))
    got = mask((out / HTML_NAME).read_text(encoding="utf-8"), saved)
    assert got == (GOLDEN / "report_5d_demo_seed7_k2.html").read_text(encoding="utf-8")
