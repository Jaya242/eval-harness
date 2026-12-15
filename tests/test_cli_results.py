"""Step 5b: ``run`` writes results.json. End-to-end through the real CLI (and, for
reproducibility, separate processes)."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evalharness import cli
from evalharness.calibration import Calibration
from evalharness.evaluators.fixture import FixtureEvaluator
from evalharness.fixtures.loader import load_demo_answers
from evalharness.metrics import SkippedVariant
from evalharness.perturbations.registry import ALL_PERTURBATIONS
from evalharness.results import RunResults, build_results
from evalharness.results_io import RESULTS_FILENAME, previous_results_status, save_results
from evalharness.types import CriterionScore, EvalResult, ExpectedEffect, Answer
from tests.results_helpers import run_pipeline

runner = CliRunner()
DEMO = load_demo_answers()
N_DEMO = len(DEMO)
GOLDEN = Path(__file__).parent / "golden"
GENERATED = re.compile(r"^Generated: .*$", re.MULTILINE)

# The three answer files behind tests/golden/report_dir_seed11_k2.md.
DIRECTORY_ANSWERS = {
    "alpha": "Federalism in India is quasi-federal. The Constitution divides powers. However, emergencies centralise authority. Moreover, GST shows cooperation.\n\nThe Finance Commission transfers funds. For example, devolution rose recently.",
    "beta": "Inflation depends on food prices. Therefore the RBI targets four percent. However, shocks persist because supply chains are fragile. Additionally, reforms help.",
    "gamma": "Climate policy needs finance. Moreover, adaptation matters. For instance, coastal defences protect cities. However, costs fall unevenly.",
}


@pytest.fixture()
def paths(tmp_path):
    class P:
        cal = tmp_path / "cal.json"
        out = tmp_path / "out"
        results = out / RESULTS_FILENAME
        report = out / "reliability_report.md"
        dir = tmp_path

    return P


def text(result):
    return " ".join(result.output.split())


def squashed(result):
    """Output with all whitespace removed: Rich wraps long paths at the terminal width."""
    return "".join(result.output.split())


def run_cmd(paths, *extra, answers=None):
    args = ["run", "--report", str(paths.out), "--calibration-path", str(paths.cal)]
    args += ["--answers", str(answers)] if answers else ["--demo"]
    return runner.invoke(cli.app, [*args, *extra])


def calibrate_cmd(paths, *extra):
    return runner.invoke(cli.app, ["calibrate", "--demo", "--out", str(paths.cal), *extra])


def load(paths) -> RunResults:
    return RunResults.from_json(paths.results.read_text(encoding="utf-8"))


def without_execution(results: RunResults) -> dict:
    doc = json.loads(results.to_json())
    del doc["execution"]
    return doc


def make_dataset(tmp_path):
    d = tmp_path / "secret-dataset-dir"
    d.mkdir()
    for name, body in DIRECTORY_ANSWERS.items():
        (d / f"{name}.txt").write_text(body, encoding="utf-8")
    return d


class Scripted(FixtureEvaluator):
    """The fixture evaluator, with a hook that can fail or replace a call by number."""

    behaviour = None  # callable(call_number, answer) -> None | exception to raise | EvalResult
    instances: list = []

    def __init__(self, seed=None):
        super().__init__(seed=seed)
        self.calls = 0
        type(self).instances.append(self)

    def evaluate(self, answer):
        self.calls += 1
        action = type(self).behaviour(self.calls, answer) if type(self).behaviour else None
        if isinstance(action, BaseException):
            raise action
        if action is not None:
            return action
        return super().evaluate(answer)


@pytest.fixture()
def scripted(monkeypatch):
    Scripted.behaviour = None
    Scripted.instances = []
    monkeypatch.setattr(cli, "get_evaluator", lambda name, seed=None: Scripted(seed=seed))
    yield Scripted
    Scripted.behaviour = None
    Scripted.instances = []


def precalibrate(paths, *extra):
    """A real calibration on disk (made before the evaluator is patched)."""
    assert calibrate_cmd(paths, "--seed", "7", "--k-runs", "2", *extra).exit_code == 0
    return paths.cal.read_bytes()


# --- successful runs -------------------------------------------------------------------------

def test_demo_run_writes_valid_verified_results_next_to_the_report(paths):
    result = run_cmd(paths, "--seed", "7", "--k-runs", "2")
    assert result.exit_code == 0, text(result)
    assert sorted(p.name for p in paths.out.iterdir()) == ["reliability_report.html", "reliability_report.md", "results.json"]
    res = load(paths)
    assert res.status == "completed" and res.verify_content_sha256()
    assert res.run.seed.value == 7 and res.run.seed.source == "explicit"
    assert res.run.dataset_source == "demo"
    assert res.experiment.n_reference_answers == N_DEMO and res.experiment.k_runs_per_answer == 2
    assert res.execution.calibration_source == "computed"
    assert res.errors == [] and res.metrics is not None
    out = text(result)
    assert f"resultswrittento{paths.results}(status:completed)" in squashed(result)
    assert out.index("results written") < out.index("report written")


def test_the_file_is_exactly_what_to_json_produces(paths):
    run_cmd(paths, "--seed", "7", "--k-runs", "2")
    raw = paths.results.read_text(encoding="utf-8")
    assert RunResults.from_json(raw).to_json() == raw


def test_results_equal_an_independent_pipeline_build(paths):
    """The CLI's record has the same content hash as one built by the test helper's own
    copy of the loop, so nothing was recomputed or reinterpreted on the way."""
    run_cmd(paths, "--seed", "7", "--k-runs", "3")
    expected = build_results(**run_pipeline(seed=7, n=N_DEMO))
    got = load(paths)
    assert got.content_sha256 == expected.content_sha256
    assert without_execution(got) == without_execution(expected)


def test_console_summary_and_json_metrics_agree(paths):
    result = run_cmd(paths, "--seed", "7", "--k-runs", "2")
    res = load(paths)
    inv, reg = res.metrics.invariance, res.metrics.regression
    out = text(result)
    assert f"({inv.within_tolerance}/{inv.total})" in out
    assert f"TP={reg.true_positives} FP={reg.false_positives} FN={reg.false_negatives}" in out
    assert f"Variants scored: {res.summary.preserving_scored} meaning-preserving, " \
           f"{res.summary.mutating_scored} meaning-changing; {res.summary.skipped} skipped." in out


def test_automatic_seed_is_recorded_as_generated_and_replays(paths, tmp_path):
    first = run_cmd(paths, "--k-runs", "2")
    seed = int(re.search(r"Using random seed (\d+)", first.output).group(1))
    res = load(paths)
    assert res.run.seed.value == seed and res.run.seed.source == "generated"
    other = type("P", (), {"cal": tmp_path / "cal2.json", "out": tmp_path / "out2"})
    run_cmd(other, "--seed", str(seed), "--k-runs", "2")
    replay = RunResults.from_json((other.out / "results.json").read_text(encoding="utf-8"))
    assert replay.run.seed.source == "explicit"
    a, b = without_execution(res), without_execution(replay)
    assert a["run"]["seed"]["source"] == "generated" and b["run"]["seed"]["source"] == "explicit"
    a["run"]["seed"]["source"] = b["run"]["seed"]["source"] = "x"
    a.pop("content_sha256"), b.pop("content_sha256")
    assert a == b


def test_custom_dataset_directory(paths, tmp_path):
    answers = make_dataset(tmp_path)
    result = run_cmd(paths, "--seed", "11", "--k-runs", "2", answers=answers)
    assert result.exit_code == 0, text(result)
    res = load(paths)
    assert res.run.dataset_source == "directory" and res.verify_content_sha256()
    assert sorted(r.id for r in res.references) == ["alpha", "beta", "gamma"]
    assert res.experiment.n_reference_answers == 3
    assert res.summary.n_variants == 3 * len(ALL_PERTURBATIONS)


def test_reusing_a_compatible_calibration(paths, scripted):
    before = precalibrate(paths)
    scripted.instances.clear()
    result = run_cmd(paths, "--seed", "7")
    assert result.exit_code == 0, text(result)
    assert paths.cal.read_bytes() == before  # untouched
    res = load(paths)
    assert res.execution.calibration_source == "loaded"
    assert res.execution.evaluator_calls["calibration"] == 0
    assert len(scripted.instances) == 1  # only the run evaluator existed


def test_recalibrating_replaces_the_calibration_and_counts_its_calls(paths, scripted):
    precalibrate(paths)
    scripted.instances.clear()
    result = run_cmd(paths, "--seed", "8", "--k-runs", "3", "--recalibrate")
    assert result.exit_code == 0, text(result)
    res = load(paths)
    assert res.execution.calibration_source == "computed"
    assert res.execution.evaluator_calls["calibration"] == N_DEMO * 3
    assert Calibration.load(paths.cal).k_runs_per_answer == 3 and res.experiment.k_runs_per_answer == 3


# --- evaluator-call accounting ------------------------------------------------------------------

@pytest.mark.parametrize("seed_args", [("--seed", "7"), ()], ids=["explicit-seed", "automatic-seed"])
def test_call_counts_equal_what_the_evaluators_actually_received(paths, scripted, seed_args):
    result = run_cmd(paths, "--k-runs", "2", *seed_args)
    assert result.exit_code == 0, text(result)
    res = load(paths)
    run_ev, cal_ev = scripted.instances  # created in this order: run evaluator, calibration evaluator
    calls = res.execution.evaluator_calls
    assert calls["calibration"] == cal_ev.calls == N_DEMO * 2
    assert calls["reference_scoring"] == N_DEMO
    assert calls["variant_scoring"] == res.summary.scored
    assert run_ev.calls == calls["reference_scoring"] + calls["variant_scoring"]
    assert set(calls) == {"calibration", "reference_scoring", "variant_scoring"}


def test_skipped_variants_and_perturbations_are_not_evaluator_calls(paths, scripted, tmp_path):
    answers = make_dataset(tmp_path)  # some variants are no-ops here (3 are skipped)
    run_cmd(paths, "--seed", "11", "--k-runs", "2", answers=answers)
    res = load(paths)
    assert res.summary.skipped > 0
    assert res.execution.evaluator_calls["variant_scoring"] == res.summary.scored
    assert res.execution.evaluator_calls["variant_scoring"] < res.summary.n_variants


def test_a_failed_call_is_counted_as_started_but_not_as_scored(paths, scripted):
    precalibrate(paths)
    scripted.instances.clear()
    scripted.behaviour = lambda n, a: ConnectionError("down") if n == 4 else None
    result = run_cmd(paths, "--seed", "7")
    assert result.exit_code == 1
    res = load(paths)
    assert res.execution.evaluator_calls["reference_scoring"] == 4  # 3 scored + the failed one
    assert sum(r.status == "scored" for r in res.references) == 3
    assert res.execution.evaluator_calls["variant_scoring"] == 0
    assert res.execution.evaluator_calls["calibration"] == 0
    assert scripted.instances[0].calls == 4


# --- failures -----------------------------------------------------------------------------------------

CANARY = "CANARY-api_key=sk-canary-123 /Users/jane/secret.txt answer-text"


def assert_failed(paths, *, stage, category, error_type, snapshot):
    assert paths.cal.read_bytes() == snapshot  # the calibration was not touched
    assert not paths.report.exists()  # no Markdown for a failed run
    raw = paths.results.read_text(encoding="utf-8")
    res = RunResults.from_json(raw)
    assert res.status == "failed" and res.verify_content_sha256() and res.metrics is None
    assert len(res.errors) == 1
    err = res.errors[0]
    assert (err.stage, err.category, err.type) == (stage, category, error_type)
    assert "CANARY" not in raw and "sk-canary" not in raw and "/Users/jane" not in raw
    assert sorted(p.name for p in paths.out.iterdir()) == ["results.json"]
    return res


def test_reference_scoring_failure_keeps_completed_references(paths, scripted):
    snapshot = precalibrate(paths)
    scripted.behaviour = lambda n, a: ConnectionError(CANARY) if n == 3 else None
    result = run_cmd(paths, "--seed", "7")
    assert result.exit_code == 1
    res = assert_failed(paths, stage="reference_scoring", category="evaluator_raised",
                        error_type="ConnectionError", snapshot=snapshot)
    statuses = [r.status for r in res.references]
    assert statuses == ["scored", "scored", "error"] + ["not_attempted"] * (N_DEMO - 3)
    assert res.errors[0].reference_id == DEMO[2].id and res.items == []
    out = text(result)
    assert "Experiment failed during reference_scoring (evaluator_raised: ConnectionError)" in out
    assert f"Partialresultswrittento{paths.results}(status:failed)" in squashed(result)
    assert res.execution.evaluator_calls["reference_scoring"] == 3


def test_invalid_evaluator_output_is_recorded(paths, scripted):
    snapshot = precalibrate(paths)

    def bad(n, answer):
        if n == 2:  # well-formed scores, but for the wrong answer
            return EvalResult(answer_id="someone-else", scores=tuple(
                CriterionScore(criterion=c, score=5.0) for c in ("understanding", "structure", "facts", "depth")))

    scripted.behaviour = bad
    assert run_cmd(paths, "--seed", "7").exit_code == 1
    assert_failed(paths, stage="reference_scoring", category="invalid_evaluator_output",
                  error_type="InvalidEvaluatorOutput", snapshot=snapshot)


def test_variant_scoring_failure_keeps_everything_scored_before_it(paths, scripted):
    snapshot = precalibrate(paths)
    scripted.behaviour = lambda n, a: TimeoutError(CANARY) if n == N_DEMO + 5 else None
    result = run_cmd(paths, "--seed", "7")
    assert result.exit_code == 1
    res = assert_failed(paths, stage="variant_scoring", category="evaluator_raised",
                        error_type="TimeoutError", snapshot=snapshot)
    assert all(r.status == "scored" for r in res.references)
    assert [i.status for i in res.items].count("scored") + [i.status for i in res.items].count("skipped") \
        == len(res.items) - 1
    assert res.items[-1].status == "error" and res.items[-1].variant_id == res.errors[0].variant_id
    assert res.summary.not_attempted > 0
    assert res.execution.evaluator_calls["variant_scoring"] == 5


class Exploding:
    """A perturbation whose apply() fails; class-level metadata as the protocol requires."""

    name = "exploding"
    expected_effect = ExpectedEffect.PRESERVE
    target_criterion = None
    expected_direction = None

    def __init__(self, exc):
        self.exc = exc
        self.applied = 0

    def apply(self, answer, seed=0):
        self.applied += 1
        raise self.exc


@pytest.mark.parametrize("exc,expected_type", [
    (RuntimeError(CANARY), "RuntimeError"), (TypeError(CANARY), "TypeError"), (ZeroDivisionError(CANARY), "ZeroDivisionError"),
])
def test_perturbation_failure_is_recorded_without_its_message(paths, monkeypatch, exc, expected_type):
    monkeypatch.setattr(cli, "ALL_PERTURBATIONS", [*ALL_PERTURBATIONS[:2], Exploding(exc)])
    result = run_cmd(paths, "--seed", "7", "--k-runs", "2")
    assert result.exit_code == 1
    raw = paths.results.read_text(encoding="utf-8")
    res = RunResults.from_json(raw)
    err = res.errors[0]
    assert (err.stage, err.category, err.type) == ("perturbation_apply", "perturbation_failed", expected_type)
    assert err.perturbation == "exploding" and err.reference_id == DEMO[0].id
    assert res.status == "failed" and res.verify_content_sha256()
    assert "CANARY" not in raw and "sk-canary" not in raw and not paths.report.exists()
    assert [i.status for i in res.items][:2] != []  # the two earlier perturbations of the first answer
    assert res.execution.evaluator_calls["variant_scoring"] == res.summary.scored


def test_unexpected_exception_is_recorded_as_unexpected_error(paths, monkeypatch):
    real = cli.evaluate_checked
    state = {"n": 0}

    def flaky(ev, answer, context=""):
        state["n"] += 1
        if state["n"] == 3:  # the third reference (calibration uses its own import of the function)
            raise KeyError(CANARY)
        return real(ev, answer, context=context)

    monkeypatch.setattr(cli, "evaluate_checked", flaky)
    result = run_cmd(paths, "--seed", "7", "--k-runs", "2")
    assert result.exit_code == 1
    raw = paths.results.read_text(encoding="utf-8")
    res = RunResults.from_json(raw)
    assert res.errors[0].category == "unexpected_error" and res.errors[0].type == "KeyError"
    assert res.errors[0].stage == "reference_scoring" and "CANARY" not in raw


# --- setup failures write no results ---------------------------------------------------------------------

def assert_no_results(paths):
    assert not paths.results.exists() and not paths.out.exists()


def test_missing_dataset_is_a_setup_failure(paths, tmp_path):
    result = run_cmd(paths, "--seed", "7", answers=tmp_path / "does-not-exist")
    assert result.exit_code == 1
    assert_no_results(paths)


def test_unknown_evaluator_is_a_setup_failure(paths):
    result = runner.invoke(cli.app, ["run", "--evaluator", "nope", "--report", str(paths.out),
                                     "--calibration-path", str(paths.cal)])
    assert result.exit_code == 1 and not paths.out.exists() and not paths.cal.exists()


def test_incompatible_calibration_is_a_setup_failure(paths, scripted):
    snapshot = precalibrate(paths)
    scripted.instances.clear()
    result = run_cmd(paths, "--seed", "7", "--k-runs", "4")
    assert result.exit_code == 1 and "incompatible" in text(result)
    assert_no_results(paths)
    assert paths.cal.read_bytes() == snapshot
    assert all(i.calls == 0 for i in scripted.instances)  # no evaluator was called


def test_corrupt_calibration_is_a_setup_failure(paths):
    paths.cal.write_text("not json", encoding="utf-8")
    assert run_cmd(paths, "--seed", "7").exit_code == 1
    assert_no_results(paths)
    assert paths.cal.read_text(encoding="utf-8") == "not json"


def test_failure_while_calibrating_is_a_setup_failure(paths, scripted):
    scripted.behaviour = lambda n, a: ConnectionError(CANARY) if n == 2 else None
    result = run_cmd(paths, "--seed", "7", "--k-runs", "2")
    assert result.exit_code == 1
    assert_no_results(paths)
    assert not paths.cal.exists()


def test_a_foreign_results_file_stops_the_run_before_any_evaluator_call(paths, scripted):
    paths.out.mkdir()
    paths.results.write_text('{"mine": true}', encoding="utf-8")
    result = run_cmd(paths, "--seed", "7")
    assert result.exit_code == 1 and "not a results file" in text(result)
    assert paths.results.read_text(encoding="utf-8") == '{"mine": true}'
    assert not paths.cal.exists() and not paths.report.exists()
    assert all(i.calls == 0 for i in scripted.instances)


# --- overwrite policy ----------------------------------------------------------------------------------------

def test_a_previous_results_file_is_replaced_and_announced(paths):
    run_cmd(paths, "--seed", "7", "--k-runs", "2")
    first = paths.results.read_text(encoding="utf-8")
    result = run_cmd(paths, "--seed", "7", "--k-runs", "2")
    assert result.exit_code == 0
    assert "Replacing the previous results" in text(result) and "its status was completed" in text(result)
    again = RunResults.from_json(paths.results.read_text(encoding="utf-8"))
    assert again.content_sha256 == RunResults.from_json(first).content_sha256
    assert sorted(p.name for p in paths.out.iterdir()) == ["reliability_report.html", "reliability_report.md", "results.json"]


def test_a_failed_partial_result_is_replaced_by_the_next_good_run(paths, scripted):
    precalibrate(paths)
    scripted.behaviour = lambda n, a: ConnectionError("x") if n == 2 else None
    assert run_cmd(paths, "--seed", "7").exit_code == 1 and load(paths).status == "failed"
    scripted.behaviour = None
    result = run_cmd(paths, "--seed", "7")
    assert result.exit_code == 0 and "its status was failed" in text(result)
    assert load(paths).status == "completed"


@pytest.mark.parametrize("make", [
    lambda p: p.write_text("", encoding="utf-8"),
    lambda p: p.write_text("[1, 2]", encoding="utf-8"),
    lambda p: p.write_bytes(b"\xff\xfe\x00"),
    lambda p: p.mkdir(),
    lambda p: p.symlink_to(p.parent / "elsewhere.json"),
], ids=["empty", "json-list", "binary", "directory", "symlink"])
def test_unrelated_files_at_the_destination_are_never_replaced(tmp_path, make):
    dest = tmp_path / "results.json"
    make(dest)
    with pytest.raises(ValueError, match="not a results file"):
        previous_results_status(dest)
    res = build_results(**run_pipeline())
    with pytest.raises(ValueError, match="not a results file"):
        save_results(res, dest)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["results.json"]


def test_a_results_file_from_a_newer_schema_is_not_replaced(tmp_path):
    dest = tmp_path / "results.json"
    doc = json.loads(build_results(**run_pipeline()).to_json())
    doc["schema_version"] = 99
    dest.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="not a results file"):
        save_results(build_results(**run_pipeline()), dest)
    assert json.loads(dest.read_text())["schema_version"] == 99


# --- atomic persistence ---------------------------------------------------------------------------------------

def test_save_creates_a_new_file_atomically_and_leaves_nothing_else(tmp_path):
    res = build_results(**run_pipeline())
    save_results(res, tmp_path / "results.json")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["results.json"]
    assert (tmp_path / "results.json").read_text(encoding="utf-8") == res.to_json()
    assert (tmp_path / "results.json").stat().st_mode & 0o777 == 0o644


def test_replacing_keeps_the_existing_mode(tmp_path):
    dest = tmp_path / "results.json"
    save_results(build_results(**run_pipeline()), dest)
    dest.chmod(0o640)  # neither the temp file's 0600 nor the default 0644
    save_results(build_results(**run_pipeline(seed=9)), dest)
    assert dest.stat().st_mode & 0o777 == 0o640
    assert RunResults.from_json(dest.read_text(encoding="utf-8")).run.seed.value == 9


def test_an_invalid_object_is_never_written(tmp_path):
    res = build_results(**run_pipeline())
    stale = res.model_copy(update={"content_sha256": "0" * 64})
    with pytest.raises(ValueError, match="content_sha256"):
        save_results(stale, tmp_path / "results.json")
    bad = res.model_copy(update={"warnings": ["free text /Users/jane"]})
    with pytest.raises(ValueError):
        save_results(bad, tmp_path / "results.json")
    assert list(tmp_path.iterdir()) == []  # not even a temp file: validation comes first


@pytest.mark.parametrize("failing", ["fsync", "publish", "replace"])
def test_a_failed_write_leaves_no_partial_or_temp_file(tmp_path, monkeypatch, failing):
    from evalharness import results_io
    dest = tmp_path / "results.json"
    original = build_results(**run_pipeline(seed=3))
    if failing == "replace":
        save_results(original, dest)
    before = dest.read_bytes() if dest.exists() else None
    boom = OSError(28, "No space left on device")
    if failing == "fsync":
        monkeypatch.setattr(results_io.os, "fsync", lambda fd: (_ for _ in ()).throw(boom))
    elif failing == "publish":
        monkeypatch.setattr(results_io, "_create_exclusive", lambda *a, **k: (_ for _ in ()).throw(boom))
    else:
        monkeypatch.setattr(results_io.os, "replace", lambda *a, **k: (_ for _ in ()).throw(boom))
    with pytest.raises(OSError):
        save_results(build_results(**run_pipeline(seed=4)), dest)
    assert (dest.read_bytes() if dest.exists() else None) == before
    assert [p.name for p in tmp_path.iterdir()] == (["results.json"] if before else [])


def test_a_file_created_concurrently_is_not_replaced(tmp_path, monkeypatch):
    from evalharness import results_io
    dest = tmp_path / "results.json"

    def racing(tmp_name, target, what="calibration"):
        target.write_text("someone else's file", encoding="utf-8")
        raise FileExistsError(str(target))

    monkeypatch.setattr(results_io, "_create_exclusive", racing)
    with pytest.raises(ValueError, match="created by another process"):
        save_results(build_results(**run_pipeline()), dest)
    assert dest.read_text(encoding="utf-8") == "someone else's file"
    assert [p.name for p in tmp_path.iterdir()] == ["results.json"]


def test_a_failed_results_write_stops_the_run_before_the_markdown(paths, monkeypatch):
    from evalharness import results_io
    monkeypatch.setattr(results_io, "_create_exclusive", lambda *a, **k: (_ for _ in ()).throw(OSError(28, "disk full")))
    result = run_cmd(paths, "--seed", "7", "--k-runs", "2")
    assert result.exit_code == 1
    assert not paths.report.exists() and not paths.results.exists()
    assert not [p for p in paths.out.iterdir()]  # no temp files


def test_a_failed_partial_write_still_reports_the_original_error(paths, scripted, monkeypatch):
    from evalharness import results_io
    precalibrate(paths)
    scripted.behaviour = lambda n, a: ConnectionError("original failure") if n == 2 else None
    monkeypatch.setattr(results_io, "_create_exclusive", lambda *a, **k: (_ for _ in ()).throw(OSError(28, "disk full")))
    result = run_cmd(paths, "--seed", "7")
    assert result.exit_code == 1
    assert "Partial results were not saved (OSError)" in text(result)
    assert "Experiment failed during reference_scoring (evaluator_raised: ConnectionError)" in text(result)
    assert "original failure" not in text(result)  # the evaluator's message is withheld
    assert not paths.results.exists()


# --- privacy -----------------------------------------------------------------------------------------------------

def test_no_text_paths_environment_or_credentials_in_the_file(paths, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-canary-0123456789")
    monkeypatch.setenv("CANARY_ENV", "canary-env-value-777")
    answers = make_dataset(tmp_path)
    run_cmd(paths, "--seed", "11", "--k-runs", "2", answers=answers)
    raw = paths.results.read_text(encoding="utf-8")
    assert "sk-ant-canary" not in raw and "canary-env-value" not in raw
    for needle in (str(tmp_path), str(Path.home()), "/private", "/Users", "secret-dataset-dir", ".txt"):
        assert needle not in raw, needle
    for body in DIRECTORY_ANSWERS.values():
        for sentence in re.split(r"(?<=[.!?])\s+", body):
            assert sentence not in raw
    # nor does any perturbed variant's text appear
    for name, body in DIRECTORY_ANSWERS.items():
        for pert in ALL_PERTURBATIONS:
            variant = pert.apply(Answer(id=name, text=body), seed=1).answer.text
            for sentence in re.split(r"(?<=[.!?])\s+", variant):
                if sentence not in body and len(sentence) > 20:
                    assert sentence not in raw


def test_demo_results_contain_no_answer_text(paths):
    run_cmd(paths, "--seed", "7", "--k-runs", "2")
    raw = paths.results.read_text(encoding="utf-8")
    for a in DEMO:
        assert a.text[:40] not in raw and a.text[-40:] not in raw
    assert str(paths.dir) not in raw


# --- determinism and Markdown compatibility -----------------------------------------------------------

def test_two_runs_with_the_same_seed_differ_only_in_execution(tmp_path):
    docs = []
    for tag in ("a", "b"):
        p = type("P", (), {"cal": tmp_path / f"cal-{tag}.json", "out": tmp_path / f"out-{tag}"})
        assert run_cmd(p, "--seed", "5", "--k-runs", "2").exit_code == 0
        docs.append(json.loads((p.out / "results.json").read_text(encoding="utf-8")))
    assert docs[0]["content_sha256"] == docs[1]["content_sha256"]
    ex_a, ex_b = docs[0].pop("execution"), docs[1].pop("execution")
    assert docs[0] == docs[1]
    assert set(ex_a) == set(ex_b) == {"generated_at", "duration_seconds", "calibration_source", "evaluator_calls"}


def _process_run(tmp_path, tag, hash_seed, *args):
    out, cal = tmp_path / f"out-{tag}", tmp_path / f"cal-{tag}.json"
    cmd = [sys.executable, "-m", "evalharness", "run", "--demo", "--report", str(out),
           "--calibration-path", str(cal), *args]
    subprocess.run(cmd, env={**os.environ, "PYTHONHASHSEED": hash_seed}, capture_output=True, text=True, check=True)
    doc = json.loads((out / "results.json").read_text(encoding="utf-8"))
    del doc["execution"]
    return doc, GENERATED.sub("Generated: <masked>", (out / "reliability_report.md").read_text(encoding="utf-8"))


def test_results_are_identical_across_processes_and_hash_seeds(tmp_path):
    runs = [_process_run(tmp_path, h, h, "--seed", "123", "--k-runs", "2") for h in ("0", "1", "random")]
    assert runs[0] == runs[1] == runs[2]
    assert RunResults.model_validate(runs[0][0] | {"execution": json.loads(
        build_results(**run_pipeline()).to_json())["execution"]}).verify_content_sha256()


def test_a_different_seed_changes_the_results(tmp_path):
    a = _process_run(tmp_path, "a", "1", "--seed", "123", "--k-runs", "2")
    b = _process_run(tmp_path, "b", "1", "--seed", "124", "--k-runs", "2")
    assert a[0]["content_sha256"] != b[0]["content_sha256"]


def _sections(md):
    """The title block and each ``## `` section of a report, by heading."""
    parts = re.split(r"(?m)^(?=## )", GENERATED.sub("Generated: <masked>", md))
    return {(p.splitlines()[0] if p.startswith("## ") else "title"): p for p in parts}


def _assert_old_sections_survive(golden_name, md):
    """Step 5c adds sections but keeps every existing one word for word: the golden
    files are the pre-5b reports and are deliberately left as they were."""
    old = _sections((GOLDEN / golden_name).read_text(encoding="utf-8"))
    new = _sections(md)
    for heading, body in old.items():
        assert new[heading] == body, heading


def test_existing_markdown_sections_are_unchanged_demo(paths):
    run_cmd(paths, "--seed", "7", "--k-runs", "2")
    _assert_old_sections_survive("report_demo_seed7_k2.md", paths.report.read_text(encoding="utf-8"))


def test_existing_markdown_sections_are_unchanged_directory(paths, tmp_path):
    run_cmd(paths, "--seed", "11", "--k-runs", "2", answers=make_dataset(tmp_path))
    _assert_old_sections_survive("report_dir_seed11_k2.md", paths.report.read_text(encoding="utf-8"))


def test_the_markdown_report_agrees_with_results_json(paths):
    run_cmd(paths, "--seed", "7", "--k-runs", "2")
    res, md = load(paths), paths.report.read_text(encoding="utf-8")
    inv, reg = res.metrics.invariance, res.metrics.regression
    assert f"TP = {reg.true_positives}, FP = {reg.false_positives}, FN = {reg.false_negatives}" in md
    assert f"{inv.rate * 100:.1f}%" in md


# --- the counting wrapper -------------------------------------------------------------------------------------------

def test_counting_wrapper_counts_started_calls_and_delegates():
    inner = FixtureEvaluator(seed=1)
    ev = cli._CountingEvaluator(inner)
    assert ev.name == "fixture" and ev.seedable is True and ev.identity == inner.identity
    ev.evaluate(DEMO[0])
    assert ev.calls == 1

    class Boom:
        name = "boom"

        def evaluate(self, answer):
            raise RuntimeError("x")

    boom = cli._CountingEvaluator(Boom())
    with pytest.raises(RuntimeError):
        boom.evaluate(DEMO[0])
    assert boom.calls == 1
    with pytest.raises(AttributeError):
        boom.nope


# ======================================================================================
# Corrections after the Step 5b audit: completed results are never replaced by a failed
# run, console errors never carry exception text, Markdown failure, bounded reads.
# ======================================================================================

import typer

from evalharness import results_io
from evalharness.results_io import MAX_RESULTS_BYTES, PreviousResultsKept

KEPT = "Previous completed results kept; partial results not saved."


def run_direct(paths, **overrides):
    """Call ``run`` without the CLI parser, so the raised ``typer.Exit`` (and its
    ``__cause__``) can be inspected."""
    args = dict(evaluator="fixture", demo=True, answers=None, report=paths.out,
                calibration_path=paths.cal, k_runs=2, seed=7, recalibrate=False)
    args.update(overrides)
    return cli.run.__wrapped__(**args)


def completed_then_failed(paths, scripted, fail_at=3):
    """A completed results.json, then a failing re-run into the same directory."""
    first = run_cmd(paths, "--seed", "7", "--k-runs", "2")
    assert first.exit_code == 0, text(first)
    scripted.behaviour = lambda n, a: ConnectionError(CANARY) if n == fail_at else None
    return run_cmd(paths, "--seed", "7", "--k-runs", "2")


# --- F1: a failed run never replaces a completed result ----------------------------------

def test_failed_run_does_not_replace_a_completed_result(paths, scripted):
    run_cmd(paths, "--seed", "7", "--k-runs", "2")
    before, report_before = paths.results.read_bytes(), paths.report.read_bytes()
    scripted.behaviour = lambda n, a: ConnectionError(CANARY) if n == 3 else None
    result = run_cmd(paths, "--seed", "7", "--k-runs", "2")
    assert result.exit_code == 1
    assert KEPT in text(result)
    assert "Partial results written" not in text(result)
    assert paths.results.read_bytes() == before  # byte for byte
    assert paths.report.read_bytes() == report_before
    assert load(paths).status == "completed"
    assert sorted(p.name for p in paths.out.iterdir()) == ["reliability_report.html", "reliability_report.md", "results.json"]  # no temp files


def test_the_rule_is_enforced_by_save_results_not_by_the_cli(paths, scripted):
    precalibrate(paths)
    scripted.behaviour = lambda n, a: ConnectionError("x") if n == 2 else None
    run_cmd(paths, "--seed", "7")
    failed = load(paths)
    scripted.behaviour = None
    paths.results.unlink()
    run_cmd(paths, "--seed", "7")
    before = paths.results.read_bytes()
    with pytest.raises(PreviousResultsKept, match="Previous completed results kept"):
        save_results(failed, paths.results)
    assert paths.results.read_bytes() == before
    assert sorted(p.name for p in paths.out.iterdir()) == ["reliability_report.html", "reliability_report.md", "results.json"]


def test_a_completed_file_appearing_before_publication_is_still_kept(paths, scripted, monkeypatch):
    """Nothing there at the first check, a completed file there by the second: the
    failed result is refused at publication, not just by an early check."""
    precalibrate(paths)
    scripted.behaviour = lambda n, a: ConnectionError("x") if n == 2 else None
    run_cmd(paths, "--seed", "7")
    failed = load(paths)
    paths.results.unlink()
    scripted.behaviour = None
    run_cmd(paths, "--seed", "7")
    completed = paths.results.read_bytes()

    real = results_io.previous_results_status
    seen = []

    def first_says_nothing(path):
        seen.append(1)
        return None if len(seen) == 1 else real(path)

    monkeypatch.setattr(results_io, "previous_results_status", first_says_nothing)
    with pytest.raises(PreviousResultsKept):
        save_results(failed, paths.results)
    assert len(seen) == 2 and paths.results.read_bytes() == completed
    assert sorted(p.name for p in paths.out.iterdir()) == ["reliability_report.html", "reliability_report.md", "results.json"]


def test_a_failed_run_still_writes_partial_results_when_nothing_exists(paths, scripted):
    precalibrate(paths)
    scripted.behaviour = lambda n, a: ConnectionError(CANARY) if n == 2 else None
    result = run_cmd(paths, "--seed", "7")
    assert result.exit_code == 1 and KEPT not in text(result)
    assert load(paths).status == "failed"
    assert f"Partialresultswrittento{paths.results}(status:failed)" in squashed(result)


def test_a_failed_run_replaces_a_previous_failed_result(paths, scripted):
    precalibrate(paths)
    scripted.behaviour = lambda n, a: ConnectionError(CANARY) if n == 2 else None
    run_cmd(paths, "--seed", "7")
    first = load(paths)
    scripted.behaviour = lambda n, a: ConnectionError(CANARY) if n == 4 else None
    result = run_cmd(paths, "--seed", "7")
    second = load(paths)
    assert result.exit_code == 1 and KEPT not in text(result)
    assert second.status == "failed" and second.content_sha256 != first.content_sha256
    assert [r.status for r in second.references][:4] == ["scored", "scored", "scored", "error"]
    assert sorted(p.name for p in paths.out.iterdir()) == ["results.json"]


def test_a_successful_run_replaces_completed_and_failed_results(paths, scripted):
    precalibrate(paths)
    scripted.behaviour = lambda n, a: ConnectionError(CANARY) if n == 2 else None
    run_cmd(paths, "--seed", "7")
    scripted.behaviour = None
    again = run_cmd(paths, "--seed", "7")
    assert again.exit_code == 0 and "its status was failed" in text(again) and load(paths).status == "completed"
    again = run_cmd(paths, "--seed", "7")
    assert again.exit_code == 0 and "its status was completed" in text(again) and load(paths).status == "completed"


@pytest.mark.parametrize("make", [
    lambda p: p.write_text("{not json", encoding="utf-8"),
    lambda p: p.write_text(json.dumps({"kind": "evalharness.run_results", "schema_version": 99}), encoding="utf-8"),
    lambda p: p.mkdir(),
], ids=["corrupt", "newer-schema", "directory"])
def test_a_failed_result_is_also_refused_over_anything_else(paths, scripted, make):
    precalibrate(paths)
    paths.out.mkdir()
    make(paths.results)
    scripted.behaviour = lambda n, a: ConnectionError(CANARY) if n == 2 else None
    assert run_cmd(paths, "--seed", "7").exit_code == 1
    assert not any(i.calls for i in scripted.instances[1:])  # refused before any evaluator call


# --- F2: console errors carry no exception text --------------------------------------------

SECRETS = ("CANARY", "sk-canary", "https://secret.example/key", "/Users/jane", "model-said-this", "answer-text")
NASTY = "CANARY sk-canary https://secret.example/key /Users/jane model-said-this answer-text"


def assert_clean(result):
    out = result.output
    for secret in SECRETS:
        assert secret not in out, secret
    assert "Traceback" not in out
    assert "withheld" in text(result)


def test_calibration_failure_in_run_names_stage_category_type_and_reference_only(paths, scripted):
    scripted.behaviour = lambda n, a: TimeoutError(NASTY) if n == 3 else None
    result = run_cmd(paths, "--seed", "7", "--k-runs", "2")
    assert result.exit_code == 1
    assert_clean(result)
    assert f"calibration failed (evaluator_raised: TimeoutError) for reference '{DEMO[1].id}'" in text(result)  # calls 3-4 are the second answer
    assert not paths.cal.exists() and not paths.out.exists()  # a setup failure: no files at all


def test_calibration_failure_in_the_calibrate_command(paths, scripted):
    scripted.behaviour = lambda n, a: ConnectionError(NASTY) if n == 2 else None
    result = calibrate_cmd(paths, "--seed", "7", "--k-runs", "2")
    assert result.exit_code == 1
    assert_clean(result)
    assert "calibration failed (evaluator_raised: ConnectionError)" in text(result)
    assert not paths.cal.exists()


def test_invalid_output_is_not_quoted(paths, scripted):
    precalibrate(paths)

    def quote_the_model(n, answer):
        if n == 2:
            return EvalResult(answer_id="model-said-this https://secret.example/key", scores=tuple(
                CriterionScore(criterion=c, score=5.0) for c in ("understanding", "structure", "facts", "depth")))

    scripted.behaviour = quote_the_model
    result = run_cmd(paths, "--seed", "7")
    assert result.exit_code == 1
    assert_clean(result)
    assert "Experiment failed during reference_scoring (invalid_evaluator_output: InvalidEvaluatorOutput)" in text(result)


@pytest.mark.parametrize("call,stage", [(3, "reference_scoring"), (N_DEMO + 4, "variant_scoring")])
def test_scoring_failures_name_stage_ids_and_nothing_else(paths, scripted, call, stage):
    precalibrate(paths)
    scripted.behaviour = lambda n, a: RuntimeError(NASTY) if n == call else None
    result = run_cmd(paths, "--seed", "7")
    assert result.exit_code == 1
    assert_clean(result)
    out = text(result)
    assert f"Experiment failed during {stage} (evaluator_raised: RuntimeError) for reference '" in out
    if stage == "variant_scoring":
        assert ", perturbation '" in out
    assert "Error:" not in out  # no second, raw line


def test_perturbation_failure_is_not_quoted(paths, monkeypatch):
    monkeypatch.setattr(cli, "ALL_PERTURBATIONS", [*ALL_PERTURBATIONS[:2], Exploding(ValueError(NASTY))])
    result = run_cmd(paths, "--seed", "7", "--k-runs", "2")
    assert result.exit_code == 1
    assert_clean(result)
    assert "Experiment failed during perturbation_apply (perturbation_failed: ValueError)" in text(result)
    assert ", perturbation 'exploding'" in text(result)


def test_an_unexpected_exception_after_scoring_prints_its_type_only(paths, scripted, monkeypatch):
    def boom(*a, **k):
        local_secret = NASTY  # a local that a traceback with locals would show
        raise ZeroDivisionError(local_secret)

    monkeypatch.setattr(cli, "invariance_rate", boom)
    result = run_cmd(paths, "--seed", "7", "--k-runs", "2")
    assert result.exit_code == 1
    assert_clean(result)
    assert "unexpected ZeroDivisionError" in text(result)


def test_ordinary_setup_messages_are_kept_and_hold_no_environment_values(paths, tmp_path, monkeypatch):
    monkeypatch.setenv("EVALHARNESS_FAKE_SECRET", "env-secret-value-123")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    missing = run_cmd(paths, answers=tmp_path / "no-such-dir")
    assert missing.exit_code == 1 and "Answer directory not found" in text(missing)
    unknown = runner.invoke(cli.app, ["run", "--evaluator", "nope", "--report", str(paths.out),
                                      "--calibration-path", str(paths.cal)])
    assert unknown.exit_code == 1 and "Unknown evaluator: nope" in text(unknown)
    live = runner.invoke(cli.app, ["run", "--evaluator", "superkalam", "--report", str(paths.out),
                                   "--calibration-path", str(paths.cal)])
    assert live.exit_code == 1 and "requires ANTHROPIC_API_KEY" in text(live)  # names the variable, not a value
    for r in (missing, unknown, live):
        assert "env-secret-value-123" not in r.output and "Traceback" not in r.output


def test_keyboard_interrupt_and_system_exit_are_not_swallowed():
    def interrupt():
        raise KeyboardInterrupt

    def leave():
        raise SystemExit(3)

    with pytest.raises(KeyboardInterrupt):
        cli._handle_errors(interrupt)()
    with pytest.raises(SystemExit) as info:
        cli._handle_errors(leave)()
    assert info.value.code == 3


def test_the_original_exception_stays_chained_but_unprinted(paths, scripted):
    precalibrate(paths)
    scripted.behaviour = lambda n, a: ConnectionError(NASTY) if n == 3 else None
    with pytest.raises(typer.Exit) as info:
        run_direct(paths)
    assert info.value.exit_code == 1
    assert isinstance(info.value.__cause__, cli.EvaluatorFailed)


TRACEBACK_SCRIPT = """
import sys
from evalharness import cli
from evalharness.evaluators import fixture


class Boom(BaseException):  # not an Exception: it gets past every handler, like a real crash
    pass


def evaluate(self, answer):
    local_secret = "LOCALS-LEAK-CANARY"
    raise Boom()


{patch}
cli.app(["run", "--demo", "--report", sys.argv[1], "--calibration-path", sys.argv[2],
         "--seed", "7", "--k-runs", "2"])
"""


def _real_process(tmp_path, patch):
    script = tmp_path / "boom.py"
    script.write_text(TRACEBACK_SCRIPT.format(patch=patch), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parent.parent), "COLUMNS": "200"}
    return subprocess.run([sys.executable, "-B", str(script), str(tmp_path / "out"), str(tmp_path / "cal.json")],
                          capture_output=True, text=True, env=env, cwd=tmp_path)


def test_a_real_crash_prints_no_locals(tmp_path):
    done = _real_process(tmp_path, "fixture.FixtureEvaluator.evaluate = evaluate")
    assert done.returncode != 0
    both = done.stdout + done.stderr
    assert "Boom" in both  # a traceback was printed...
    assert "LOCALS-LEAK-CANARY" not in both  # ...without the frame's local variables


def test_typer_is_configured_not_to_show_locals():
    assert cli.app.pretty_exceptions_show_locals is False


def test_an_ordinary_exception_in_a_real_process_gives_one_line_and_no_traceback(tmp_path):
    patch = ('def boom(*a, **k):\n    local_secret = "LOCALS-LEAK-CANARY"\n    raise ZeroDivisionError(local_secret)\n\n'
             "cli.invariance_rate = boom")
    done = _real_process(tmp_path, patch)
    both = done.stdout + done.stderr
    assert done.returncode == 1
    assert "unexpected ZeroDivisionError" in " ".join(both.split())
    assert "LOCALS-LEAK-CANARY" not in both and "Traceback" not in both


# --- F4: Markdown failure after results were written -------------------------------------------

def test_markdown_failure_keeps_completed_results_and_exits_nonzero(paths, scripted, monkeypatch):
    seen = {}

    def broken(*a, **k):
        seen["results"] = paths.results.read_bytes()  # what was on disk when Markdown began
        raise OSError(28, NASTY)

    monkeypatch.setattr(cli, "emit_markdown", broken)
    result = run_cmd(paths, "--seed", "7", "--k-runs", "2")
    assert result.exit_code == 1
    assert_clean(result)
    out = text(result)
    assert "results.json was written" in out and "status: completed" in out
    assert "Markdown report could not be generated (OSError)" in out
    assert "report written" not in out
    assert paths.results.read_bytes() == seen["results"]  # unchanged
    res = load(paths)
    assert res.status == "completed" and res.verify_content_sha256() and res.metrics is not None
    assert not paths.report.exists()
    assert [p.name for p in paths.out.iterdir()] == ["results.json"]


def test_markdown_failure_chains_the_original_exception(paths, monkeypatch):
    original = OSError(28, NASTY)

    def broken(*a, **k):
        raise original

    monkeypatch.setattr(cli, "emit_markdown", broken)
    with pytest.raises(typer.Exit) as info:
        run_direct(paths)
    assert info.value.exit_code == 1 and info.value.__cause__ is original


# --- F5: bounded reads ---------------------------------------------------------------------------

def _valid_results(paths, scripted):
    run_cmd(paths, "--seed", "7", "--k-runs", "2")
    return paths.results.read_text(encoding="utf-8")


def test_the_limit_is_documented_and_generous():
    assert MAX_RESULTS_BYTES == 32 * 1024 * 1024
    # about 1 KiB per scored variant, so the limit holds tens of thousands of variants
    built = build_results(**run_pipeline(seed=7, n=N_DEMO))
    per_item = len(built.to_json().encode("utf-8")) / len(built.items)
    assert 500 < per_item < 2000 and MAX_RESULTS_BYTES / per_item > 10_000


def test_a_file_exactly_at_the_limit_is_still_read(paths, scripted, monkeypatch):
    raw = _valid_results(paths, scripted)
    monkeypatch.setattr(results_io, "MAX_RESULTS_BYTES", len(raw.encode("utf-8")))
    assert previous_results_status(paths.results) == "completed"


def test_a_file_one_byte_over_the_limit_is_refused_unread(paths, scripted, monkeypatch):
    raw = _valid_results(paths, scripted)
    monkeypatch.setattr(results_io, "MAX_RESULTS_BYTES", len(raw.encode("utf-8")) - 1)

    def must_not_parse(*a, **k):
        raise AssertionError("an oversized file was parsed")

    monkeypatch.setattr(results_io.RunResults, "from_json", must_not_parse)
    with pytest.raises(ValueError, match="larger than the .* limit"):
        previous_results_status(paths.results)


def test_a_huge_destination_is_refused_before_any_evaluator_call(paths, scripted):
    precalibrate(paths)
    paths.out.mkdir()
    with open(paths.results, "wb") as f:
        f.truncate(MAX_RESULTS_BYTES + 1)  # sparse: no real disk or memory is used
    result = run_cmd(paths, "--seed", "7")
    assert result.exit_code == 1 and "larger than the" in text(result)
    assert paths.results.stat().st_size == MAX_RESULTS_BYTES + 1  # untouched
    assert not any(i.calls for i in scripted.instances[1:])
    assert [p.name for p in paths.out.iterdir()] == ["results.json"]


def test_the_read_is_bounded_even_if_the_size_check_is_fooled(paths, monkeypatch):
    """A file that grows after the size check is still never read past the limit."""
    monkeypatch.setattr(results_io, "MAX_RESULTS_BYTES", 100)
    paths.out.mkdir()
    paths.results.write_bytes(b"x" * 500)
    monkeypatch.setattr(results_io.os, "fstat", lambda fd: type("S", (), {"st_size": 10})())
    reads = []
    real_open = open

    class Spy:
        def __init__(self, f): self.f = f
        def __enter__(self): self.f.__enter__(); return self
        def __exit__(self, *a): return self.f.__exit__(*a)
        def fileno(self): return self.f.fileno()
        def read(self, n=-1): reads.append(n); return self.f.read(n)

    monkeypatch.setattr(results_io, "open", lambda *a, **k: Spy(real_open(*a, **k)), raising=False)
    with pytest.raises(ValueError, match="larger than the"):
        previous_results_status(paths.results)
    assert reads == [101]  # one bounded read, never "everything"


def test_an_oversized_file_is_refused_without_reading_any_of_it(paths, monkeypatch):
    monkeypatch.setattr(results_io, "MAX_RESULTS_BYTES", 100)
    paths.out.mkdir()
    paths.results.write_bytes(b"x" * 101)
    reads = []
    real_open = open

    class Spy:
        def __init__(self, f): self.f = f
        def __enter__(self): self.f.__enter__(); return self
        def __exit__(self, *a): return self.f.__exit__(*a)
        def fileno(self): return self.f.fileno()
        def read(self, n=-1): reads.append(n); return self.f.read(n)

    monkeypatch.setattr(results_io, "open", lambda *a, **k: Spy(real_open(*a, **k)), raising=False)
    with pytest.raises(ValueError, match="larger than the"):
        previous_results_status(paths.results)
    assert reads == []  # refused on its size alone


def test_results_over_the_limit_are_not_written(paths, scripted, monkeypatch):
    run_cmd(paths, "--seed", "7", "--k-runs", "2")
    res = load(paths)
    paths.results.unlink()
    monkeypatch.setattr(results_io, "MAX_RESULTS_BYTES", 1000)
    with pytest.raises(ValueError, match="larger than the"):
        save_results(res, paths.results)
    assert not paths.results.exists()
    assert not [p for p in paths.out.iterdir() if p.name.endswith(".tmp")]
