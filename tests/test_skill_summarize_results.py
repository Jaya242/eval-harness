"""Tests for the skill's read-only results summary (scripts/summarize_results.py).

No test makes a network or evaluator call. Results files are built offline with the
fixture evaluator (the same helpers the results tests use) and written to tmp_path; a few
tests run the real script end to end from a working directory outside the skill.
"""
from __future__ import annotations

import ast
import builtins
import hashlib
import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from evalharness.fixtures.loader import load_demo_answers
from evalharness.metrics import SkippedVariant
from evalharness.results import (
    RunResults, build_results, content_payload, error_record_from_exception, hash_payload,
)
from evalharness.types import Answer
from tests.results_helpers import run_pipeline, synthetic_results

pytestmark = pytest.mark.skipif(os.name != "posix", reason="uses POSIX permissions, FIFOs and symlinks")

SKILL = Path(__file__).resolve().parents[1] / "skills" / "llm-evaluator-reliability-engineer"
SCRIPT = SKILL / "scripts" / "summarize_results.py"
CANARY = "CANARY-secret-7c1e5a-do-not-print"

_spec = importlib.util.spec_from_file_location("skill_summarize_results", SCRIPT)
sm = importlib.util.module_from_spec(_spec)
_previous_flag, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # no __pycache__ in the skill
try:
    _spec.loader.exec_module(sm)
finally:
    sys.dont_write_bytecode = _previous_flag

is_root = hasattr(os, "geteuid") and os.geteuid() == 0


# --- builders -----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def completed():
    return build_results(**run_pipeline())


def failed_from(answers=None, **kw):
    answers = list(answers) if answers is not None else load_demo_answers()[:3]
    probe = run_pipeline(answers=answers, **kw)
    target = (probe["results"][2].reference.id, probe["results"][2].perturbed.perturbation_name)
    return build_results(**run_pipeline(answers=answers, fail_variant=target, **kw))


def write(directory: Path, text: str, name: str = "results.json") -> Path:
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


def edited(results, mutate) -> str:
    data = json.loads(results.to_json())
    mutate(data)
    return json.dumps(data, indent=2)


def summarize(path) -> tuple[int, str]:
    code, lines = sm.summarize(str(path))
    return code, "\n".join(lines)


def run_script(*args, cwd, env=None, timeout=60):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True,
                          cwd=cwd, timeout=timeout, env=env)


def snapshot(root: Path) -> dict:
    state = {}
    for base, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            p = Path(base) / name
            st = p.lstat()
            digest = hashlib.sha256(p.read_bytes()).hexdigest() if stat.S_ISREG(st.st_mode) else None
            state[str(p.relative_to(root))] = (stat.S_IMODE(st.st_mode), st.st_size, st.st_mtime_ns, digest)
    return state


# --- a valid completed run ------------------------------------------------------------------

def test_completed_run_exit_0_and_stored_values(completed, tmp_path):
    path = write(tmp_path, completed.to_json())
    code, out = summarize(path)
    assert code == sm.EXIT_OK == 0
    assert "STATUS: COMPLETED" in out and "checksum matches" in out
    inv, reg = completed.metrics.invariance, completed.metrics.regression
    assert f"{inv.within_tolerance}/{inv.total} = {inv.rate:.1%}" in out
    assert f"{reg.precision:.1%}" in out and f"TP={reg.true_positives}" in out
    assert f"Content sha256: {completed.content_sha256}" in out
    assert completed.calibration.sha256 in out
    for p in completed.perturbations:
        assert p.name in out
    for c, nf in completed.calibration.noise_floor.items():
        assert f"{c}: sigma {nf.sigma:.4f}, epsilon {nf.epsilon:.4f}" in out
    assert f"Seed: {completed.run.seed.value} ({completed.run.seed.source})" in out
    assert out.rstrip().splitlines()[-1] != ""  # the CLI wrapper appends the exit code line


def test_main_prints_exit_code_last_and_returns_it(completed, tmp_path, capsys):
    path = write(tmp_path, completed.to_json())
    assert sm.main([str(path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "EvalHarness results summary - file: results.json"
    assert lines[-1] == "exit code 0"


def test_numbers_are_stored_values_not_recomputed(completed, tmp_path, monkeypatch):
    """The summary prints stored rates; replacing the stored rate would show in the output
    only if the record were changed, which the checksum forbids, so assert the source of
    the numbers instead: nothing in the script imports the metric functions."""
    imports = {n.module for n in ast.walk(ast.parse(SCRIPT.read_text())) if isinstance(n, ast.ImportFrom)}
    assert imports <= {"__future__", "evalharness.results", "evalharness.results_io"}


def test_loaded_calibration_is_labelled(tmp_path):
    from tests.results_helpers import EXECUTION
    execution = EXECUTION.model_copy(update={"calibration_source": "loaded"})
    res = build_results(**run_pipeline(execution=execution))
    code, out = summarize(write(tmp_path, res.to_json()))
    assert code == 0 and "loaded from an earlier calibration file" in out


def test_demo_and_fixture_are_not_presented_as_a_real_evaluator_audit(completed, tmp_path):
    _, out = summarize(write(tmp_path, completed.to_json()))
    assert "bundled demo answers (says nothing about your own answers)" in out
    assert "simulated" in out and "exercises the harness, not a real evaluator" in out


def test_undefined_metrics_print_na_and_warnings(tmp_path):
    grid = {"a": {"pres": "text_unchanged", "mut": "text_unchanged"},
            "b": {"pres": "identity_fallback: no_sentence", "mut": "text_unchanged"}}
    res = synthetic_results(grid)
    code, out = summarize(write(tmp_path, res.to_json()))
    assert code == 0  # valid and completed, though nothing was scored
    assert "Invariance rate: n/a" in out and "precision at recall 0.90: n/a" in out
    assert "Warning no_preserving_variants" in out and "Warning no_mutating_variants" in out
    assert "text_unchanged: 3" in out and "identity_fallback: no_sentence: 1" in out
    assert not re.search(r"\b(nan|inf|infinity)\b", out.lower())


def test_unachieved_target_is_stated_plainly(tmp_path):
    res = build_results(**run_pipeline())
    if res.metrics.regression.achieved_target:
        pytest.skip("this seed reaches the target")
    _, out = summarize(write(tmp_path, res.to_json()))
    assert "NOT achieved" in out and "Warning target_recall_unachieved" in out


# --- a failed run: never presented as a finding --------------------------------------------------

def test_failed_run_exit_1_and_no_findings(tmp_path):
    res = failed_from()
    code, out = summarize(write(tmp_path, res.to_json()))
    assert code == sm.EXIT_FAILED_RUN == 1
    assert "STATUS: FAILED" in out and "did NOT complete" in out and "no findings" in out
    for forbidden in ("STATUS: COMPLETED", "Headline metrics", "Invariance rate", "Regression precision",
                      "Noise floor", "Reading these numbers", "epsilon"):
        assert forbidden not in out
    e = res.errors[0]
    assert f"stage {e.stage}, category {e.category}, exception type {e.type}" in out
    assert e.description in out
    assert f"scored {res.summary.scored}" in out and f"not attempted {res.summary.not_attempted}" in out
    assert "earlier run" in out  # stale reports in the same directory are not this run's


def test_failed_run_never_prints_the_exception_message(tmp_path):
    res = failed_from(fail_exc=RuntimeError(f"api rejected key {CANARY}"))
    code, out = summarize(write(tmp_path, res.to_json()))
    assert code == 1 and CANARY not in out and "api rejected" not in out
    assert CANARY not in res.to_json()  # and the file never had it


def test_reference_scoring_failure_is_a_failed_run(tmp_path):
    from evalharness.results import error_record_from_exception
    kwargs = run_pipeline()
    answers = kwargs["references"]
    err = error_record_from_exception(RuntimeError("down"), stage="reference_scoring", reference_id=answers[1].id)
    evals = {answers[0].id: kwargs["reference_evals"][answers[0].id]}
    res = build_results(**{**kwargs, "reference_evals": evals, "results": [], "skipped": [],
                           "errors": [err], "invariance": None, "regression": None})
    code, out = summarize(write(tmp_path, res.to_json()))
    assert code == 1 and "1 of 3 reference answers scored" in out and "stage reference_scoring" in out


def test_many_errors_are_capped(tmp_path, monkeypatch):
    res = failed_from()
    clones = [res.errors[0]] * 12  # only the output cap is under test; render reads stored errors
    fake = res.model_copy(update={"errors": clones})
    lines = sm.render_failed(fake)
    assert sum(1 for line in lines if line.lstrip().startswith("stage ")) == sm.MAX_SHOWN_ERRORS
    assert any("7 more error(s) not shown" in line for line in lines)


def test_failed_run_with_a_bad_checksum_is_invalid_not_failed(tmp_path):
    res = failed_from()
    text = edited(res, lambda d: d["run"]["seed"].update(value=d["run"]["seed"]["value"] + 1))
    code, out = summarize(write(tmp_path, text))
    assert code == 5 and "STATUS" not in out and "stage " not in out


# --- tampering with a failed run's covered fields ----------------------------------------------

def reference_scoring_failed():
    """A valid failed record whose references are ['scored', 'error', 'not_attempted']."""
    kwargs = run_pipeline()
    answers = kwargs["references"]
    err = error_record_from_exception(RuntimeError("down"), stage="reference_scoring", reference_id=answers[1].id)
    evals = {answers[0].id: kwargs["reference_evals"][answers[0].id]}
    return build_results(**{**kwargs, "reference_evals": evals, "results": [], "skipped": [],
                            "errors": [err], "invariance": None, "regression": None})


def _swap_reference_statuses(d):
    """Move the failure from the second reference to the third: statuses and the error's reference_id."""
    ids = [ref["id"] for ref in d["references"]]
    d["references"][1]["status"], d["references"][2]["status"] = "not_attempted", "error"
    d["errors"][0]["reference_id"] = ids[2]


def _change_error_category(d):
    d["errors"][0].update(category="invalid_evaluator_output",
                          description="The evaluator returned output that failed validation.")


# (id, builder, mutate, expected exit). 5: the edit leaves a valid record, so only the checksum can
# catch it. 4: the project's cross-field validators reject the edit before the checksum is reached
# (every summary count and every reference status is derived from, and checked against, the items
# and errors), so there is no checksum-only tamper of those fields; the hash still changes.
FAILED_TAMPERS = [
    ("errors.type", failed_from, lambda d: d["errors"][0].update(type="OtherError"), 5),
    ("errors.category+description", failed_from, _change_error_category, 5),
    ("references.status (coherent swap)", reference_scoring_failed, _swap_reference_statuses, 5),
    ("references.status (lone flip)", failed_from, lambda d: d["references"][0].update(status="error"), 4),
    ("summary.scored", failed_from,
     lambda d: d["summary"].update(scored=d["summary"]["scored"] + 1), 4),
    ("summary.not_attempted", failed_from,
     lambda d: d["summary"].update(not_attempted=d["summary"]["not_attempted"] + 1), 4),
]


@pytest.mark.parametrize("name, build, mutate, expected", FAILED_TAMPERS, ids=[t[0] for t in FAILED_TAMPERS])
def test_tampering_with_a_failed_runs_covered_fields_changes_the_checksum_and_is_rejected(
        tmp_path, name, build, mutate, expected):
    res = build()
    assert res.status == "failed" and res.errors
    original_text = res.to_json()
    original = json.loads(original_text)
    # The fixture is valid and its stored checksum is the one the project's own API computes.
    assert RunResults.from_json(original_text).verify_content_sha256()
    assert hash_payload(content_payload(original)) == original["content_sha256"]
    assert summarize(write(tmp_path, original_text, "original.json"))[0] == 1  # accepted as a failed run
    tampered = json.loads(original_text)
    mutate(tampered)
    assert tampered != original
    # The covered field really is covered: the project's payload hash no longer matches the stored one.
    assert hash_payload(content_payload(tampered)) != tampered["content_sha256"]
    text = json.dumps(tampered, indent=2)
    if expected == 5:
        assert RunResults.from_json(text).verify_content_sha256() is False  # valid record, stale checksum
    else:
        with pytest.raises(ValidationError):
            RunResults.from_json(text)  # rejected by validation before any checksum comparison
    code, out = summarize(write(tmp_path, text))
    assert code == expected
    for shown in ("STATUS", "Progress:", "Recorded errors", "stage ", "Checksum-verified content"):
        assert shown not in out  # nothing from a tampered record is presented
    assert "No results are presented from this file" in out


def test_the_failed_tamper_cases_cover_errors_references_and_summary():
    kinds = {name.split(".")[0] for name, *_ in FAILED_TAMPERS}
    assert kinds == {"errors", "references", "summary"}
    assert any(expected == 5 for name, _, _, expected in FAILED_TAMPERS if name.startswith("errors"))
    assert any(expected == 5 for name, _, _, expected in FAILED_TAMPERS if name.startswith("references"))


# --- malformed, unsupported and tampered files --------------------------------------------------

def test_checksum_mismatch_exit_5_and_no_numbers(completed, tmp_path):
    text = edited(completed, lambda d: d["run"]["seed"].update(value=d["run"]["seed"]["value"] + 1))
    assert RunResults.from_json(text)  # it still loads: only the checksum catches it
    code, out = summarize(write(tmp_path, text))
    assert code == sm.EXIT_CHECKSUM == 5
    assert out.startswith("INVALID: the content checksum does not match")
    assert "Invariance" not in out and "Seed:" not in out and "STATUS" not in out


def test_execution_edits_are_outside_the_checksum_and_still_valid(completed, tmp_path):
    # execution is documented as volatile and excluded from the hash; the summary labels its fields
    # as stored facts, and 'Generated' is shown so a reader can match the run.
    text = edited(completed, lambda d: d["execution"].update(duration_seconds=9.0))
    code, out = summarize(write(tmp_path, text))
    assert code == 0 and "duration 9.0 s" in out


EXCLUDED_EDITS = {
    "generated_at": lambda d: d["execution"].update(generated_at="2001-02-03T04:05:06+00:00"),
    "duration_seconds": lambda d: d["execution"].update(duration_seconds=1234.5),
    "calibration_source": lambda d: d["execution"].update(calibration_source="loaded"),
    "evaluator_calls": lambda d: d["execution"].update(evaluator_calls={"calibration": 777, "reference_scoring": 888}),
    "harness_version": lambda d: d["experiment"].update(harness_version="9.8.7"),
    "python_version": lambda d: d["experiment"].update(python_version="3.99.1"),
}
EXCLUDED_TEXT = {
    "generated_at": "2001-02-03T04:05:06", "duration_seconds": "duration 1234.5 s",
    "calibration_source": "loaded from an earlier calibration file",
    "evaluator_calls": "calibration=777, reference_scoring=888 (total 1665)",
    "harness_version": "Harness version: 9.8.7", "python_version": "Python version: 3.99.1",
}
NOT_COVERED_HEADING = "Stored, NOT covered by the checksum"


def sections(out: str) -> tuple[str, str]:
    """(checksum-verified part, stored-only part) of a summary, split at the stored-only heading."""
    head, _, rest = out.partition(NOT_COVERED_HEADING)
    stored = rest.split("\n\n", 1)[0]
    return head, stored


@pytest.mark.parametrize("field", sorted(EXCLUDED_EDITS))
@pytest.mark.parametrize("kind", ["completed", "failed"])
def test_edits_outside_the_checksum_keep_it_valid_and_are_labelled_unverified(completed, tmp_path, field, kind):
    original = completed if kind == "completed" else failed_from()
    text = edited(original, EXCLUDED_EDITS[field])
    reloaded = RunResults.from_json(text)
    assert reloaded.verify_content_sha256()  # the checksum cannot see this edit...
    assert reloaded.content_sha256 == original.content_sha256
    code, out = summarize(write(tmp_path, text))
    assert code == (0 if kind == "completed" else 1)  # ...so the file is still accepted
    covered, stored = sections(out)
    assert EXCLUDED_TEXT[field] in stored  # ...and the edited value sits under the unverified heading
    assert EXCLUDED_TEXT[field] not in covered


def test_every_excluded_field_is_listed_under_the_unverified_heading_and_nothing_else_is(completed, tmp_path):
    out = summarize(write(tmp_path, completed.to_json()))[1]
    covered, stored = sections(out)
    for label in ("Calibration source:", "Evaluator calls recorded:", "Generated:", "Harness version:",
                  "Python version:", "duration"):
        assert label in stored and label not in covered
    for label in ("Evaluator:", "Seed:", "Calibration reference: sha256", "Rubric:", "Content sha256:", "Dataset:"):
        assert label in covered and label not in stored


def test_the_headline_says_what_the_checksum_does_and_does_not_cover(completed, tmp_path):
    first = summarize(write(tmp_path, completed.to_json()))[1].splitlines()[0]
    assert "content checksum matches" in first
    assert "Checksum-verified content" in first and "NOT covered" in first
    failed_first = summarize(write(tmp_path, failed_from().to_json(), "f.json"))[1].splitlines()[0]
    assert "does not cover" in failed_first and "NOT covered" in failed_first
    out = summarize(write(tmp_path, completed.to_json()))[1]
    assert "Checksum-verified content (covered by content_sha256)" in out
    assert "an edit to any of it would not be detected" in out


def test_a_sentence_says_everything_below_the_stored_block_is_checksum_covered(completed, tmp_path):
    for text, sentence, forbidden_before in (
        (completed.to_json(), sm.DERIVED_COMPLETED, ("Headline metrics", "Noise floor", "Per perturbation")),
        (failed_from().to_json(), sm.DERIVED_FAILED, ("Progress:", "Recorded errors")),
    ):
        out = summarize(write(tmp_path, text))[1]
        assert out.count(sentence) == 1 and "derived from checksum-covered content" in sentence
        before, after = out.split(sentence)
        assert "Stored, NOT covered by the checksum" in before  # it follows the stored-only block...
        assert before.rstrip().splitlines()[-1].startswith("  Harness version:")  # ...directly
        for heading in forbidden_before:  # and precedes every derived section
            assert heading not in before and heading in after
        assert "Stored, NOT covered by the checksum" not in after  # the stored-only block is not below it
    for word in ("metrics", "warnings", "perturbation summaries", "skipped-variant reasons"):
        assert word in sm.DERIVED_COMPLETED
    for sentence in (sm.DERIVED_COMPLETED, sm.DERIVED_FAILED):  # it must not claim the stored-only fields
        for word in ("execution", "provenance", "stored", "version", "timestamp", "duration", "calls"):
            assert word not in sentence.lower()


def test_the_derived_sentence_does_not_move_any_stored_only_field_below_it(completed, tmp_path):
    out = summarize(write(tmp_path, completed.to_json()))[1]
    _, after = out.split(sm.DERIVED_COMPLETED)
    for label in ("Generated:", "Harness version:", "Python version:", "Calibration source:",
                  "Evaluator calls recorded:"):
        assert label not in after


def test_excluded_fields_are_never_described_as_verified(completed, tmp_path):
    out = summarize(write(tmp_path, completed.to_json()))[1]
    _, stored = sections(out)
    for line in stored.splitlines()[1:]:
        assert "verified" not in line.lower() and "matches" not in line.lower()


def test_documentation_explains_the_checksum_scope():
    doc = " ".join(sm.__doc__.split())
    assert "EXCLUDES the whole ``execution`` block" in doc
    assert "``harness_version`` and ``python_version``" in doc
    assert "Stored, NOT covered by the checksum" in doc


def test_a_covered_edit_is_still_rejected_whatever_else_changes(completed, tmp_path):
    def both(d):
        EXCLUDED_EDITS["generated_at"](d)
        d["run"]["seed"].update(value=d["run"]["seed"]["value"] + 1)
    code, out = summarize(write(tmp_path, edited(completed, both)))
    assert code == 5 and "Generated" not in out


@pytest.mark.parametrize("content, fragment", [
    ('{"kind": "evalharness.run_results", "schema_version": 1', "not valid JSON"),
    ("not json at all " + CANARY, "not valid JSON"),
    ("[1, 2, 3]", "not a JSON object"),
    ('"just a string"', "not a JSON object"),
    ("{}", "kind does not match"),
    ('{"kind": "evalharness.calibration", "schema_version": 1}', "kind does not match"),
    ('{"kind": "evalharness.run_results", "schema_version": 1}', "fails this harness version's results validation"),
    ('{"kind": "evalharness.run_results", "schema_version": 1, "secret": "' + CANARY + '"}',
     "fails this harness version's results validation"),
    ('{"kind": "evalharness.run_results", "schema_version": NaN}', "fails this harness version's results validation"),
])
def test_malformed_files_exit_4_with_a_fixed_message(tmp_path, content, fragment):
    code, out = summarize(write(tmp_path, content))
    assert code == sm.EXIT_INVALID == 4
    assert fragment in out and CANARY not in out
    assert "Traceback" not in out and "ValidationError" not in out and "pydantic" not in out.lower()
    assert "No results are presented" in out


def test_newer_schema_is_named_as_such(completed, tmp_path):
    text = edited(completed, lambda d: d.update(schema_version=2))
    code, out = summarize(write(tmp_path, text))
    assert code == 4 and "newer than the 1 this harness supports" in out


def test_bool_schema_version_is_not_taken_as_a_number(tmp_path):
    code, out = summarize(write(tmp_path, '{"kind": "evalharness.run_results", "schema_version": true}'))
    assert code == 4 and "newer" not in out


def test_each_required_section_missing_is_invalid(completed, tmp_path):
    for key in ("summary", "experiment", "execution", "content_sha256", "items"):
        text = edited(completed, lambda d, key=key: d.pop(key))
        code, out = summarize(write(tmp_path, text))
        assert code == 4, key


def test_internally_inconsistent_content_is_invalid(completed, tmp_path):
    text = edited(completed, lambda d: d["summary"].update(scored=d["summary"]["scored"] + 1))
    code, out = summarize(write(tmp_path, text))
    assert code == 4 and "STATUS" not in out


def test_invalid_utf8_and_binary_are_refused(tmp_path):
    for payload in (b"\xff\xfe\x00{\x80", bytes(range(256)) * 4):
        path = tmp_path / "results.json"
        path.write_bytes(payload)
        code, out = summarize(path)
        assert code == 4 and "not valid UTF-8" in out


def test_empty_and_whitespace_files_exit_3(tmp_path):
    for content in ("", "  \n\t\n"):
        code, out = summarize(write(tmp_path, content))
        assert code == sm.EXIT_FILE == 3 and "empty" in out


def test_deeply_nested_json_does_not_crash(tmp_path):
    code, out = summarize(write(tmp_path, "[" * 200_000 + "]" * 200_000))
    assert code in (3, 4) and "Traceback" not in out


def test_oversized_file_is_refused_unread(completed, tmp_path, monkeypatch):
    path = write(tmp_path, completed.to_json())
    monkeypatch.setattr("evalharness.results_io.MAX_RESULTS_BYTES", path.stat().st_size - 1)
    code, out = summarize(path)
    assert code == 3 and "larger than the" in out and "was not read" in out


def test_file_at_the_limit_is_read(completed, tmp_path, monkeypatch):
    path = write(tmp_path, completed.to_json())
    monkeypatch.setattr("evalharness.results_io.MAX_RESULTS_BYTES", path.stat().st_size)
    assert summarize(path)[0] == 0


def test_real_limit_with_a_sparse_file_is_never_read(tmp_path):
    from evalharness.results_io import MAX_RESULTS_BYTES
    path = tmp_path / "results.json"
    with open(path, "wb") as f:
        f.truncate(MAX_RESULTS_BYTES + 1)
    code, out = summarize(path)
    assert code == 3 and "larger than the" in out


def test_a_file_that_grows_while_reading_is_still_bounded(tmp_path, monkeypatch):
    """The read is bounded by the limit even if fstat reported a small size."""
    path = write(tmp_path, "x" * 100)
    real_fstat = os.fstat
    monkeypatch.setattr(os, "fstat", lambda fd: type("S", (), {"st_mode": real_fstat(fd).st_mode, "st_size": 1})())
    with pytest.raises(sm.Refusal) as caught:
        sm.read_text(str(path), 50)
    assert caught.value.code == 3


def test_a_fifo_swapped_in_after_the_check_does_not_block(tmp_path, monkeypatch):
    """lstat says 'regular file' but a FIFO is there when the file is opened: O_NONBLOCK keeps the
    open from waiting for a writer, and the post-open fstat refuses it."""
    import threading
    fifo = tmp_path / "results.json"
    os.mkfifo(fifo)
    regular = os.lstat(write(tmp_path, "x", "plain.txt"))
    real_lstat = os.lstat
    monkeypatch.setattr(os, "lstat", lambda p, *a, **k: regular if str(p) == str(fifo) else real_lstat(p, *a, **k))
    outcome = []

    def attempt():
        try:
            sm.read_text(str(fifo), 1000)
        except sm.Refusal as refusal:
            outcome.append(refusal.code)

    worker = threading.Thread(target=attempt, daemon=True)
    worker.start()
    worker.join(10)
    assert not worker.is_alive(), "opening a FIFO blocked"
    assert outcome == [3]


def test_the_read_is_bounded_and_oversize_is_refused_before_any_read(tmp_path, monkeypatch):
    reads: list = []

    class FakeHandle:
        def __init__(self, size):
            self.size = size

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def fileno(self):
            return 0

        def read(self, n=-1):
            reads.append(n)
            return b"x" * (self.size if n < 0 else min(n, self.size))

    path = write(tmp_path, "x")
    monkeypatch.setattr(os, "fstat", lambda fd: type("S", (), {"st_mode": stat.S_IFREG, "st_size": 10})())
    monkeypatch.setattr(os, "fdopen", lambda fd, mode: (os.close(fd), FakeHandle(10_000))[1])
    with pytest.raises(sm.Refusal):
        sm.read_text(str(path), 100)
    assert reads == [101]  # asked for limit + 1 bytes, never an unbounded read
    reads.clear()
    monkeypatch.setattr(os, "fstat", lambda fd: type("S", (), {"st_mode": stat.S_IFREG, "st_size": 5000})())
    monkeypatch.setattr(os, "fdopen", lambda fd, mode: (os.close(fd), FakeHandle(10_000))[1])
    with pytest.raises(sm.Refusal):
        sm.read_text(str(path), 100)
    assert reads == []  # the stated size alone was enough to refuse; nothing was read


# --- paths ----------------------------------------------------------------------------------------

def test_missing_file_exit_3_without_leaking_the_path(tmp_path):
    missing = tmp_path / "nowhere" / "results.json"
    code, out = summarize(missing)
    assert code == 3 and "does not exist" in out
    assert str(tmp_path) not in out and "nowhere" not in out


def test_directory_is_refused_with_a_hint(tmp_path):
    code, out = summarize(tmp_path)
    assert code == 3 and "directory" in out and str(tmp_path) not in out


def test_symlink_is_refused_even_to_a_valid_file(completed, tmp_path):
    real = write(tmp_path, completed.to_json(), "real.json")
    link = tmp_path / "results.json"
    link.symlink_to(real)
    code, out = summarize(link)
    assert code == 3 and "symbolic link" in out and "STATUS" not in out
    dangling = tmp_path / "dangling.json"
    dangling.symlink_to(tmp_path / "gone.json")
    assert summarize(dangling)[0] == 3


def test_symlink_swapped_in_after_the_check_is_not_followed(completed, tmp_path, monkeypatch):
    real = write(tmp_path, completed.to_json(), "real.json")
    link = tmp_path / "results.json"
    write(tmp_path, "{}", "results.json")
    real_lstat = os.lstat

    swapped = []

    def swap_then_lstat(p, *a, **k):
        result = real_lstat(p, *a, **k)
        if str(p) == str(link) and not swapped:
            swapped.append(True)
            link.unlink()
            link.symlink_to(real)
        return result

    monkeypatch.setattr(os, "lstat", swap_then_lstat)
    code, out = summarize(link)
    assert code == 3 and "STATUS" not in out  # O_NOFOLLOW stopped the open


PARENT_LINK_TEXT = "A parent directory in the path is a symbolic link"


def make_linked_parent(tmp_path, completed):
    """real/results.json (valid) and alias -> real; returns the path through the alias."""
    (tmp_path / "real").mkdir()
    write(tmp_path / "real", completed.to_json())
    (tmp_path / "alias").symlink_to(tmp_path / "real")
    return tmp_path / "alias" / "results.json"


def test_a_symlinked_parent_directory_is_refused_absolute(completed, tmp_path):
    code, out = summarize(make_linked_parent(tmp_path, completed))
    assert code == 3 and PARENT_LINK_TEXT in out
    assert "STATUS" not in out and "No results are presented" in out
    assert str(tmp_path) not in out and "alias" not in out  # the message names no path component


def test_a_symlinked_parent_directory_is_refused_relative(completed, tmp_path):
    make_linked_parent(tmp_path, completed)
    done = run_script("alias/results.json", cwd=tmp_path)
    assert done.returncode == 3 and PARENT_LINK_TEXT in done.stdout and "STATUS" not in done.stdout


def test_a_symlink_in_the_middle_of_the_path_is_refused(completed, tmp_path):
    (tmp_path / "real" / "deeper").mkdir(parents=True)
    write(tmp_path / "real" / "deeper", completed.to_json())
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "mid").symlink_to(tmp_path / "real")
    code, out = summarize(tmp_path / "a" / "mid" / "deeper" / "results.json")
    assert code == 3 and PARENT_LINK_TEXT in out


def test_a_dangling_symlinked_parent_is_refused(tmp_path):
    (tmp_path / "dangling").symlink_to(tmp_path / "gone")
    code, out = summarize(tmp_path / "dangling" / "results.json")
    assert code == 3 and "STATUS" not in out


def test_a_parent_that_is_a_regular_file_is_refused_cleanly(tmp_path):
    write(tmp_path, "x", "afile")
    code, out = summarize(tmp_path / "afile" / "results.json")
    assert code == 3 and "STATUS" not in out


def test_the_final_component_symlink_keeps_its_own_message(completed, tmp_path):
    real = write(tmp_path, completed.to_json(), "real.json")
    (tmp_path / "results.json").symlink_to(real)
    code, out = summarize(tmp_path / "results.json")
    assert code == 3 and "EvalHarness never writes one" in out and PARENT_LINK_TEXT not in out


def test_ordinary_nested_relative_and_absolute_paths_still_work(completed, tmp_path):
    nested = tmp_path / "runs" / "audit-1"
    nested.mkdir(parents=True)
    write(nested, completed.to_json())
    assert summarize(nested / "results.json")[0] == 0
    assert summarize(str(nested) + "/./results.json")[0] == 0
    assert summarize(str(nested.parent) + "/audit-1/../audit-1/results.json")[0] == 0
    for relative in ("runs/audit-1/results.json", "./runs/audit-1/results.json",
                     "runs/../runs/audit-1/results.json"):
        assert run_script(relative, cwd=tmp_path).returncode == 0, relative
    assert run_script("../audit-1/results.json", cwd=nested.parent / "audit-1").returncode == 0


def test_symlinks_at_or_above_the_working_directory_are_not_examined(completed, tmp_path):
    """Only components of the path you typed count: a working directory reached through a symlink is fine."""
    (tmp_path / "real" / "sub").mkdir(parents=True)
    write(tmp_path / "real" / "sub", completed.to_json())
    (tmp_path / "alias").symlink_to(tmp_path / "real")
    assert run_script("sub/results.json", cwd=tmp_path / "alias").returncode == 0


needs_macos_alias = pytest.mark.skipif(
    not (os.path.islink("/var") and os.path.realpath("/var") == "/private/var"), reason="macOS /var alias only")


@needs_macos_alias
def test_the_macos_root_aliases_are_tolerated_but_a_real_symlink_beneath_them_is_not(completed, tmp_path):
    assert str(tmp_path).startswith("/private/var/")
    via_alias = Path(str(tmp_path)[len("/private"):])  # /var/folders/... -> /private/var/folders/...
    nested = tmp_path / "runs"
    nested.mkdir()
    write(nested, completed.to_json())
    assert summarize(via_alias / "runs" / "results.json")[0] == 0
    (tmp_path / "alias").symlink_to(nested)
    code, out = summarize(via_alias / "alias" / "results.json")
    assert code == 3 and PARENT_LINK_TEXT in out


@needs_macos_alias
def test_the_fallback_also_tolerates_the_macos_aliases_but_not_a_real_symlink_beneath_them(completed, tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "_SECURE_WALK", False)
    via_alias = Path(str(tmp_path)[len("/private"):])
    nested = tmp_path / "runs"
    nested.mkdir()
    write(nested, completed.to_json())
    assert summarize(via_alias / "runs" / "results.json")[0] == 0
    (tmp_path / "alias").symlink_to(nested)
    assert summarize(via_alias / "alias" / "results.json")[0] == 3


@pytest.mark.parametrize("name, link_text, expected", [
    ("tmp", "private/tmp", True), ("var", "private/var", True), ("etc", "private/etc", True),
    ("tmp", "/private/tmp", True),
    ("tmp", "private/other", False), ("tmp", "private/var", False), ("tmp", "/elsewhere/tmp", False),
    ("tmp", "../private/tmp", False), ("tmp", "./private/tmp", False), ("tmp", "private/tmp/", False),
    ("tmp", "private/tmp/../x", False), ("tmp", "", False),
    ("home", "private/home", False), ("usr", "private/usr", False), ("private", "private/private", False),
])
def test_only_the_exact_private_alias_shape_for_three_names_is_exempt(monkeypatch, name, link_text, expected):
    monkeypatch.setattr(os, "readlink", lambda path, dir_fd=None: link_text)
    assert sm._is_system_alias(name) is expected
    assert sm._is_system_alias(name, 5) is expected


def test_a_name_that_is_not_a_symlink_is_not_an_alias(monkeypatch):
    def not_a_link(path, dir_fd=None):
        raise OSError(22, "Invalid argument")
    monkeypatch.setattr(os, "readlink", not_a_link)
    assert not any(sm._is_system_alias(name) for name in sm._ALIAS_NAMES)


def test_the_exempt_names_are_exactly_three():
    assert sm._ALIAS_NAMES == ("tmp", "var", "etc")


@pytest.fixture
def fake_root(tmp_path, monkeypatch):
    """A root with the macOS layout: real private/{tmp,var,etc} and root-level symlinks to them."""
    root = tmp_path / "fakeroot"
    for name in ("tmp", "var", "etc"):
        (root / "private" / name).mkdir(parents=True)
        (root / name).symlink_to(f"private/{name}")
    write(root / "private" / "tmp", "CANONICAL", "results.json")
    (tmp_path / "elsewhere").mkdir()
    write(tmp_path / "elsewhere", "ELSEWHERE", "results.json")
    monkeypatch.setattr(sm, "_ROOT", str(root))
    return root


def read_fd(fd) -> str:
    with os.fdopen(fd, "rb") as handle:
        return handle.read().decode()


def open_descriptors() -> int:
    return len(os.listdir("/dev/fd"))


needs_dev_fd = pytest.mark.skipif(not os.path.isdir("/dev/fd"), reason="needs /dev/fd to count descriptors")


def test_the_alias_exception_opens_the_canonical_directory_and_never_the_alias(fake_root, monkeypatch):
    calls, real_open = [], os.open

    def recording_open(name, flags, *args, **kwargs):
        try:
            fd = real_open(name, flags, *args, **kwargs)
        except OSError:
            calls.append((name, flags, kwargs.get("dir_fd"), None))
            raise
        calls.append((name, flags, kwargs.get("dir_fd"), fd))
        return fd

    monkeypatch.setattr(os, "open", recording_open)
    fd = sm._open_without_following("/tmp/results.json")
    assert read_fd(fd) == "CANONICAL"
    root_fd = calls[0][3]
    by_step = [(name, dir_fd) for name, _, dir_fd, _ in calls[1:]]
    assert [name for name, _ in by_step] == ["tmp", "private", "tmp", "results.json"]
    private_fd = next(fd_ for name, _, _, fd_ in calls if name == "private")
    assert by_step[0][1] == root_fd and by_step[1][1] == root_fd and by_step[2][1] == private_fd
    # The alias in the root directory was attempted once, refused, and never opened successfully.
    assert [ok for name, _, dir_fd, ok in calls if name == "tmp" and dir_fd == root_fd] == [None]
    # Every component open refuses symlinks, including both steps of the canonical open.
    assert all(flags & os.O_NOFOLLOW for _, flags, dir_fd, _ in calls if dir_fd is not None)
    assert all(flags & os.O_DIRECTORY for name, flags, _, _ in calls if name in ("tmp", "private"))


def test_the_alias_text_is_checked_without_following_it(fake_root, monkeypatch):
    seen = []
    real_readlink = os.readlink

    def recording_readlink(path, dir_fd=None):
        seen.append((path, dir_fd))
        return real_readlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "readlink", recording_readlink)
    read_fd(sm._open_without_following("/tmp/results.json"))
    assert seen == [("tmp", seen[0][1])] and seen[0][1] is not None  # relative to the root descriptor


def test_retargeting_the_alias_after_the_check_cannot_redirect_the_read(fake_root, tmp_path, monkeypatch):
    real_readlink = os.readlink

    def readlink_then_retarget(path, dir_fd=None):
        text = real_readlink(path, dir_fd=dir_fd)
        (fake_root / "tmp").unlink()
        (fake_root / "tmp").symlink_to(tmp_path / "elsewhere")  # now points at a different directory
        return text

    monkeypatch.setattr(os, "readlink", readlink_then_retarget)
    assert read_fd(sm._open_without_following("/tmp/results.json")) == "CANONICAL"
    assert os.path.realpath(fake_root / "tmp") == str(tmp_path / "elsewhere")  # the swap really happened


def test_the_absolute_form_of_the_alias_text_is_accepted_and_still_not_followed(fake_root):
    (fake_root / "tmp").unlink()
    (fake_root / "tmp").symlink_to("/private/tmp")  # absolute text; resolved against the REAL root, never followed
    assert read_fd(sm._open_without_following("/tmp/results.json")) == "CANONICAL"


@pytest.mark.parametrize("link_text", ["private/other", "private/var", "../private/tmp", "./private/tmp",
                                       "private/tmp/", "ELSEWHERE_DIR"])
def test_an_alias_that_does_not_point_at_its_private_twin_is_an_ordinary_refused_symlink(
        fake_root, tmp_path, link_text):
    (fake_root / "private" / "other").mkdir()
    write(fake_root / "private" / "other", "OTHER", "results.json")
    target = str(tmp_path / "elsewhere") if link_text == "ELSEWHERE_DIR" else link_text
    (fake_root / "tmp").unlink()
    (fake_root / "tmp").symlink_to(target)
    with pytest.raises(sm.Refusal) as caught:
        sm._open_without_following("/tmp/results.json")
    assert caught.value.code == 3 and caught.value.message == sm._PARENT_SYMLINK


@pytest.mark.parametrize("name", ["home", "usr", "opt", "private"])
def test_other_root_level_symlinks_are_never_exempt_even_with_the_same_shape(fake_root, name):
    if name != "private":
        (fake_root / "private" / name).mkdir()
        (fake_root / name).symlink_to(f"private/{name}")
        write(fake_root / "private" / name, "X", "results.json")
        path = f"/{name}/results.json"
    else:
        path = "/private/tmp/results.json"
        (fake_root / "private").rename(fake_root / "real_private")
        (fake_root / "private").symlink_to("real_private")
    with pytest.raises(sm.Refusal) as caught:
        sm._open_without_following(path)
    assert caught.value.code == 3


def test_a_private_directory_that_is_itself_a_symlink_is_refused(fake_root, tmp_path):
    (fake_root / "private").rename(fake_root / "real_private")
    (fake_root / "private").symlink_to("real_private")
    with pytest.raises(sm.Refusal) as caught:
        sm._open_without_following("/tmp/results.json")
    assert caught.value.code == 3


def test_the_alias_exemption_applies_only_to_the_first_component_of_an_absolute_path(fake_root):
    (fake_root / "x").mkdir()
    (fake_root / "x" / "tmp").symlink_to("private/tmp")  # same name and link text, but not at the root
    with pytest.raises(sm.Refusal) as caught:
        sm._open_without_following("/x/tmp/results.json")
    assert caught.value.code == 3 and caught.value.message == sm._PARENT_SYMLINK


def test_the_alias_exemption_never_applies_to_the_final_component(fake_root):
    """/tmp itself is a symlink, not a results file: the walk refuses it as a symlink, whatever read_text did first."""
    with pytest.raises(sm.Refusal) as caught:
        sm._open_without_following("/tmp")
    assert caught.value.code == 3 and "EvalHarness never writes one" in caught.value.message


def test_a_relative_path_through_a_symlink_named_like_an_alias_is_refused(tmp_path):
    (tmp_path / "private" / "tmp").mkdir(parents=True)
    write(tmp_path / "private" / "tmp", "X", "results.json")
    (tmp_path / "tmp").symlink_to("private/tmp")
    done = run_script("tmp/results.json", cwd=tmp_path)
    assert done.returncode == 3 and PARENT_LINK_TEXT in done.stdout


@needs_dev_fd
def test_no_descriptor_leaks_on_success_or_on_any_failure(fake_root, tmp_path, monkeypatch):
    (fake_root / "plain").mkdir()
    write(fake_root / "plain", "PLAIN", "results.json")
    (fake_root / "viahome").symlink_to("plain")
    (fake_root / "plain" / "afile").write_text("x")
    cases = {
        "alias ok": "/tmp/results.json", "ordinary ok": "/plain/results.json",
        "parent symlink": "/viahome/results.json", "missing file": "/plain/missing.json",
        "missing parent": "/nowhere/results.json", "parent is a file": "/plain/afile/results.json",
        "final is a directory": "/plain",
    }
    for label, path in cases.items():
        before = open_descriptors()
        try:
            fd = sm._open_without_following(path)
        except sm.Refusal:
            pass
        else:
            os.close(fd)
        assert open_descriptors() == before, label
    # A failure injected after the "private" descriptor is open: the second step of the canonical open.
    real_open, count = os.open, []

    def fail_second_tmp(name, flags, *args, **kwargs):
        if name == "tmp":
            count.append(1)
            if len(count) == 2:  # 1 = the refused alias attempt, 2 = /private/tmp under the private fd
                raise PermissionError(13, "denied")
        return real_open(name, flags, *args, **kwargs)

    before = open_descriptors()
    monkeypatch.setattr(os, "open", fail_second_tmp)
    with pytest.raises(sm.Refusal):
        sm._open_without_following("/tmp/results.json")
    monkeypatch.undo()
    assert len(count) == 2 and open_descriptors() == before


@needs_dev_fd
def test_end_to_end_runs_leave_no_descriptor_open(completed, tmp_path):
    before = open_descriptors()
    assert summarize(write(tmp_path, completed.to_json()))[0] == 0
    assert summarize(tmp_path / "missing.json")[0] == 3
    assert summarize(make_linked_parent(tmp_path, completed))[0] == 3
    assert open_descriptors() == before


@needs_macos_alias
def test_the_real_macos_alias_is_opened_through_private_not_through_the_alias(completed, tmp_path, monkeypatch):
    nested = tmp_path / "runs"
    nested.mkdir()
    write(nested, completed.to_json())
    via_alias = Path(str(tmp_path)[len("/private"):]) / "runs" / "results.json"
    calls, real_open = [], os.open

    def recording_open(name, flags, *args, **kwargs):
        try:
            fd = real_open(name, flags, *args, **kwargs)
        except OSError:
            calls.append((name, kwargs.get("dir_fd"), None))
            raise
        calls.append((name, kwargs.get("dir_fd"), fd))
        return fd

    monkeypatch.setattr(os, "open", recording_open)
    assert summarize(via_alias)[0] == 0
    root_fd = calls[0][2]
    assert [ok for name, dir_fd, ok in calls if name == "var" and dir_fd == root_fd] == [None]  # refused, never opened
    private_fd = next(ok for name, _, ok in calls if name == "private")
    assert any(name == "var" and dir_fd == private_fd and ok is not None for name, dir_fd, ok in calls)


def test_a_parent_swapped_for_a_symlink_after_the_check_is_not_followed(completed, tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    target = write(parent, completed.to_json())
    moved = tmp_path / "moved"
    real_lstat, swapped = os.lstat, []

    def swap_then_lstat(path, *args, **kwargs):
        result = real_lstat(path, *args, **kwargs)
        if str(path) == str(target) and not swapped:
            swapped.append(True)
            parent.rename(moved)  # a real directory becomes a symlink to the same content
            parent.symlink_to(moved)
        return result

    monkeypatch.setattr(os, "lstat", swap_then_lstat)
    code, out = summarize(target)
    assert swapped and code == 3 and PARENT_LINK_TEXT in out and "STATUS" not in out


def test_every_component_is_opened_relative_to_the_previous_one_without_following(completed, tmp_path, monkeypatch):
    nested = tmp_path / "x" / "y"
    nested.mkdir(parents=True)
    path = write(nested, completed.to_json())
    calls, real_open = [], os.open

    def recording_open(name, flags, *args, **kwargs):
        calls.append((name, flags, kwargs.get("dir_fd")))
        return real_open(name, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", recording_open)
    assert summarize(path)[0] == 0
    start, *components = calls
    assert start[2] is None and start[1] & os.O_DIRECTORY and start[0] == os.sep  # the root, no path in one call
    names = [name for name, _, _ in components]
    assert names[-3:] == ["x", "y", "results.json"]
    for name, flags, dir_fd in components:
        assert dir_fd is not None and flags & os.O_NOFOLLOW and "/" not in name
    assert components[-1][1] & os.O_NONBLOCK and not components[-1][1] & os.O_DIRECTORY
    assert all(flags & os.O_DIRECTORY for _, flags, _ in components[:-1])


def test_the_fallback_without_dir_fd_still_refuses_symlinks_but_says_it_has_a_window(completed, tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "_SECURE_WALK", False)
    code, out = summarize(make_linked_parent(tmp_path, completed))
    assert code == 3 and PARENT_LINK_TEXT in out
    real = write(tmp_path, completed.to_json(), "real.json")
    (tmp_path / "results.json").symlink_to(real)
    assert summarize(tmp_path / "results.json")[0] == 3
    ok = write(tmp_path / "real", completed.to_json(), "plain.json")
    assert summarize(ok)[0] == 0
    doc = " ".join(sm.__doc__.split())
    assert "check-then-open window" in doc and "protects only against a symlink that exists when the check runs" in doc


def test_documentation_wording_about_environment_network_and_local_paths_is_accurate():
    doc = " ".join(sm.__doc__.split())
    assert "does not explicitly read environment variables or make network or evaluator calls" in doc
    assert "libraries it imports may read the environment on their own" in doc
    for overclaim in ("never reads the environment", "cannot see a credential", "and no local path",
                      "contains no raw answers (the file has none), no environment values and no local path"):
        assert overclaim not in doc, overclaim
    assert "does NOT guarantee that no local path appears" in doc
    assert "an extensionless relative path can remain visible" in doc
    assert "a relative path with no extension" in doc  # the detailed limit is still stated
    assert "filtered heuristically" in doc


def test_documentation_describes_the_alias_mechanism_and_what_it_does_not_promise():
    doc = " ".join(sm.__doc__.split())
    for fragment in ("read without following it", "exactly ``private/<name>``", "the alias itself is never opened",
                     "opened directly with ``O_NOFOLLOW``", "it reads the canonical ``/private/<name>`` either way"):
        assert fragment in doc, fragment
    assert "realpath" not in doc


def test_documentation_states_the_file_safety_scope_and_its_limits():
    doc = " ".join(sm.__doc__.split())
    for fragment in ("no symlink is followed anywhere in the path you type", "relative to the previous one",
                     "O_NOFOLLOW", "the working directory and its ancestors are not examined",
                     "``/tmp``, ``/var`` and ``/etc``", "hard links, bind mounts or a file replaced by another regular file"):
        assert fragment in doc, fragment


def test_fifo_is_refused_and_does_not_block(tmp_path):
    fifo = tmp_path / "results.json"
    os.mkfifo(fifo)
    done = run_script(fifo, cwd=tmp_path, timeout=20)
    assert done.returncode == 3 and "not a regular file" in done.stdout


@pytest.mark.skipif(is_root, reason="root can read anything")
def test_unreadable_file_exit_3(completed, tmp_path):
    path = write(tmp_path, completed.to_json())
    path.chmod(0)
    try:
        code, out = summarize(path)
    finally:
        path.chmod(0o644)
    assert code == 3 and "permissions" in out and str(tmp_path) not in out


def test_nul_in_path_is_a_clean_refusal():
    code, out = summarize("results\x00.json")
    assert code == 3 and "cannot be used" in out


def test_relative_path_unicode_and_spaces(completed, tmp_path):
    folder = tmp_path / "run ünï 1"
    folder.mkdir()
    write(folder, completed.to_json())
    done = run_script("run ünï 1/results.json", cwd=tmp_path)
    assert done.returncode == 0 and "STATUS: COMPLETED" in done.stdout


def test_only_the_base_name_is_shown(completed, tmp_path):
    folder = tmp_path / "private-project-name"
    folder.mkdir()
    path = write(folder, completed.to_json(), "my results.json")
    done = run_script(path, cwd=tmp_path)
    assert done.returncode == 0
    assert "file: my results.json" in done.stdout
    assert str(tmp_path) not in done.stdout and "private-project-name" not in done.stdout
    assert str(tmp_path) not in done.stderr


def test_usage_errors_exit_2(tmp_path):
    assert run_script(cwd=tmp_path).returncode == 2
    assert run_script("a.json", "b.json", cwd=tmp_path).returncode == 2
    assert run_script("--no-such-flag", cwd=tmp_path).returncode == 2


def test_help_documents_every_exit_code(tmp_path):
    done = run_script("--help", cwd=tmp_path)
    assert done.returncode == 0
    for fragment in ("0 completed and verified", "1 failed run", "2 usage", "3 file unusable",
                     "4 invalid or unsupported content", "5 checksum mismatch", "6 evalharness not importable"):
        assert fragment in " ".join(done.stdout.split())
    doc = " ".join(sm.__doc__.split())
    for code in range(7):
        assert re.search(rf"\b{code}\s+\S", doc)
    assert sorted({sm.EXIT_OK, sm.EXIT_FAILED_RUN, sm.EXIT_USAGE, sm.EXIT_FILE, sm.EXIT_INVALID,
                   sm.EXIT_CHECKSUM, sm.EXIT_IMPORT}) == list(range(7))


# --- no bypass of the project's validation ------------------------------------------------------------

def test_validation_goes_through_run_results_from_json(completed, tmp_path, monkeypatch):
    path = write(tmp_path, completed.to_json())

    def refuse(cls, text):
        raise ValueError(CANARY)

    monkeypatch.setattr(RunResults, "from_json", classmethod(refuse))
    code, out = summarize(path)
    assert code == 4 and CANARY not in out and "STATUS" not in out


def test_checksum_goes_through_verify_content_sha256(completed, tmp_path, monkeypatch):
    path = write(tmp_path, completed.to_json())
    monkeypatch.setattr(RunResults, "verify_content_sha256", lambda self: False)
    code, out = summarize(path)
    assert code == 5 and "Invariance" not in out
    monkeypatch.setattr(RunResults, "verify_content_sha256", lambda self: (_ for _ in ()).throw(RuntimeError(CANARY)))
    code, out = summarize(path)
    assert code == 5 and CANARY not in out


def test_import_failure_exit_6(completed, tmp_path, monkeypatch):
    path = write(tmp_path, completed.to_json())
    real_import = builtins.__import__

    def blocked(name, *a, **k):
        if name.startswith("evalharness"):
            raise ImportError(CANARY)
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", blocked)
    code, out = summarize(path)
    monkeypatch.undo()
    assert code == sm.EXIT_IMPORT == 6 and CANARY not in out and "Python of the environment" in out


# --- privacy ----------------------------------------------------------------------------------------------

def test_no_raw_answer_text_in_the_output(completed, tmp_path):
    code, out = summarize(write(tmp_path, completed.to_json()))
    failed_code, failed_out = summarize(write(tmp_path, failed_from().to_json(), "failed.json"))
    for answer in load_demo_answers():
        for sentence in re.split(r"(?<=[.!?])\s+", answer.text):
            if len(sentence) > 25:
                assert sentence not in out and sentence not in failed_out


def test_output_is_ascii_and_escapes_hostile_stored_ids(tmp_path):
    base = load_demo_answers()[:3]
    hostile = ["a\x1b[31m\nINJECT: ok", "\u202ename\u2066", base[2].id]
    answers = [Answer(id=i, text=a.text) for i, a in zip(hostile, base)]
    res = failed_from(answers=answers)
    code, out = summarize(write(tmp_path, res.to_json()))
    assert code == 1
    assert out.isascii()
    assert "\x1b" not in out and "\u202e" not in out
    assert "\nINJECT" not in out  # the newline was escaped, so it cannot start a fake output line
    assert not any(line.startswith("INJECT") for line in out.splitlines())


@pytest.mark.parametrize("value", ["/Users/someone/private/key.pem", "C:\\Users\\x\\secret", "~/models/x",
                                   "see ../../etc/passwd", "path=/var/lib/x", "a\\b"])
def test_path_like_values_are_hidden(value):
    assert sm.safe(value) == "<path-like value hidden>"


@pytest.mark.parametrize("value", [
    "claude-sonnet-5-5", "org/model-v2", "meta-llama/Llama-3.1-8B-Instruct",
    "accounts/fireworks/models/llama-v3p1-70b-instruct", "openai/gpt-oss-20b:latest", "n/a", "and/or", "1/2",
    "gpt-4.1", "anthropic.claude-3-5-sonnet-20241022-v2:0", "fixture", "1.2.3", "a b c", "understanding"])
def test_ordinary_labels_are_kept(value):
    assert sm.safe(value) == value


@pytest.mark.parametrize("value", [
    "private-project/results/key.txt", "data/answers/a1.json", "configs/prod.yaml", "notes/todo.md",
    "Users/someone/work", "home/me/answers", "./relative/dir", "x/.ssh/id_rsa", ".hidden/file", "up/../out",
    "see private-project/results/key.txt", "path=configs/prod.yaml", "(data/answers/a1.json)",
    "file:///etc/hosts", "https://example.com/x", "dir\\sub", "certs/server.pem", "backup/data.tar.gz",
])
def test_relative_and_embedded_path_like_values_are_hidden(value):
    assert sm.safe(value) == "<path-like value hidden>"
    assert sm.looks_like_path(value)


@pytest.mark.parametrize("value", ["private-project/results", "dir/sub", "team/project-a/answers"])
def test_known_limit_extensionless_relative_paths_are_shown_not_claimed_hidden(value):
    """Documented gap: these cannot be told from a model id such as org/model-v2."""
    assert sm.safe(value) == value
    assert "relative path with no file extension" in sm.LABELS_NOTICE
    assert "a relative path with no extension" in " ".join(sm.__doc__.split())


def test_the_limitation_is_in_the_output_of_completed_and_failed_runs(completed, tmp_path):
    for text in (completed.to_json(), failed_from().to_json()):
        out = summarize(write(tmp_path, text))[1]
        assert "relative path with no file extension" in out and "review labels before sharing" in out
        assert "org/model-v2" in out


def test_path_like_reference_ids_and_names_are_hidden_end_to_end(tmp_path):
    base = load_demo_answers()[:3]
    ids = ["private-project/results/key.txt", "dir/sub", base[2].id]
    res = failed_from(answers=[Answer(id=i, text=a.text) for i, a in zip(ids, base)])
    out = summarize(write(tmp_path, res.to_json()))[1]
    assert res.errors[0].reference_id == ids[0]  # the failing reference is the path-like one
    assert "private-project" not in out and "key.txt" not in out
    assert "reference <path-like value hidden>" in out


def test_a_slash_containing_identity_label_survives_end_to_end(completed, tmp_path):
    res = completed.model_copy(update={"experiment": completed.experiment.model_copy(
        update={"evaluator_identity": {"model_id": "meta-llama/Llama-3.1-8B-Instruct"}})})
    out = "\n".join(sm.render_completed(res))
    assert "identity model_id: meta-llama/Llama-3.1-8B-Instruct" in out


@pytest.mark.parametrize("value", [
    "https://example.com/private", "http://example.com", "HTTPS://EXAMPLE.COM/X", "http://user:pw@host:8080/p?q=1#f",
    "see https://example.com/private for details", "(https://example.com/a)", "url=https://example.com/a,next",
    "[link](https://example.com/a)", "<https://example.com/a>", "https:example.com", "https:/example.com/x",
    "https%3A%2F%2Fexample.com%2Fprivate", "HTTPS%3a//example.com", "www.example.com/private",
    "visit www.example.org now", "a;http://h/x;b",
])
def test_http_and_https_urls_are_hidden_standalone_and_embedded(value):
    assert sm.looks_like_path(value) and sm.safe(value) == "<path-like value hidden>"


@pytest.mark.parametrize("value", [
    "org/model-v2", "meta-llama/Llama-3.1-8B-Instruct", "accounts/fireworks/models/llama-v3p1-70b-instruct",
    "httpserver/model-v1", "https-proxy-v2", "show-www-v2", "anthropic.claude-3-5-sonnet-20241022-v2:0",
    "gpt-4:latest", "http", "the web", "openai/gpt-oss-20b:latest",
])
def test_url_detection_keeps_legitimate_labels_readable(value):
    assert sm.safe(value) == value


def test_url_contents_never_reach_the_rendered_output(completed, tmp_path):
    secret_host, secret_path = "example.com", "private-secret-path"
    base = load_demo_answers()[:3]
    ids = [f"https://{secret_host}/{secret_path}", f"ref http://{secret_host}/{secret_path} end", base[2].id]
    failed = failed_from(answers=[Answer(id=i, text=a.text) for i, a in zip(ids, base)])
    failed_out = summarize(write(tmp_path, failed.to_json()))[1]
    assert failed.errors[0].reference_id == ids[0]
    experiment = completed.experiment.model_copy(update={"evaluator_identity": {
        "endpoint": f"https://{secret_host}/{secret_path}", "model_id": "org/model-v2"}})
    rubric = completed.rubric.model_copy(update={"name": f"see https://{secret_host}/{secret_path}"})
    tampered = completed.model_copy(update={"experiment": experiment, "rubric": rubric})
    completed_out = "\n".join(sm.render_completed(tampered))
    for out in (failed_out, completed_out):
        assert secret_host not in out and secret_path not in out and "https:" not in out and "http:" not in out
        assert "<path-like value hidden>" in out
    assert "identity model_id: org/model-v2" in completed_out  # a legitimate label beside it stays readable
    assert "reference <path-like value hidden>" in failed_out


def test_the_documentation_names_the_url_forms_it_hides():
    doc = " ".join(sm.__doc__.split())
    assert "HTTP(S) URLs" in doc and "percent-encoded ``https%3A``" in doc and "``www.`` hosts" in doc


def test_long_values_are_truncated():
    assert len(sm.safe("x" * 500)) <= sm.MAX_LABEL and sm.safe("x" * 500).endswith("...")


def test_a_path_like_reference_id_in_an_error_is_hidden(tmp_path):
    base = load_demo_answers()[:3]
    ids = ["/Users/someone/private/answer", base[1].id, base[2].id]
    res = failed_from(answers=[Answer(id=i, text=a.text) for i, a in zip(ids, base)])
    if "/Users/someone" not in res.to_json():
        pytest.skip("id not reachable in errors")
    out = summarize(write(tmp_path, res.to_json()))[1]
    assert "/Users/someone" not in out and "someone" not in out


def test_the_script_does_not_explicitly_read_the_environment(tmp_path):
    tree = ast.parse(SCRIPT.read_text())
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert "environ" not in attrs and "getenv" not in attrs and "environ" not in names


def test_credentials_in_the_environment_never_appear(completed, tmp_path):
    path = write(tmp_path, completed.to_json())
    env = {**os.environ, "EVAL_JUDGE_API_KEY": CANARY, "API_TOKEN": CANARY}
    done = run_script(path, cwd=tmp_path, env=env)
    assert done.returncode == 0 and CANARY not in done.stdout + done.stderr


def test_no_traceback_or_exception_text_for_any_bad_input(tmp_path):
    bad = {
        "notjson": "{ " + CANARY,
        "kind": json.dumps({"kind": CANARY}),
        "empty": "",
    }
    for name, content in bad.items():
        write(tmp_path, content, f"{name}.json")
        done = run_script(tmp_path / f"{name}.json", cwd=tmp_path)
        assert done.returncode in (3, 4)
        assert CANARY not in done.stdout + done.stderr
        assert "Traceback" not in done.stdout + done.stderr


# --- read-only ----------------------------------------------------------------------------------------------

def scenarios(tmp_path, completed):
    paths = {
        "completed": write(tmp_path, completed.to_json(), "completed.json"),
        "failed": write(tmp_path, failed_from().to_json(), "failed.json"),
        "tampered": write(tmp_path, edited(completed, lambda d: d["run"]["seed"].update(value=99)), "tampered.json"),
        "malformed": write(tmp_path, "{nope", "malformed.json"),
        "empty": write(tmp_path, "", "empty.json"),
    }
    (tmp_path / "subdir").mkdir()
    return paths


def test_every_outcome_leaves_the_directory_byte_for_byte_unchanged(completed, tmp_path):
    paths = scenarios(tmp_path, completed)
    before = snapshot(tmp_path)
    codes = {name: run_script(path, cwd=tmp_path).returncode for name, path in paths.items()}
    codes["missing"] = run_script(tmp_path / "missing.json", cwd=tmp_path).returncode
    codes["directory"] = run_script(tmp_path / "subdir", cwd=tmp_path).returncode
    assert codes == {"completed": 0, "failed": 1, "tampered": 5, "malformed": 4, "empty": 3,
                     "missing": 3, "directory": 3}
    assert snapshot(tmp_path) == before


def test_no_write_call_is_made_in_process(completed, tmp_path, monkeypatch):
    paths = scenarios(tmp_path, completed)
    attempts: list[str] = []

    def forbid(name):
        def blocked(*a, **k):
            attempts.append(name)
            raise AssertionError(f"write call {name}")
        return blocked

    real_open, real_os_open = builtins.open, os.open

    def guarded_open(file, mode="r", *a, **k):
        if any(ch in str(mode) for ch in "wax+"):
            attempts.append("open:" + str(mode))
            raise AssertionError("open for writing")
        return real_open(file, mode, *a, **k)

    def guarded_os_open(path, flags, *a, **k):
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            attempts.append("os.open")
            raise AssertionError("os.open for writing")
        return real_os_open(path, flags, *a, **k)

    with monkeypatch.context() as m:
        m.setattr(builtins, "open", guarded_open)
        m.setattr(os, "open", guarded_os_open)
        for name in ("mkdir", "makedirs", "remove", "unlink", "rename", "replace", "rmdir", "chmod",
                     "utime", "symlink", "link", "truncate", "write", "fsync", "mkfifo"):
            m.setattr(os, name, forbid("os." + name))
        m.setattr(shutil, "rmtree", forbid("shutil.rmtree"))
        m.setattr(shutil, "copy", forbid("shutil.copy"))
        m.setattr(Path, "write_text", forbid("Path.write_text"))
        m.setattr(Path, "write_bytes", forbid("Path.write_bytes"))
        m.setattr(Path, "mkdir", forbid("Path.mkdir"))
        results = {name: sm.summarize(str(path))[0] for name, path in paths.items()}
    assert attempts == []
    assert results == {"completed": 0, "failed": 1, "tampered": 5, "malformed": 4, "empty": 3}


def test_the_script_sets_dont_write_bytecode_before_importing_the_package(tmp_path):
    code = (
        "import importlib.util, sys\n"
        "sys.dont_write_bytecode = False\n"
        f"source = open({str(SCRIPT)!r}).read()\n"  # exec, not import: importing would itself cache bytecode
        f"exec(compile(source, {str(SCRIPT)!r}, 'exec'), {{'__name__': 's'}})\n"
        "assert sys.dont_write_bytecode is True\n"
        "print('ok')\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path)
    assert done.stdout.strip() == "ok", done.stderr
    tree = ast.parse(SCRIPT.read_text())
    lines = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "attr", "") == "dont_write_bytecode" for t in node.targets):
            lines["flag"] = node.lineno
    assert lines["flag"] < min(n.lineno for n in ast.walk(tree)
                               if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("evalharness"))


def test_running_the_script_creates_no_pycache_in_the_skill(completed, tmp_path):
    before = sorted(p.relative_to(SKILL).as_posix() for p in SKILL.rglob("*"))
    run_script(write(tmp_path, completed.to_json()), cwd=tmp_path)
    assert sorted(p.relative_to(SKILL).as_posix() for p in SKILL.rglob("*")) == before


def test_only_standard_library_and_evalharness_are_imported():
    allowed = set(sys.stdlib_module_names) | {"evalharness"}
    for node in ast.walk(ast.parse(SCRIPT.read_text())):
        if isinstance(node, ast.Import):
            assert all(a.name.split(".")[0] in allowed for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] in allowed


def test_a_planted_evalharness_next_to_the_results_is_not_imported(completed, tmp_path):
    """sys.path[0] is the script's directory, never the working directory or the results'."""
    plant = tmp_path / "evalharness"
    plant.mkdir()
    (plant / "__init__.py").write_text(f"raise SystemExit({CANARY!r})\n")
    path = write(tmp_path, completed.to_json())
    done = run_script(path, cwd=tmp_path)
    assert done.returncode == 0 and CANARY not in done.stdout + done.stderr


# --- wording ---------------------------------------------------------------------------------------------------

def test_no_verdict_or_correctness_claims(completed, tmp_path):
    for text in (completed.to_json(), failed_from().to_json()):
        out = summarize(write(tmp_path, text))[1].lower()
        for phrase in ("safe to deploy", "trustworthy", "is reliable", "is accurate", "passes", "passed",
                       "good evaluator", "recommend", "should deploy", "proves", "succeeded"):
            assert phrase not in out, phrase


def test_completed_output_carries_the_required_caveats(completed, tmp_path):
    out = summarize(write(tmp_path, completed.to_json()))[1]
    assert "not correctness" in out and "consistently wrong" in out
    assert "sample size" in out and "No confidence intervals" in out and "no passing threshold" in out
    assert "One run is one data point" in out
    assert "Not verified here: the CLI exit code" in out
    assert "not tampering" in out


def test_file_existing_is_not_called_a_successful_run(tmp_path):
    for content in ("{}", "", "[]"):
        out = summarize(write(tmp_path, content))[1]
        assert "COMPLETED" not in out and "success" not in out.lower()


# --- EvalGuard: cost and approval ----------------------------------------------------------------

def _with_cost(tmp_path, cost):
    from evalharness.results import ExecutionInfo
    from tests.results_helpers import EXECUTION

    kw = run_pipeline()
    kw["execution"] = ExecutionInfo(**{**EXECUTION.model_dump(), "cost": cost})
    path = tmp_path / "results.json"
    path.write_text(build_results(**kw).to_json(), encoding="utf-8")
    return summarize(path)


def test_the_summary_shows_cost_and_never_turns_unknown_into_zero(tmp_path):
    from evalharness.results import CostRecord

    code, text = _with_cost(tmp_path, CostRecord(
        planned_calls=22, makes_external_calls=True, estimated_amount=0.22, currency="USD",
        basis="22 calls x 0.01 USD", approval="confirmed"))
    assert code == 0 and "Cost and approval: 22 planned calls; estimated 0.2200 USD" in text
    code, text = _with_cost(tmp_path, CostRecord(
        planned_calls=22, makes_external_calls=True, approval="confirmed_by_flag", unknown_cost_accepted=True))
    assert code == 0
    assert "cost unknown" in text and "unknown is not zero" in text and "--accept-unknown-cost" in text
    assert "0.0000" not in text
    assert "Cost and approval" in text.split("NOT covered by the checksum")[1]
