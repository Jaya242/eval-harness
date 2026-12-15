"""Final Step 5a audit fixes: error text that never quotes input, provider model tags,
validated provenance fields, malformed-object robustness, and the documentation."""
import io
import json
import platform

import pytest
from pydantic import ValidationError
from rich.console import Console
from typer.testing import CliRunner

import evalharness
import evalharness.cli as cli
import evalharness.experiment as experiment
import evalharness.results as results_module
from tests.results_helpers import EXECUTION, run_pipeline
from tests.test_identity_audit_fixes import AUDIT_PATHS, MODEL_IDS, MORE_UNSAFE, accepted
from tests.test_identity_compat import LEGITIMATE, UNSAFE, _stored_file
from evalharness.calibration import Calibration, CalibrationIncompatible
from evalharness.experiment import (
    ExperimentConfig,
    build_experiment_config,
    check_compatibility,
    check_evaluator_identity,
    check_stored_version,
    check_version_label,
    printable,
    validate_experiment_strict,
)
from evalharness.results import EVALUATOR_CALL_KINDS, ExecutionInfo, RunResults, build_results

TAIL = "TAILSECRET"


@pytest.fixture
def results():
    return build_results(**run_pipeline()).model_copy(deep=True)


# --- 1. validation errors never quote the input -------------------------------------------

def _file_with_identity_last(tmp_path, **experiment_changes):
    """A calibration file whose experiment object ends with the identity (hostile key order)."""
    data = json.loads(run_pipeline()["calibration"].model_dump_json())
    exp = data["experiment"]
    exp.update(experiment_changes)
    identity = exp.pop("evaluator_identity", {"endpoint": TAIL * 3})
    exp["evaluator_identity"] = {"endpoint": TAIL * 3} if not identity else identity
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(data))
    return path


def _assert_no_quote(text):
    assert TAIL not in text and "input_value" not in text


def test_calibration_error_does_not_quote_the_end_of_the_input(tmp_path):
    for changes in ({"evaluator_name": "N" * 300}, {"k_runs_per_answer": "x"}, {"criteria": "x"}):
        path = _file_with_identity_last(tmp_path, **changes)
        with pytest.raises(ValueError, match="Invalid calibration file") as err:
            Calibration.load(path)
        _assert_no_quote(str(err.value))


def test_calibration_error_does_not_quote_the_start_of_the_input(tmp_path):
    data = json.loads(run_pipeline()["calibration"].model_dump_json())
    data["evaluator_name"] = TAIL + "N" * 300  # the outer name is the first key
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Invalid calibration file") as err:
        Calibration.load(path)
    _assert_no_quote(str(err.value))
    assert "evaluator_name" in str(err.value)  # still says what is wrong


def test_calibration_field_errors_do_not_quote_values(tmp_path):
    data = json.loads(run_pipeline()["calibration"].model_dump_json())
    data["k_runs_per_answer"] = TAIL
    data["n_reference_answers"] = {TAIL: TAIL}
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError) as err:
        Calibration.load(path)
    _assert_no_quote(str(err.value))
    assert "k_runs_per_answer" in str(err.value)


def test_directly_constructed_calibration_errors_do_not_quote_input():
    data = json.loads(run_pipeline()["calibration"].model_dump_json())
    data["evaluator_name"] = "https://u:" + TAIL + "@h/x"
    with pytest.raises(ValidationError) as err:
        Calibration(**data)
    _assert_no_quote(str(err.value))


def _results_doc(results):
    return json.loads(results.to_json())


@pytest.mark.parametrize("break_it", [
    lambda d: d["experiment"].update(evaluator_identity={"note": "/Users/" + TAIL}),
    lambda d: d.update(warnings=["free text " + TAIL]),
    lambda d: d.update(status=TAIL),
    lambda d: d["run"].update(target_recall=TAIL),
    lambda d: d["references"][0].update(id=None, n_chars=TAIL),
    lambda d: d["execution"]["evaluator_calls"].update({TAIL: 1}),
    lambda d: d["execution"].update(generated_at=TAIL),
    lambda d: d["experiment"].update(harness_version="/Users/" + TAIL),
], ids=range(8))
def test_results_errors_do_not_quote_input(results, break_it):
    doc = _results_doc(results)
    break_it(doc)
    exp = doc["experiment"]
    doc["experiment"] = {**{k: v for k, v in exp.items() if k != "evaluator_identity"},
                         "evaluator_identity": exp["evaluator_identity"]}  # identity last
    with pytest.raises(ValidationError) as err:
        RunResults.from_json(json.dumps(doc))
    _assert_no_quote(str(err.value))


def test_cli_error_for_a_malformed_calibration_does_not_quote_it(tmp_path):
    path = _file_with_identity_last(tmp_path, evaluator_name="N" * 300)
    result = CliRunner().invoke(cli.app, [
        "run", "--demo", "--calibration-path", str(path), "--report", str(tmp_path / "out"), "--seed", "1",
    ])
    assert result.exit_code == 1
    assert "Invalid calibration file" in result.output
    _assert_no_quote(result.output)


# --- 2. provider model tags ------------------------------------------------------------------

REQUESTED_TAGS = [
    "mistralai/mixtral-8x7b-instruct:free", "deepseek/deepseek-r1:free", "openai/gpt-4o:online",
    "anthropic/claude-3.5-sonnet:beta", "meta-llama/llama-3.3-70b-instruct:nitro",
    "anthropic/claude-sonnet-4:thinking", "openai/o1:high", "phi3:mini", "llama3:float16", "m:int8",
]
PROVIDER_IDS = REQUESTED_TAGS + [
    "openai/gpt-4o:extended", "google/gemini-2.0-flash-001:floor", "phi3:medium", "llama3:bf16",
    "llama3:8b-instruct-q4_K_M", "qwen2.5-coder:7b-instruct-q4_K_M", "mistral:latest", "gemma:7b",
    "llama3:70b-instruct", "phi3:3.8b", "deepseek-r1:14b", "mixtral:8x7b", "codellama:13b-code",
    "nomic-embed-text:v1.5", "llava:13b-v1.6-34b-q4_0", "llama3:instruct-fp16", "model:chat-q8_0",
    "gemma2:9b-instruct-fp16", "llava:7b-v1.6-mistral-q4_0",
    "anthropic.claude-3-5-sonnet-20241022-v2:0", "us.anthropic.claude-3-haiku-20240307-v1:0",
    "anthropic.claude-3-sonnet-20240229-v1:0:28k", "meta.llama3-70b-instruct-v1:0",
    "meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen2.5-72B-Instruct", "openrouter/anthropic/claude-3.5-sonnet",
]


@pytest.mark.parametrize("value", PROVIDER_IDS)
def test_provider_model_identifiers_are_accepted(value):
    assert accepted(value, "model")


ARBITRARY_TAGS = [
    "jane:hunter2", "jane:Hunter", "jane:password", "jane:secret", "user:pass", "x:hunter2-free",
    "x:free-hunter2", "x:instruct-hunter2", "x:mini-jane", "x:jane", "x:abc123", "host:443",
    "localhost:8000", "x:free:hunter2", "x:FREE", "x:free_hunter2",
]


@pytest.mark.parametrize("value", ARBITRARY_TAGS)
def test_arbitrary_tags_are_still_rejected(value):
    assert not accepted(value, "model")


@pytest.mark.parametrize("value", AUDIT_PATHS + MORE_UNSAFE)
def test_earlier_path_and_credential_examples_are_still_rejected(value):
    assert not accepted(value)


@pytest.mark.parametrize("identity", list(UNSAFE.values()))
def test_earlier_unsafe_identities_are_still_rejected(identity):
    with pytest.raises(ValueError):
        check_evaluator_identity(identity)


@pytest.mark.parametrize("identity", list(LEGITIMATE.values()) + [{"model": v} for v in MODEL_IDS])
def test_earlier_legitimate_identities_still_pass(identity):
    assert check_evaluator_identity(identity) == identity


def test_the_tag_vocabulary_is_finite_and_documented():
    assert "free" in experiment._TAG_WORDS and "hunter2" not in experiment._TAG_WORDS
    with open(experiment.__file__, encoding="utf-8") as handle:
        source = handle.read()
    assert "FINITE vocabulary" in source and "jane:hunter2" in source


# --- 3. provenance fields -----------------------------------------------------------------------

GOOD_VERSIONS = ["0.1.0", "3.14.0", "1.2.3rc1", "0.1.0+g1a2b3c", "3.14.0a1", "2024.10", "1", "9" * 32]
BAD_VERSIONS = ["", "v1.0", "/Users/jane/.venv", "https://u:pw@h", "1 2", "1\n", "9" * 33,
                "key=ZZZ", "1.0\x9b", "1.0‮", "σ", "1.0/x", "1:0", "0.1.0 (jane's laptop)", ".1"]


@pytest.mark.parametrize("version", GOOD_VERSIONS)
def test_version_labels_are_accepted(version):
    assert check_version_label(version) == version


@pytest.mark.parametrize("version", BAD_VERSIONS)
def test_malicious_versions_are_rejected_without_echo(version):
    with pytest.raises(ValueError) as err:
        check_version_label(version)
    assert version not in str(err.value) or len(version) < 3


def test_real_versions_pass():
    assert check_version_label(evalharness.__version__)
    assert check_version_label(platform.python_version())
    kwargs = run_pipeline()
    assert validate_experiment_strict(kwargs["experiment"]) is None


@pytest.mark.parametrize("field", ["harness_version", "python_version"])
@pytest.mark.parametrize("bad", ["/Users/jane/.venv key=ZZZ", "https://user:SECRETPASS@h", "1\x1b[31m", "9" * 40])
def test_new_configs_reject_bad_versions(field, bad):
    base = run_pipeline()["experiment"].model_dump()
    with pytest.raises(ValidationError) as err:
        ExperimentConfig(**{**base, field: bad})
    assert "SECRETPASS" not in str(err.value) and "/Users/jane" not in str(err.value)


@pytest.mark.parametrize("field", ["harness_version", "python_version"])
def test_mutated_and_copied_configs_cannot_be_saved_or_serialised(tmp_path, results, field):
    kwargs = run_pipeline()
    bad_exp = kwargs["experiment"].model_copy(update={field: "/Users/jane/.venv"})
    cal = kwargs["calibration"].model_copy(update={"experiment": bad_exp})
    with pytest.raises(ValueError):
        cal.save(tmp_path / "c.json")
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(ValueError):
        results.model_copy(update={"experiment": bad_exp}).to_json()
    with pytest.raises(ValueError):
        build_results(**{**kwargs, "experiment": bad_exp})
    with pytest.raises(ValueError):
        validate_experiment_strict(bad_exp)
    doc = json.loads(results.to_json())
    doc["experiment"][field] = "https://user:SECRETPASS@h"
    with pytest.raises(ValidationError) as err:
        RunResults.from_json(json.dumps(doc))
    assert "SECRETPASS" not in str(err.value)


def test_stored_files_keep_their_old_versions_but_cannot_be_rewritten(tmp_path):
    path = _stored_file(tmp_path, "judge", {"model": "gpt-4o"}, harness_version="dev build 7 (jane)",
                        python_version="CPython 3.11 on jane-laptop")
    cal = Calibration.load(path)
    assert cal.experiment.harness_version == "dev build 7 (jane)"
    with pytest.raises(ValueError, match="version"):
        cal.save(tmp_path / "copy.json")


@pytest.mark.parametrize("version", ["x" * 65, "a\x1bb", "a‮b", ""[:0] + "a\x85b"])
def test_stored_versions_are_structurally_bounded(tmp_path, version):
    with pytest.raises(ValueError, match="Invalid calibration file"):
        Calibration.load(_stored_file(tmp_path, "judge", {}, harness_version=version))
    with pytest.raises(ValueError):
        check_stored_version(version)


def test_stored_version_must_be_a_string(tmp_path):
    with pytest.raises(ValueError, match="Invalid calibration file"):
        Calibration.load(_stored_file(tmp_path, "judge", {}, python_version=3))


def _execution(calls):
    return EXECUTION.model_copy(update={"evaluator_calls": calls})


def test_execution_call_kinds_are_a_fixed_set():
    assert EVALUATOR_CALL_KINDS == ("calibration", "reference_scoring", "variant_scoring")
    for calls in ({}, {"calibration": 0}, dict.fromkeys(EVALUATOR_CALL_KINDS, 3)):
        ExecutionInfo(generated_at="2026-12-14T09:30:00+00:00", duration_seconds=1.0,
                      calibration_source="computed", evaluator_calls=calls)


@pytest.mark.parametrize("key", ["/Users/jane/api_key=ZZZ", "https://u:pw@h", "other", "", "Calibration", "variant_scoring "])
def test_unknown_call_kinds_are_rejected_without_echo(key):
    with pytest.raises(ValidationError) as err:
        ExecutionInfo(generated_at="2026-12-14T09:30:00+00:00", duration_seconds=1.0,
                      calibration_source="computed", evaluator_calls={key: 1})
    assert "evaluator_calls" in str(err.value)
    assert key not in str(err.value) or len(key) < 6


def test_bad_call_kinds_cannot_be_serialised_or_built(results):
    kwargs = run_pipeline()
    bad = _execution({"/Users/jane": 1})
    with pytest.raises(ValueError):
        build_results(**{**kwargs, "execution": bad})  # constructing a bad ExecutionInfo is refused
    with pytest.raises(ValueError):
        results.model_copy(update={"execution": results.execution.model_copy(update={"evaluator_calls": {"/Users/jane": 1}})}).to_json()
    results.execution.evaluator_calls["/Users/jane/api_key=ZZZ"] = 1  # nested in-place edit
    with pytest.raises(ValueError):
        results.to_json()


def test_generated_at_error_does_not_echo_the_value():
    with pytest.raises(ValidationError) as err:
        ExecutionInfo(generated_at="/Users/jane/secret", duration_seconds=1.0,
                      calibration_source="computed", evaluator_calls={})
    assert "/Users/jane" not in str(err.value)


# --- 4. malformed objects fail safely -----------------------------------------------------------------

class _Loud:
    def __repr__(self):
        return "SECRETPASS-repr"

    __str__ = __repr__


@pytest.mark.parametrize("name", [123, None, b"SECRETPASS", ("SECRETPASS",), _Loud(), 4.5])
def test_printable_withholds_non_text(name):
    assert printable(name) == "<invalid text withheld>"
    assert printable("σ-judge") == "σ-judge"


@pytest.mark.parametrize("name", [123, None, b"SECRETPASS", ("SECRETPASS",), _Loud()])
def test_terminal_display_survives_a_malformed_name(monkeypatch, name):
    buffer = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=buffer, force_terminal=True, width=200))
    cal = run_pipeline()["calibration"].model_copy(update={"evaluator_name": name})
    cli._echo_calibration(cal)
    assert "invalid text withheld" in buffer.getvalue() and "SECRETPASS" not in buffer.getvalue()


MALFORMED = {
    "identity not a dict": {"evaluator_identity": "SECRETPASS"},
    "identity value not str": {"evaluator_identity": {"a": 5}},
    "identity key not str": {"evaluator_identity": {5: "SECRETPASS"}},
    "identity None": {"evaluator_identity": None},
    "criteria int": {"criteria": 5},
    "criteria str": {"criteria": "SECRETPASS"},
    "criteria with non-str": {"criteria": ["facts", _Loud()]},
    "name int": {"evaluator_name": 5},
    "name bytes": {"evaluator_name": b"SECRETPASS"},
    "k str": {"k_runs_per_answer": "SECRETPASS"},
    "n bool": {"n_reference_answers": True},
    "fingerprint None": {"dataset_fingerprint": None},
    "seed str": {"seed": "SECRETPASS"},
}


@pytest.mark.parametrize("changes", MALFORMED.values(), ids=MALFORMED.keys())
def test_compatibility_diagnostics_survive_a_malformed_stored_config(changes):
    requested = run_pipeline()["experiment"]
    stored = requested.model_copy(update=changes)
    messages = check_compatibility(stored, requested)
    assert len(messages) == 1 and "malformed" in messages[0]
    assert "SECRETPASS" not in messages[0]
    cal = run_pipeline()["calibration"].model_copy(update={"experiment": stored})
    with pytest.raises(CalibrationIncompatible) as err:
        cal.ensure_compatible(requested)
    assert "SECRETPASS" not in str(err.value)


def test_malformed_objects_are_still_rejected_by_validation():
    """Robust diagnostics are not a way to accept malformed data."""
    base = run_pipeline()["experiment"].model_dump()
    for label, changes in MALFORMED.items():
        if label == "name bytes":
            continue  # pydantic's lax str mode decodes bytes; the decoded text is then checked
        with pytest.raises(ValidationError):
            ExperimentConfig(**{**base, **changes})


def test_a_well_formed_stored_config_still_gets_the_normal_diagnostics():
    requested = run_pipeline()["experiment"]
    stored = requested.model_copy(update={"k_runs_per_answer": requested.k_runs_per_answer + 1})
    messages = check_compatibility(stored, requested)
    assert messages == [f"k_runs_per_answer: calibration has {stored.k_runs_per_answer}, this run has {requested.k_runs_per_answer}"]


# --- 5. documentation ------------------------------------------------------------------------------------

def test_results_documentation_states_the_new_behaviour():
    doc = results_module.__doc__
    for phrase in ("to_json", "validates the *current* object", "stale", "never\nre-serialised",
                   "not a secrets store", "EVALUATOR_CALL_KINDS", "version labels",
                   "model_dump_json"):
        assert phrase in doc, phrase


def test_the_to_json_docstring_matches():
    doc = RunResults.to_json.__doc__
    assert "content_sha256" in doc and "cannot be re-serialised" in doc


def test_experiment_documentation_says_provenance_is_not_a_secrets_store():
    assert "not a secrets store" in experiment.ExperimentConfig.__doc__
    assert "not a secrets store" in experiment.check_evaluator_identity.__doc__
    with open(experiment.__file__, encoding="utf-8") as handle:
        assert "harness_version" in handle.read().split("Two levels of validation")[0]
