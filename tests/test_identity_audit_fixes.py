"""Regression tests for the eight findings of the final Step 5a compatibility audit."""
import io
import json

import pytest
from pydantic import ValidationError
from rich.console import Console

import evalharness.cli as cli
import evalharness.experiment as experiment
from tests.results_helpers import run_pipeline
from tests.test_identity_compat import LEGITIMATE, _stored_file
from evalharness.calibration import Calibration
from evalharness.experiment import (
    ExperimentConfig,
    check_compatibility,
    check_evaluator_identity,
    check_evaluator_name,
    has_unsafe_character,
    printable,
)
from evalharness.results import RunResults, build_results


def accepted(value, key="note"):
    try:
        check_evaluator_identity({key: value})
        return True
    except ValueError:
        return False


# --- 1. numeric values obey the length cap -----------------------------------------------

@pytest.mark.parametrize("value", ["0", "0.3", "-1", "-0.25", "1e-05", "200", "9" * 128])
def test_normal_numeric_values_pass(value):
    assert accepted(value)


@pytest.mark.parametrize("value", ["9" * 129, "9" * 5000, "1" * 200, "-" + "1" * 200, "0." + "1" * 200])
def test_long_numeric_values_fail(value):
    assert not accepted(value)


# --- 2. path and credential shapes --------------------------------------------------------

AUDIT_PATHS = [
    "C:/Users/jane/models/x",
    "file:/Users/jane/models/x",
    "Users/jane/models/x",
    "home/jane/.ssh/id_rsa",
    "api.internal.example.com:443",
    "jane:hunter2",
    "data:text/plain,hunter2",
    "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
]
MORE_UNSAFE = [
    "file:///Users/jane/x", "s3:bucket/key", "gs:bucket", "mailto:jane", "etc/shadow",
    "var/lib/x", "tmp/x", "certs/server.pem", "keys/private.key", "a/.env", "a/.aws/credentials",
    "D:\\models", "d:/models", "localhost:8000", "host:80", "user:pass", "jane:2fa:hunter2",
    "OPENAI_API_KEY", "EVAL_JUDGE_API_KEY", "MY_SECRET", "DB_PASSWORD",
    "AbCdEfGhIjKlMnOpQrStUvW1/YzAbCdEfGhIjKlM2",
]


@pytest.mark.parametrize("value", AUDIT_PATHS + MORE_UNSAFE)
def test_unsafe_path_and_credential_shapes_are_rejected(value):
    assert not accepted(value)
    with pytest.raises(ValueError) as err:
        check_evaluator_identity({"note": value})
    assert value not in str(err.value)


MODEL_IDS = [
    "meta-llama/Llama-3.1-8B-Instruct", "openrouter/anthropic/claude-3.5-sonnet",
    "anthropic.claude-3-5-sonnet-20241022-v2:0", "us.anthropic.claude-3-haiku-20240307-v1:0",
    "llama3.1:8b-instruct-q4_K_M", "qwen2.5-coder:7b-instruct-q4_K_M", "mistral:latest",
    "gemma:7b", "llama3:70b-instruct", "orca-mini:3b", "model:v2", "mistralai/Mistral-7B-Instruct-v0.2",
    "sha256:" + "a" * 64, "SHA256:" + "AB12" * 16, "2024-10-22T00:00:00Z", "prompts/judge_v3.txt",
    "org/team/model-name", "gpt-4o-2024-08-06",
]


@pytest.mark.parametrize("value", MODEL_IDS)
def test_legitimate_model_identifiers_still_pass(value):
    assert accepted(value, "model")


@pytest.mark.parametrize("identity", LEGITIMATE.values(), ids=LEGITIMATE.keys())
def test_every_documented_legitimate_identity_still_passes(identity):
    assert check_evaluator_identity(identity) == identity


def test_the_documented_boundary_is_stated():
    doc = check_evaluator_identity.__doc__
    assert "not a secrets store" in doc and "heuristics" in doc
    with open(experiment.__file__, encoding="utf-8") as handle:
        source = handle.read()
    assert "What it cannot catch" in source


# --- 3. RunResults.to_json validates what it is about to write -----------------------------

@pytest.fixture
def results():
    # deep copy: the tests edit nested objects in place, and run_pipeline shares its
    # ExecutionInfo constant between calls.
    return build_results(**run_pipeline()).model_copy(deep=True)


def test_valid_results_serialise_and_round_trip(results):
    text = results.to_json()
    assert RunResults.from_json(text).to_json() == text


def test_model_copy_with_a_bad_experiment_does_not_serialise(results):
    bad = results.experiment.model_copy(update={"evaluator_identity": {"endpoint": "https://api.example.com"}})
    with pytest.raises(ValueError):
        results.model_copy(update={"experiment": bad}).to_json()


def test_model_copy_with_a_bad_name_does_not_serialise(results):
    bad = results.experiment.model_copy(update={"evaluator_name": "/Users/jane"})
    with pytest.raises(ValueError):
        results.model_copy(update={"experiment": bad}).to_json()


def test_nested_in_place_mutation_does_not_serialise(results):
    results.experiment.evaluator_identity["note"] = "/Users/jane/models/x"
    with pytest.raises(ValueError):
        results.to_json()


def test_other_invalid_mutations_do_not_serialise(results):
    with pytest.raises(ValueError):
        results.model_copy(update={"status": "failed"}).to_json()  # failed without errors
    with pytest.raises(ValueError):
        results.model_copy(update={"summary": results.summary.model_copy(update={"n_variants": 999})}).to_json()
    again = build_results(**run_pipeline()).model_copy(deep=True)
    again.warnings.append("not a known code, with free text /Users/jane")
    with pytest.raises(ValueError):
        again.to_json()


def test_invalid_fields_outside_the_checksum_do_not_serialise(results):
    """execution and environment versions are not hashed, so only validation can catch these."""
    for update in ({"duration_seconds": -1.0}, {"generated_at": "not a time"}, {"calibration_source": "guessed"}):
        bad = results.model_copy(update={"execution": results.execution.model_copy(update=update)})
        assert bad.verify_content_sha256()  # the checksum is fine; the object is not
        with pytest.raises(ValueError):
            bad.to_json()
    results.execution.evaluator_calls["variant_scoring"] = -4  # nested in-place edit
    with pytest.raises(ValueError):
        results.to_json()


def test_a_stale_checksum_does_not_serialise(results):
    stale = results.model_copy(update={"content_sha256": "0" * 64})
    with pytest.raises(ValueError, match="content_sha256"):
        stale.to_json()


def test_volatile_edits_that_stay_valid_still_serialise(results):
    changed = results.model_copy(update={
        "execution": results.execution.model_copy(update={"duration_seconds": 9.5}),
        "experiment": results.experiment.model_copy(update={"python_version": "3.99.0"}),
    })
    assert "9.5" in changed.to_json()  # execution and environment versions are outside the hash


# --- 4. name mismatch message --------------------------------------------------------------

def test_outer_inner_name_mismatch_does_not_echo_either_name(tmp_path):
    path = _stored_file(tmp_path, "SECRETINNER", {})
    data = json.loads(path.read_text())
    data["evaluator_name"] = "SECRETOUTER"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError) as err:
        Calibration.load(path)
    text = str(err.value)
    assert "SECRETOUTER" not in text and "SECRETINNER" not in text
    assert "evaluator_name disagrees with experiment.evaluator_name" in text


def test_number_mismatch_message_is_unchanged(tmp_path):
    path = _stored_file(tmp_path, "judge", {})
    data = json.loads(path.read_text())
    data["n_reference_answers"] = data["experiment"]["n_reference_answers"] + 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="n_reference_answers disagrees"):
        Calibration.load(path)


# --- 5. the lenient mode cannot be selected by an ordinary caller ----------------------------

CONTEXTS = [
    {"stored_calibration": True}, {"stored_calibration": "yes"}, {"stored_calibration": 1},
    {"stored": True}, True, 1, "stored_calibration", ["stored_calibration"], object(), {},
]
URL = {"endpoint": "https://api.example.com/v1"}


@pytest.mark.parametrize("context", CONTEXTS, ids=range(len(CONTEXTS)))
def test_no_public_context_enables_stored_validation(context):
    kwargs = run_pipeline()
    data = json.loads(kwargs["calibration"].model_dump_json())
    data["experiment"]["evaluator_identity"] = URL
    with pytest.raises(ValidationError):
        Calibration.model_validate(data, context=context)
    with pytest.raises(ValidationError):
        Calibration.model_validate_json(json.dumps(data), context=context)
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(data["experiment"], context=context)
    res = json.loads(build_results(**kwargs).to_json())
    res["experiment"]["evaluator_identity"] = URL
    with pytest.raises(ValidationError):
        RunResults.model_validate(res, context=context)


@pytest.mark.parametrize("context", CONTEXTS, ids=range(len(CONTEXTS)))
def test_no_public_context_relaxes_the_name_of_a_file_without_experiment(context):
    data = json.loads(run_pipeline()["calibration"].model_dump_json())
    del data["experiment"]
    data["evaluator_name"] = "https://u:pw@host/x"
    with pytest.raises(ValidationError):
        Calibration.model_validate(data, context=context)
    with pytest.raises(ValidationError):
        Calibration.model_validate_json(json.dumps(data), context=context)


def test_the_loader_still_reads_earlier_files(tmp_path):
    assert Calibration.load(_stored_file(tmp_path, "judge", URL)).experiment.evaluator_identity == URL
    assert not hasattr(experiment, "STORED_CONTEXT")  # no public flag


# --- 6. identity keys are not echoed -------------------------------------------------------------

KEYS = ["secretpasskey", "SecretPassKey", "SECRETPASS_token", "api_key", "jane_doe_key",
        "x", "ownerName", "a.b", "secretpass"]


@pytest.mark.parametrize("key", KEYS)
def test_unrecognised_stored_keys_are_withheld(tmp_path, key):
    requested = run_pipeline()["experiment"]
    stored = Calibration.load(_stored_file(
        tmp_path, requested.evaluator_name, {**requested.evaluator_identity, key: "v"}))
    messages = check_compatibility(stored.experiment, requested)
    assert messages == ["evaluator_identity.<stored key #1 withheld>: calibration has <withheld>, this run has <absent>"]


def test_withheld_keys_are_numbered_and_requested_keys_stay_visible(tmp_path):
    requested = run_pipeline()["experiment"]
    changed = {**requested.evaluator_identity, "scorer_version": "0", "secretone": "a", "secrettwo": "b"}
    stored = Calibration.load(_stored_file(tmp_path, requested.evaluator_name, changed))
    text = " | ".join(check_compatibility(stored.experiment, requested))
    assert "secretone" not in text and "secrettwo" not in text
    assert "<stored key #1 withheld>" in text and "<stored key #2 withheld>" in text
    assert "evaluator_identity.scorer_version: calibration has <withheld>, this run has '1'" in text


# --- 7. unsafe Unicode ------------------------------------------------------------------------------

UNSAFE_TEXT = ["a\x9b31mb", "a\x85b", "a\u202eb", "a\u200bb", "a\u2028b", "a\ufeffb", "a\x1bb", "a\x7fb",
               "a\u2066b", "a\u00adb", "a\ue000b"]


@pytest.mark.parametrize("text", UNSAFE_TEXT, ids=lambda t: t.encode("unicode_escape").decode())
def test_unsafe_characters_are_rejected_when_loading(tmp_path, text):
    assert has_unsafe_character(text)
    with pytest.raises(ValueError, match="Invalid calibration file"):
        Calibration.load(_stored_file(tmp_path, text, {}))
    with pytest.raises(ValueError, match="Invalid calibration file"):
        Calibration.load(_stored_file(tmp_path, "judge", {"key": text}))
    with pytest.raises(ValueError, match="Invalid calibration file"):
        Calibration.load(_stored_file(tmp_path, "judge", {text: "v"}))
    data = json.loads(_stored_file(tmp_path, "judge", {}).read_text())
    data["evaluator_name"] = text  # the outer (legacy-position) name too
    (tmp_path / "outer.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Invalid calibration file"):
        Calibration.load(tmp_path / "outer.json")


@pytest.mark.parametrize("text", UNSAFE_TEXT, ids=lambda t: t.encode("unicode_escape").decode())
def test_unsafe_characters_are_rejected_in_new_names(text):
    with pytest.raises(ValueError):
        check_evaluator_name(text)
    assert not accepted(text)


@pytest.mark.parametrize("name", ["σ-judge", "日本語-judge", "café judge", "Ωmega.v2"])
def test_legitimate_unicode_names_still_work(tmp_path, name):
    assert not has_unsafe_character(name)
    assert Calibration.load(_stored_file(tmp_path, name, {})).evaluator_name == name
    assert check_evaluator_name(name) == name


def test_display_neutralises_unsafe_characters_even_if_one_gets_through(tmp_path, monkeypatch):
    """An object built without validation can hold anything; the terminal must not act on it."""
    buffer = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=buffer, force_terminal=True, width=200))
    cal = run_pipeline()["calibration"].model_copy(update={"evaluator_name": "a\x9b31m b\u202ec \x85 [bold]x[/bold]"})
    cli._echo_calibration(cal)
    out = buffer.getvalue()
    for raw in ("\x9b", "\x85", "\u202e"):
        assert raw not in out
    assert "\\u009b" in out and "\\u202e" in out and "\\u0085" in out
    assert printable("σ-judge") == "σ-judge"


# --- 8. free text ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("value", [
    "the password is hunter2", "my secret token abc", "bearer abc", "api secret", "use passphrase here",
    "one two three four five six", "x" * 49 + " y", "a  b",
])
def test_credential_words_and_long_phrases_are_rejected(value):
    assert not accepted(value)


@pytest.mark.parametrize("value", ["api default", "greedy decoding", "max tokens 200", "top p 0.9", "claude judge v2"])
def test_short_descriptive_labels_still_pass(value):
    assert accepted(value)


@pytest.mark.parametrize("value", ["GPT_4O", "LLAMA_3", "V2_BETA", "CL100K_BASE"])
def test_uppercase_labels_without_credential_words_pass(value):
    assert accepted(value)


def test_diagnostics_never_print_stored_text_that_merely_passed_validation(tmp_path):
    requested = run_pipeline()["experiment"]
    stored = Calibration.load(_stored_file(
        tmp_path, "Jane Doe", {**requested.evaluator_identity, "scorer_version": "jane doe laptop", "owner": "acme"}))
    text = " ".join(check_compatibility(stored.experiment, requested))
    for needle in ("Jane Doe", "jane doe laptop", "acme", "owner"):
        assert needle not in text
    assert "evaluator_name: calibration has <withheld>, this run has 'fixture'" in text
