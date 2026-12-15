"""What a results record may and may not contain.

The guarantee tested here is structural: an error is stored as stage, category, exception
*type*, ids and a fixed description, and exception messages are never read. So no message
content (answer text, model output, credentials, paths) can reach the file, whatever its
shape. These tests push canaries of every shape the review found through the real
``evaluate_checked`` wrapper and look for them in the persisted record.
"""
import json

import pytest
from pydantic import ValidationError

from tests.results_helpers import run_pipeline
from evalharness.calibration import evaluate_checked
from evalharness.fixtures.loader import load_demo_answers
from evalharness.metrics import SkippedVariant
from evalharness.results import (
    ERROR_DESCRIPTIONS,
    RunResults,
    allowlisted_details,
    build_results,
    error_record_from_exception,
    safe_skip_reason,
)
from evalharness.types import Answer, EvalResult

ANSWER = Answer(
    id="gs2-federalism-01",
    text="CANARY-ANSWER-TEXT The Constitution of India is federal in structure but unitary in spirit.",
)

# Every shape from the review, each carrying a canary that must never be persisted.
MESSAGES = {
    "long answer text (repr, like the live evaluator)":
        f"Evaluator returned no JSON object: {ANSWER.text[:200]!r}",
    "short quoted answer text": "Evaluator returned no JSON object: 'CANARY-SHORT-QUOTED'",
    "unquoted model output":
        "Parse error near: CANARY-MODEL-OUTPUT the student discusses federalism at length",
    "model output with both quote types":
        "bad: " + repr("It's a \"CANARY-BOTH-QUOTES\" system, said the answer about the Union and States"),
    "nested braces": "response: {'a': {'text': 'CANARY-NESTED-BRACES about federalism and states'}}",
    "json api key": '{"api_key": "CANARY-JSON-KEY", "model": "x"}',
    "dict-repr api key": "{'api_key': 'CANARY-DICT-KEY'}",
    "ANTHROPIC_API_KEY": "env ANTHROPIC_API_KEY=CANARYENVKEY12345 was rejected",
    "client_secret": "client_secret=CANARYCLIENTSECRET",
    "access_token": "access_token=CANARYACCESSTOKEN refresh_token: CANARYREFRESH",
    "anthropic key": "invalid x-api-key sk-ant-api03-CANARYANTHROPICKEY0123456789",
    "bearer": "Authorization: Bearer CANARYBEARERTOKEN",
    "basic": "Authorization: Basic Q0FOQVJZQkFTSUM6c2VjcmV0",
    "url userinfo": "GET https://user:CANARYUSERINFO@api.example.com/v1 failed",
    "credential query": "https://api.example.com/v1?api_key=CANARYQUERY&token=CANARYTOKENQ&x=1",
    "absolute path": "cannot read /Users/canary-user/work/answers/a1.txt",
    "quoted path with spaces": 'cannot read "/Users/canary user/My Answers/a1.txt"',
    "relative path": "cannot read data/canary_dir/student_canary.txt",
    "parent path": "cannot read ../canary_private/answers/a1.txt",
    "file url": "file:///Users/canary-user/answers/a1.txt",
    "windows path": r"cannot read C:\Users\canary-user\answers\a1.txt",
}
CANARIES = ["CANARY", "canary", "Canary"]


def assert_clean(text):
    for marker in CANARIES:
        assert marker not in text, f"leaked {marker!r}"
    for fragment in ("Q0FOQVJZ", "sk-ant", "federal in structure", "/Users", "answers/a1"):
        assert fragment not in text, f"leaked {fragment!r}"


class Raises:
    """An evaluator that fails with a given exception."""

    name = "raises"

    def __init__(self, exc):
        self.exc = exc

    def evaluate(self, answer):
        raise self.exc


def wrapped(exc):
    """The exception ``evaluate_checked`` raises when the evaluator raises ``exc``."""
    with pytest.raises(RuntimeError) as info:
        evaluate_checked(Raises(exc), ANSWER, context="scoring the reference answer")
    return info.value


@pytest.mark.parametrize("label", list(MESSAGES))
def test_wrapped_evaluator_exception_leaves_no_message_content(label):
    message = MESSAGES[label]
    exc = wrapped(ConnectionError(message))
    record = error_record_from_exception(
        exc, stage="reference_scoring", reference_id=ANSWER.id)
    assert record.category == "evaluator_raised"
    assert record.type == "ConnectionError"
    assert record.description == ERROR_DESCRIPTIONS["evaluator_raised"]
    assert_clean(record.model_dump_json())
    assert set(record.model_dump()) == {
        "stage", "category", "type", "description", "reference_id", "perturbation", "variant_id"}


def test_the_canaries_really_are_in_the_raw_exception():
    """Guards the guard: the raw wrapped message does contain them."""
    exc = wrapped(ConnectionError(MESSAGES["long answer text (repr, like the live evaluator)"]))
    assert "CANARY-ANSWER-TEXT" in str(exc)


@pytest.mark.parametrize("label", list(MESSAGES))
def test_failed_record_as_a_whole_contains_no_canary(label):
    first = load_demo_answers()[0]
    kwargs = run_pipeline(fail_variant=(first.id, "paraphrase"),
                          fail_exc=wrapped(ConnectionError(MESSAGES[label])))
    text = build_results(**kwargs).to_json()
    assert_clean(text)
    assert "paraphrase" in text and "evaluator_raised" in text


def test_invalid_output_path_does_not_persist_returned_content():
    class BadId:
        name = "bad"

        def evaluate(self, answer):
            return EvalResult(answer_id="CANARY-WRONG-ID /Users/canary-user", scores=())

    with pytest.raises(ValueError) as info:
        evaluate_checked(BadId(), ANSWER, context="scoring")
    assert "CANARY-WRONG-ID" in str(info.value)  # the raw message has it...
    record = error_record_from_exception(info.value, stage="reference_scoring", reference_id=ANSWER.id)
    assert record.category == "invalid_evaluator_output"
    assert_clean(record.model_dump_json())  # ...the record does not


class DeepError(Exception):
    pass


def test_nested_exception_causes_record_the_innermost_type_and_no_message():
    try:
        try:
            try:
                raise DeepError("CANARY-DEEP /Users/canary-user")
            except DeepError as deep:
                raise KeyError("CANARY-MIDDLE api_key=CANARYMID") from deep
        except KeyError as mid:
            raise ConnectionError("CANARY-OUTER Authorization: Bearer CANARYOUT") from mid
    except ConnectionError as outer:
        exc = wrapped(outer)
    record = error_record_from_exception(
        exc, stage="variant_scoring", reference_id=ANSWER.id, perturbation="paraphrase")
    assert record.type == "DeepError"
    assert record.variant_id == f"{ANSWER.id}::paraphrase"
    assert_clean(record.model_dump_json())


def test_implicit_context_is_not_followed_or_stored():
    try:
        try:
            raise ValueError("CANARY-CONTEXT")
        except ValueError:
            raise ConnectionError("CANARY-RAISED-DURING-HANDLING")
    except ConnectionError as exc:
        record = error_record_from_exception(
            exc, stage="variant_scoring", reference_id="a", perturbation="p")
    assert record.type == "ConnectionError"
    assert_clean(record.model_dump_json())


def test_cyclic_cause_chain_terminates():
    a, b = RuntimeError("CANARY-A"), RuntimeError("CANARY-B")
    a.__cause__, b.__cause__ = b, a
    record = error_record_from_exception(a, stage="reference_scoring", reference_id="a")
    assert record.type == "RuntimeError"


def test_hostile_exception_class_name_falls_back():
    hostile = type("has spaces CANARY-CLASS /Users/x", (Exception,), {})
    record = error_record_from_exception(
        hostile("m"), stage="reference_scoring", reference_id="a")
    assert record.type == "Exception"
    assert_clean(record.model_dump_json())


@pytest.mark.parametrize("stage,exc,category", [
    ("perturbation_apply", ValueError("CANARY"), "perturbation_failed"),
    ("variant_scoring", KeyError("CANARY"), "unexpected_error"),
    ("variant_scoring", ValueError("CANARY"), "invalid_evaluator_output"),
])
def test_categories(stage, exc, category):
    rec = error_record_from_exception(exc, stage=stage, reference_id="a", perturbation="p")
    assert rec.category == category and rec.description == ERROR_DESCRIPTIONS[category]
    assert_clean(rec.model_dump_json())


def test_a_message_field_in_a_file_is_dropped_on_load():
    first = load_demo_answers()[0]
    res = build_results(**run_pipeline(fail_variant=(first.id, "paraphrase")))
    d = json.loads(res.to_json())
    d["errors"][0]["message"] = "CANARY-MESSAGE api_key=CANARYX"
    loaded = RunResults.model_validate(d)
    assert_clean(loaded.to_json())


def test_error_description_must_be_the_fixed_text():
    first = load_demo_answers()[0]
    d = json.loads(build_results(**run_pipeline(fail_variant=(first.id, "paraphrase"))).to_json())
    d["errors"][0]["description"] = "CANARY free text"
    with pytest.raises(ValidationError, match="fixed text"):
        RunResults.model_validate(d)
    d["errors"][0]["description"] = ERROR_DESCRIPTIONS[d["errors"][0]["category"]]
    d["errors"][0]["type"] = "has spaces CANARY"
    with pytest.raises(ValidationError):
        RunResults.model_validate(d)


# --- skip reasons -------------------------------------------------------------

@pytest.mark.parametrize("reason,expected", [
    ("text_unchanged", "text_unchanged"),
    ("identity_fallback: no_numeric_fact_found", "identity_fallback: no_numeric_fact_found"),
    ("identity_fallback: single_sentence", "identity_fallback: single_sentence"),
    ("CANARY free text with spaces", "unrecognised_skip_reason"),
    ("identity_fallback: /Users/canary-user/x", "unrecognised_skip_reason"),
    ("", "unrecognised_skip_reason"),
    (None, "unrecognised_skip_reason"),
    ("x" * 200, "unrecognised_skip_reason"),
])
def test_safe_skip_reason(reason, expected):
    assert safe_skip_reason(reason) == expected


def test_builder_never_stores_an_unrecognised_skip_reason():
    kwargs = run_pipeline()
    moved = kwargs["results"][0]
    kwargs["results"] = kwargs["results"][1:]
    kwargs["skipped"] = [SkippedVariant(
        moved.reference.id, moved.perturbed.perturbation_name, "CANARY /Users/canary-user")]
    from evalharness.metrics import invariance_rate, regression_precision_at_recall
    kwargs["invariance"] = invariance_rate(
        [r for r in kwargs["results"] if r.perturbed.expected_effect.value == "preserve"],
        kwargs["calibration"])
    kwargs["regression"] = regression_precision_at_recall(kwargs["results"])
    res = build_results(**kwargs)
    assert_clean(res.to_json())
    assert [i.skip_reason for i in res.items if i.status == "skipped"] == ["unrecognised_skip_reason"]


def test_a_free_text_skip_reason_is_rejected_on_load():
    kwargs = run_pipeline()
    moved = kwargs["results"][0]
    kwargs["results"] = kwargs["results"][1:]
    kwargs["skipped"] = [SkippedVariant(
        moved.reference.id, moved.perturbed.perturbation_name, "text_unchanged")]
    from evalharness.metrics import invariance_rate, regression_precision_at_recall
    kwargs["invariance"] = invariance_rate(
        [r for r in kwargs["results"] if r.perturbed.expected_effect.value == "preserve"],
        kwargs["calibration"])
    kwargs["regression"] = regression_precision_at_recall(kwargs["results"])
    d = json.loads(build_results(**kwargs).to_json())
    n = next(n for n, i in enumerate(d["items"]) if i["status"] == "skipped")
    d["items"][n]["skip_reason"] = "CANARY free text"
    with pytest.raises(ValidationError, match="recognised code"):
        RunResults.model_validate(d)


# --- perturbation metadata ----------------------------------------------------

def test_metadata_text_never_reaches_the_record():
    res = build_results(**run_pipeline(n=6))
    kwargs = run_pipeline(n=6)
    text = res.to_json()
    for r in kwargs["results"]:
        for key in ("dropped_sentence", "mutation"):
            if key in r.perturbed.answer.metadata:
                assert str(r.perturbed.answer.metadata[key]) not in text
    for item in res.items:
        assert set(item.details) <= {"seed", "typo_rate", "dropped_sentence_index"}


def test_detail_keys_and_values_are_validated_on_load():
    res = build_results(**run_pipeline())
    n = next(n for n, i in enumerate(res.items) if i.details)
    for mutate, match in [
        (lambda i: i["details"].update({"note": "CANARY text"}), "must not be a string"),
        (lambda i: i["details"].update({"seed": "12 CANARY"}), "decimal string"),
        (lambda i: i["details"].update({"seed": 12}), "decimal string"),
        (lambda i: i["details"].update({"not a name": 1}), "plain name"),
        (lambda i: i["omitted_detail_keys"].append("CANARY text /Users"), "plain name"),
    ]:
        d = json.loads(res.to_json())
        mutate(d["items"][n])
        with pytest.raises(ValidationError, match=match):
            RunResults.model_validate(d)


def test_unusual_metadata_key_names_are_not_echoed():
    _, omitted = allowlisted_details({"CANARY text /Users/x": 1, "dropped_sentence": "t"})
    assert omitted == ["<invalid_key>", "dropped_sentence"]
    assert not any("CANARY" in k for k in omitted)


# --- seeds --------------------------------------------------------------------

def test_derived_seeds_are_strings_and_no_json_integer_exceeds_2_to_the_53():
    kwargs = run_pipeline(n=6)
    res = build_results(**kwargs)
    actual = {r.perturbed.answer.id: r.perturbed.answer.metadata["seed"]
              for r in kwargs["results"] if "seed" in r.perturbed.answer.metadata}
    assert max(actual.values()) > 2**53  # the case this exists for
    for item in res.items:
        if "seed" in item.details:
            assert isinstance(item.details["seed"], str)
            assert int(item.details["seed"]) == actual[item.variant_id]
    ints = []
    json.loads(res.to_json(), parse_int=lambda t: ints.append(int(t)) or int(t))
    assert max(ints) <= 2**53


@pytest.mark.parametrize("seed", [0, 2**53, 2**53 + 1, 2**63, 2**64 - 1])
def test_seed_string_round_trips_exactly(seed):
    kept, _ = allowlisted_details({"seed": seed})
    assert kept == {"seed": str(seed)}
    assert int(json.loads(json.dumps(kept))["seed"]) == seed
    if seed in (2**53 + 1, 2**64 - 1):  # what a JavaScript number would have done to these
        assert int(float(seed)) != seed


def test_base_seed_stays_a_number():
    res = build_results(**run_pipeline())
    d = json.loads(res.to_json())
    assert d["run"]["seed"]["value"] == 7 and d["experiment"]["seed"] == 7


# --- nothing environmental ----------------------------------------------------

def test_record_does_not_depend_on_the_environment(monkeypatch):
    before = build_results(**run_pipeline()).to_json()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "plainvalue-without-prefix-9876")
    monkeypatch.setenv("MONKEY_NAME", "bananas-bananas")
    monkeypatch.setenv("HOME", "/Users/canary-home")
    after = build_results(**run_pipeline()).to_json()
    assert before == after
    assert "plainvalue" not in after and "canary-home" not in after


def test_dataset_directory_path_is_not_recorded(tmp_path):
    from evalharness.fixtures.loader import load_answers_from_dir
    root = tmp_path / "canary_private_dir"
    root.mkdir()
    for i in range(3):
        (root / f"student_{i}.txt").write_text(
            f"CANARY-TEXT-{i}. This answer discusses federalism because it matters. "
            f"It was written in 1976 and again in 1982.", encoding="utf-8")
    answers = load_answers_from_dir(root)
    res = build_results(**run_pipeline(answers=answers, dataset_source="directory"))
    text = res.to_json()
    assert res.run.dataset_source == "directory"
    assert [r.id for r in res.references] == [a.id for a in answers]
    assert "canary_private_dir" not in text and str(tmp_path) not in text
    assert "CANARY-TEXT" not in text
