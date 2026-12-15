"""Step 5a: the run-results models and ``build_results`` (schema, counts, null mappings,
failed runs, loading rules, hash and determinism). Privacy, perturbation metadata and
cross-record validation have their own files."""
import json
import math
import os
import subprocess
import sys

import pytest
from pydantic import ValidationError

from tests.results_helpers import run_pipeline
from evalharness.fixtures.loader import load_demo_answers
from evalharness.metrics import (
    SkippedVariant,
    invariance_rate,
    regression_precision_at_recall,
    regression_signal,
)
from evalharness.perturbations.registry import ALL_PERTURBATIONS
from evalharness.results import (
    ExecutionInfo,
    RunResults,
    allowlisted_details,
    build_results,
    error_record_from_exception,
)
from evalharness.types import ALL_CRITERIA


@pytest.fixture(scope="module")
def completed():
    kwargs = run_pipeline()
    return kwargs, build_results(**kwargs)


ERR_DICT = {
    "stage": "variant_scoring", "category": "unexpected_error", "type": "X",
    "description": "An unexpected error occurred.",
    "reference_id": "r", "perturbation": "p", "variant_id": "r::p",
}


def doc(results):
    return json.loads(results.to_json())


def rebuilt(results, mutate):
    """The record's JSON with ``mutate(dict)`` applied, validated again."""
    data = doc(results)
    mutate(data)
    return RunResults.model_validate(data)


# --- schema and round trip ---------------------------------------------------

def test_completed_record_round_trips_byte_for_byte(completed):
    _, res = completed
    text = res.to_json()
    assert RunResults.from_json(text).to_json() == text
    assert text.endswith("}\n")


def test_top_level_shape_and_key_order(completed):
    _, res = completed
    assert list(doc(res)) == [
        "kind", "schema_version", "status", "experiment", "run", "rubric", "calibration",
        "references", "perturbations", "items", "metrics", "summary", "warnings", "errors",
        "execution", "content_sha256",
    ]
    d = doc(res)
    assert d["kind"] == "evalharness.run_results" and d["schema_version"] == 1
    assert d["status"] == "completed" and d["errors"] == []


def test_experiment_is_the_runs_experiment_config(completed):
    kwargs, res = completed
    assert res.experiment == kwargs["experiment"]
    assert res.run.seed.value == 7 and res.run.seed.source == "explicit"


def test_generated_seed_source(completed):
    kwargs, _ = completed
    res = build_results(**{**kwargs, "seed_explicit": False})
    assert res.run.seed.source == "generated"


def test_calibration_is_a_reference_not_a_copy(completed):
    kwargs, res = completed
    cal = kwargs["calibration"]
    d = doc(res)["calibration"]
    assert set(d) == {"sha256", "seed", "noise_floor"}
    for c in ALL_CRITERIA:
        assert d["noise_floor"][c] == {
            "sigma": cal.sigma_per_criterion[c], "epsilon": cal.epsilon(c),
        }
    # K, N, fingerprint and identity are not repeated outside `experiment`.
    text = json.dumps(d)
    assert "k_runs" not in text and "fingerprint" not in text and "identity" not in text


def test_rubric_records_criteria_and_hash(completed):
    kwargs, res = completed
    assert res.rubric.sha256 == kwargs["experiment"].evaluator_identity["rubric_sha256"]
    assert list(res.rubric.criteria) == list(ALL_CRITERIA)
    assert (res.rubric.scale_min, res.rubric.scale_max) == (0, 10)


def test_items_follow_reference_then_registry_order(completed):
    _, res = completed
    ids = [i.variant_id for i in res.items]
    expected = [f"{a.id}::{p.name}" for a in load_demo_answers()[:3] for p in ALL_PERTURBATIONS]
    assert ids == [v for v in expected if v in set(ids)]
    assert [p.name for p in res.perturbations] == [p.name for p in ALL_PERTURBATIONS]


# --- counts and metric semantics ---------------------------------------------

def test_summary_counts_add_up(completed):
    kwargs, res = completed
    s = res.summary
    assert (s.n_references, s.n_perturbations, s.n_variants) == (3, 4, 12)
    assert s.scored == len(kwargs["results"]) and s.skipped == len(kwargs["skipped"])
    assert s.errors == 0 and s.not_attempted == 0
    assert s.scored + s.skipped == s.n_variants
    assert s.preserving_scored + s.mutating_scored == s.scored


def test_metrics_equal_the_outcome_objects(completed):
    kwargs, res = completed
    inv, reg = kwargs["invariance"], kwargs["regression"]
    assert (res.metrics.invariance.total, res.metrics.invariance.within_tolerance) == (
        inv.total, inv.within_tolerance)
    assert res.metrics.invariance.rate == inv.rate
    r = res.metrics.regression
    assert r.defined and r.achieved_target == reg.achieved_target
    assert r.achieved_recall == reg.achieved_recall
    assert r.precision == reg.precision_at_operating_point
    assert r.threshold == reg.threshold
    assert (r.true_positives, r.false_positives, r.false_negatives) == (
        reg.true_positives, reg.false_positives, reg.false_negatives)


def test_item_outcomes_use_the_metric_functions(completed):
    kwargs, res = completed
    by_id = {r.perturbed.answer.id: r for r in kwargs["results"]}
    thr = kwargs["regression"].threshold
    for item in res.items:
        if item.status != "scored":
            continue
        r = by_id[item.variant_id]
        assert item.outcome.regression_signal == regression_signal(r)
        assert item.outcome.flagged == (regression_signal(r) >= thr)
        assert item.deltas == {c: round(d, 9) for c, d in r.deltas().items()}


def test_per_perturbation_rates_and_drift_match_metrics(completed):
    kwargs, res = completed
    inv, reg = kwargs["invariance"], kwargs["regression"]
    for p in res.perturbations:
        if p.invariance:
            assert p.invariance.rate == inv.per_perturbation_rate[p.name]
        if p.flag_rate:
            assert p.flag_rate.rate == reg.per_perturbation_flag_rate[p.name]
    assert all(set(p.drift) == set(ALL_CRITERIA) for p in res.perturbations if p.counts.scored)


def test_skipped_variants_are_kept_with_reason(completed):
    kwargs, res = completed
    skipped = [i for i in res.items if i.status == "skipped"]
    assert [i.variant_id for i in skipped] == [
        f"{s.reference_id}::{s.perturbation_name}" for s in kwargs["skipped"]]
    assert all(i.skip_reason and i.scores is None and i.outcome is None for i in skipped)


# --- null mappings -----------------------------------------------------------

def test_no_preserving_variants_gives_null_rate_and_warning():
    kwargs = run_pipeline()
    only_mutating = [r for r in kwargs["results"] if r.perturbed.expected_effect.value == "mutate"]
    kwargs.update(
        results=only_mutating,
        skipped=[s for s in kwargs["skipped"]],
        invariance=invariance_rate([], kwargs["calibration"]),
        regression=regression_precision_at_recall(only_mutating),
    )
    # Drop preserving perturbations from the registry so no variant is owed for them.
    kwargs["perturbations"] = [p for p in ALL_PERTURBATIONS if p.name in ("dropped_clause", "injected_false_fact")]
    kwargs["skipped"] = [s for s in kwargs["skipped"] if s.perturbation_name in ("dropped_clause", "injected_false_fact")]
    res = build_results(**kwargs)
    assert res.metrics.invariance.total == 0 and res.metrics.invariance.rate is None
    assert "no_preserving_variants" in res.warnings
    assert "NaN" not in res.to_json()


def test_no_mutating_variants_gives_undefined_regression():
    kwargs = run_pipeline()
    pres_names = ("paraphrase", "typo_injection")
    kwargs["perturbations"] = [p for p in ALL_PERTURBATIONS if p.name in pres_names]
    kwargs["results"] = [r for r in kwargs["results"] if r.perturbed.perturbation_name in pres_names]
    kwargs["skipped"] = [s for s in kwargs["skipped"] if s.perturbation_name in pres_names]
    kwargs["invariance"] = invariance_rate(kwargs["results"], kwargs["calibration"])
    kwargs["regression"] = regression_precision_at_recall(kwargs["results"])
    res = build_results(**kwargs)
    r = res.metrics.regression
    assert r.defined is False
    assert (r.achieved_target, r.achieved_recall, r.precision, r.threshold) == (None,) * 4
    assert (r.true_positives, r.false_positives, r.false_negatives) == (0, 0, 0)
    assert all(i.outcome.flagged is None for i in res.items if i.status == "scored")
    assert "no_mutating_variants" in res.warnings
    text = res.to_json()
    assert "Infinity" not in text and "NaN" not in text


def test_nothing_flagged_gives_null_threshold():
    kwargs = run_pipeline()
    mutating = [r for r in kwargs["results"] if r.perturbed.expected_effect.value == "mutate"]
    # Make every mutating variant score exactly like its reference: no signal at all.
    frozen = [r.model_copy(update={"perturbed_eval": r.reference_eval.model_copy(
        update={"answer_id": r.perturbed.answer.id})}) for r in mutating]
    kwargs["results"] = frozen
    kwargs["perturbations"] = [p for p in ALL_PERTURBATIONS if p.name in ("dropped_clause", "injected_false_fact")]
    kwargs["skipped"] = [s for s in kwargs["skipped"] if s.perturbation_name in ("dropped_clause", "injected_false_fact")]
    kwargs["invariance"] = invariance_rate([], kwargs["calibration"])
    kwargs["regression"] = regression_precision_at_recall(frozen)
    assert math.isinf(kwargs["regression"].threshold)
    res = build_results(**kwargs)
    r = res.metrics.regression
    assert r.defined and r.threshold is None and r.true_positives == 0
    assert "Infinity" not in res.to_json()


def test_all_variants_skipped_is_valid():
    kwargs = run_pipeline()
    kwargs["results"] = []
    kwargs["skipped"] = [
        SkippedVariant(a.id, p.name, "text_unchanged")
        for a in kwargs["references"] for p in ALL_PERTURBATIONS
    ]
    kwargs["invariance"] = invariance_rate([], kwargs["calibration"])
    kwargs["regression"] = regression_precision_at_recall([])
    res = build_results(**kwargs)
    assert res.summary.scored == 0 and res.summary.skipped == 12
    assert {"no_preserving_variants", "no_mutating_variants"} <= set(res.warnings)
    assert all(p.drift is None and p.invariance is None for p in res.perturbations)


def test_target_recall_unachieved_warning(completed):
    _, res = completed
    assert res.metrics.regression.achieved_target is False
    assert "target_recall_unachieved" in res.warnings


# --- failed runs -------------------------------------------------------------

def failed_record(**kw):
    probe = run_pipeline(**kw)
    target = next(
        (r.reference.id, r.perturbed.perturbation_name) for r in probe["results"][2:3]
    )
    return build_results(**run_pipeline(fail_variant=target, **kw)), target


def test_failed_run_keeps_completed_work_and_records_the_error():
    res, (ref_id, pert) = failed_record()
    assert res.status == "failed" and res.metrics is None
    assert [e.variant_id for e in res.errors] == [f"{ref_id}::{pert}"]
    assert res.errors[0].stage == "variant_scoring" and res.errors[0].type == "RuntimeError"
    statuses = {i.variant_id: i.status for i in res.items}
    assert statuses[f"{ref_id}::{pert}"] == "error"
    assert sum(s == "scored" for s in statuses.values()) >= 2
    s = res.summary
    assert s.errors == 1 and s.not_attempted > 0
    assert s.scored + s.skipped + s.errors + s.not_attempted == s.n_variants
    assert all(i.outcome is None for i in res.items)
    assert all(p.invariance is None and p.flag_rate is None and p.drift is None
               for p in res.perturbations)
    assert doc(res)["metrics"] is None


def test_failed_run_round_trips():
    res, _ = failed_record()
    assert RunResults.from_json(res.to_json()).to_json() == res.to_json()


def test_reference_scoring_failure_marks_reference_and_leaves_rest_not_attempted():
    kwargs = run_pipeline()
    answers = kwargs["references"]
    err = error_record_from_exception(
        RuntimeError("API down"), stage="reference_scoring", reference_id=answers[1].id)
    evals = {answers[0].id: kwargs["reference_evals"][answers[0].id]}
    res = build_results(**{**kwargs, "reference_evals": evals, "results": [], "skipped": [],
                           "errors": [err], "invariance": None, "regression": None})
    assert [r.status for r in res.references] == ["scored", "error", "not_attempted"]
    assert res.items == [] and res.summary.not_attempted == 12
    assert res.references[1].scores is None


def test_failed_run_requires_no_metric_inputs(completed):
    kwargs, _ = completed
    err = error_record_from_exception(
        RuntimeError("x"), stage="reference_scoring", reference_id="a1")
    with pytest.raises(ValueError, match="no metrics"):
        build_results(**{**kwargs, "errors": [err]})


def test_completed_run_requires_metric_inputs(completed):
    kwargs, _ = completed
    with pytest.raises(ValueError, match="requires both"):
        build_results(**{**kwargs, "invariance": None})


def test_variant_error_stage_needs_a_perturbation():
    with pytest.raises(ValidationError, match="needs perturbation"):
        error_record_from_exception(RuntimeError("x"), stage="variant_scoring", reference_id="a1")


# --- builder input validation ------------------------------------------------

def test_legacy_calibration_is_refused(completed):
    kwargs, _ = completed
    legacy = kwargs["calibration"].model_copy(update={"experiment": None})
    with pytest.raises(ValueError, match="legacy calibration"):
        build_results(**{**kwargs, "calibration": legacy})


def test_variant_in_two_lists_is_refused(completed):
    kwargs, _ = completed
    r = kwargs["results"][0]
    dup = SkippedVariant(r.reference.id, r.perturbed.perturbation_name, "x")
    with pytest.raises(ValueError, match="more than once"):
        build_results(**{**kwargs, "skipped": [*kwargs["skipped"], dup]})


def test_unknown_reference_in_results_is_refused(completed):
    kwargs, _ = completed
    with pytest.raises(ValueError, match="unknown"):
        build_results(**{**kwargs, "skipped": [SkippedVariant("nope", "paraphrase", "x")]})


def test_inconsistent_metric_outcome_is_refused(completed):
    kwargs, _ = completed
    wrong = regression_precision_at_recall(kwargs["results"][:2])
    with pytest.raises(ValueError):
        build_results(**{**kwargs, "regression": wrong})


def test_scores_against_a_different_reference_are_refused(completed):
    kwargs, _ = completed
    other = dict(kwargs["reference_evals"])
    first = kwargs["results"][0].reference.id
    other[first] = next(v for k, v in other.items() if k != first)
    with pytest.raises(ValueError, match="different reference score"):
        build_results(**{**kwargs, "reference_evals": other})


# --- validation of loaded data ----------------------------------------------

def test_newer_schema_version_is_rejected(completed):
    _, res = completed
    with pytest.raises(ValidationError, match="newer harness"):
        rebuilt(res, lambda d: d.update(schema_version=2))


def test_wrong_kind_is_rejected(completed):
    _, res = completed
    with pytest.raises(ValidationError, match="not a run-results file"):
        rebuilt(res, lambda d: d.update(kind="evalharness.calibration"))


def test_calibration_file_is_not_accepted_as_results(completed):
    kwargs, _ = completed
    with pytest.raises(ValidationError):
        RunResults.model_validate(kwargs["calibration"].model_dump(mode="json"))


def test_unknown_fields_are_ignored_at_every_level(completed):
    _, res = completed

    def add(d):
        d["future_top"] = 1
        d["run"]["future"] = {"x": 1}
        d["items"][0]["future"] = "y"
        d["metrics"]["regression"]["future"] = 2

    loaded = rebuilt(res, add)
    assert "future_top" not in loaded.to_json()
    assert loaded.items == res.items


@pytest.mark.parametrize("field", ["experiment", "run", "rubric", "calibration", "summary",
                                   "execution", "content_sha256", "status", "items", "kind"])
def test_required_fields(completed, field):
    _, res = completed
    with pytest.raises(ValidationError):
        rebuilt(res, lambda d: d.pop(field))


@pytest.mark.parametrize("path,value", [
    (("run", "seed", "value"), "7"),
    (("run", "seed", "value"), True),
    (("run", "seed", "value"), -1),
    (("summary", "scored"), 1.5),
    (("summary", "scored"), "9"),
    (("status",), "done"),
    (("content_sha256",), "abc"),
    (("execution", "generated_at"), "yesterday"),
    (("execution", "generated_at"), "2026-12-14T09:30:00"),
])
def test_strict_types(completed, path, value):
    _, res = completed

    def poke(d):
        node = d
        for p in path[:-1]:
            node = node[p]
        node[path[-1]] = value

    with pytest.raises(ValidationError):
        rebuilt(res, poke)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_numbers_are_rejected_on_load(completed, token):
    _, res = completed
    text = res.to_json().replace('"duration_seconds": 1.5', f'"duration_seconds": {token}')
    assert token in text
    with pytest.raises(ValidationError):
        RunResults.from_json(text)


def test_non_finite_floats_are_rejected_in_models(completed):
    _, res = completed
    for bad in (math.nan, math.inf):
        with pytest.raises(ValidationError):
            rebuilt(res, lambda d: d["execution"].update(duration_seconds=bad))
        with pytest.raises(ValidationError):
            rebuilt(res, lambda d: d["calibration"]["noise_floor"]["depth"].update(sigma=bad))


def test_out_of_range_scores_are_rejected(completed):
    _, res = completed
    scored = next(n for n, i in enumerate(res.items) if i.status == "scored")
    with pytest.raises(ValidationError):
        rebuilt(res, lambda d: d["items"][scored]["scores"].update(depth=10.5))


# --- cross-field invariants --------------------------------------------------

def first_scored(res, effect):
    return next(n for n, i in enumerate(res.items) if i.status == "scored" and i.expected_effect == effect)


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d["summary"].update(scored=d["summary"]["scored"] + 1), "summary.scored"),
    (lambda d: d["summary"].update(n_variants=99), "summary.n_variants"),
    (lambda d: d["perturbations"][0]["counts"].update(scored=0), "counts"),
    (lambda d: d["metrics"]["invariance"].update(within_tolerance=0), "invariance"),
    (lambda d: d["metrics"]["regression"].update(true_positives=0), "TP/FP/FN"),
    (lambda d: d["metrics"]["regression"].update(threshold=9.0), "threshold"),
    (lambda d: d.update(metrics=None), "requires metrics"),
    (lambda d: d.update(errors=[dict(ERR_DICT, reference_id=d["references"][0]["id"],
        perturbation="paraphrase", variant_id=d["references"][0]["id"] + "::paraphrase")]),
     "names variant"),
    (lambda d: d.update(status="failed"), "requires at least one error"),
    (lambda d: d["items"].append(dict(d["items"][0])), "duplicate item"),
    (lambda d: d["items"][0].update(variant_id="x::y"), "variant_id"),
    (lambda d: d["items"][0].update(perturbation="nope"), "unknown perturbation"),
    (lambda d: d["items"][0].update(reference_id="nope"), "unknown reference"),
    (lambda d: d["references"][0].update(scores=None), "scores must be present"),
    (lambda d: d["experiment"].update(n_reference_answers=7), "n_reference_answers"),
    (lambda d: d["rubric"]["criteria"].pop("depth"), "criteria"),
    (lambda d: d["perturbations"][0].update(drift=None), "drift"),
])
def test_cross_field_invariants(completed, mutate, match):
    _, res = completed
    with pytest.raises(ValidationError, match=match):
        rebuilt(res, mutate)


def test_delta_must_be_perturbed_minus_reference(completed):
    _, res = completed
    n = first_scored(res, "preserve")
    with pytest.raises(ValidationError, match="delta"):
        rebuilt(res, lambda d: d["items"][n]["deltas"].update(depth=d["items"][n]["deltas"]["depth"] + 1))


def test_flagged_must_follow_threshold(completed):
    _, res = completed
    n = first_scored(res, "preserve")
    with pytest.raises(ValidationError, match="flagged"):
        rebuilt(res, lambda d: d["items"][n]["outcome"].update(
            flagged=not d["items"][n]["outcome"]["flagged"]))


def test_within_tolerance_only_on_preserve_items(completed):
    _, res = completed
    n = first_scored(res, "mutate")
    with pytest.raises(ValidationError, match="within_tolerance"):
        rebuilt(res, lambda d: d["items"][n]["outcome"].update(within_tolerance=True))


def test_skip_reason_must_match_status():
    kwargs = run_pipeline()
    moved = kwargs["results"][0]
    kwargs["results"] = kwargs["results"][1:]
    kwargs["skipped"] = [SkippedVariant(
        moved.reference.id, moved.perturbed.perturbation_name, "text_unchanged")]
    kwargs["invariance"] = invariance_rate(
        [r for r in kwargs["results"] if r.perturbed.expected_effect.value == "preserve"],
        kwargs["calibration"])
    kwargs["regression"] = regression_precision_at_recall(kwargs["results"])
    res = build_results(**kwargs)
    n = next(n for n, i in enumerate(res.items) if i.status == "skipped")
    with pytest.raises(ValidationError, match="skip_reason"):
        rebuilt(res, lambda d: d["items"][n].update(skip_reason=None))


def test_effect_tags_are_consistent(completed):
    _, res = completed
    mut = next(n for n, p in enumerate(res.perturbations) if p.expected_effect == "mutate")
    with pytest.raises(ValidationError, match="target_criterion"):
        rebuilt(res, lambda d: d["perturbations"][mut].update(target_criterion=None))


def test_failed_record_rejects_metrics_and_outcomes():
    res, _ = failed_record()
    with pytest.raises(ValidationError, match="must not have metrics"):
        rebuilt(res, lambda d: d.update(metrics=doc(build_results(**run_pipeline()))["metrics"]))
    with pytest.raises(ValidationError, match="warnings"):
        rebuilt(res, lambda d: d.update(warnings=["no_mutating_variants"]))


def test_error_item_needs_an_error_entry():
    res, _ = failed_record()
    with pytest.raises(ValidationError, match="no such item|no matching errors"):
        rebuilt(res, lambda d: d.update(errors=[dict(ERR_DICT, reference_id=d["references"][0]["id"],
                perturbation="paraphrase", variant_id=d["references"][0]["id"] + "::paraphrase")]))


# --- content_sha256 and determinism -----------------------------------------

def test_content_hash_verifies_and_detects_edits(completed):
    _, res = completed
    assert res.verify_content_sha256()
    # An edit the validators cannot catch (a description) is caught by the checksum.
    edited = rebuilt(res, lambda d: d["rubric"]["criteria"].update(depth="edited"))
    assert edited.verify_content_sha256() is False


def test_content_hash_excludes_only_execution_and_itself(completed):
    kwargs, res = completed
    other_exec = ExecutionInfo(
        generated_at="2030-01-01T00:00:00+00:00", duration_seconds=99.0,
        calibration_source="loaded", evaluator_calls={"calibration": 0})
    again = build_results(**{**kwargs, "execution": other_exec})
    assert again.content_sha256 == res.content_sha256
    assert again.to_json() != res.to_json()
    changed = build_results(**{**kwargs, "seed": 8})
    assert changed.content_sha256 != res.content_sha256


def test_content_hash_follows_the_documented_procedure(completed):
    import hashlib
    _, res = completed
    payload = {k: v for k, v in doc(res).items() if k not in ("execution", "content_sha256")}
    payload["experiment"] = {k: v for k, v in payload["experiment"].items()
                             if k not in ("harness_version", "python_version")}
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=True,
                           separators=(",", ":"), allow_nan=False)
    assert hashlib.sha256(canonical.encode()).hexdigest() == res.content_sha256


def test_file_from_a_newer_writer_loads_but_its_checksum_does_not_verify(completed):
    """A newer writer's checksum covers the field it added; this version cannot know it."""
    import hashlib
    _, res = completed
    d = doc(res)
    d["future_field"] = {"a": 1}
    payload = {k: v for k, v in d.items() if k not in ("execution", "content_sha256")}
    payload["experiment"] = {k: v for k, v in payload["experiment"].items()
                             if k not in ("harness_version", "python_version")}
    d["content_sha256"] = hashlib.sha256(json.dumps(
        payload, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()
    loaded = RunResults.model_validate(d)  # unknown fields are ignored, not rejected
    assert "future_field" not in loaded.model_dump_json()
    assert loaded.verify_content_sha256() is False  # documented limitation
    with pytest.raises(ValueError, match="content_sha256"):
        loaded.to_json()  # a record that cannot be verified is not re-serialised


def test_content_hash_ignores_environment_provenance(completed):
    kwargs, res = completed
    other_env = kwargs["experiment"].model_copy(
        update={"harness_version": "9.9.9", "python_version": "3.99.0"})
    again = build_results(**{**kwargs, "experiment": other_env})
    assert again.content_sha256 == res.content_sha256 and again.verify_content_sha256()
    assert again.to_json() != res.to_json()  # still recorded as provenance
    cal = kwargs["calibration"]
    old_cal = cal.model_copy(update={"experiment": cal.experiment.model_copy(
        update={"harness_version": "0.0.1", "python_version": "3.10.0"})})
    assert build_results(**{**kwargs, "calibration": old_cal}).content_sha256 == res.content_sha256
    assert build_results(**{**kwargs, "calibration": old_cal}).calibration.sha256 == res.calibration.sha256


def test_content_hash_does_change_with_the_experiment(completed):
    kwargs, res = completed
    other = kwargs["experiment"].model_copy(update={"evaluator_name": "other"})
    assert build_results(**{**kwargs, "experiment": other}).content_sha256 != res.content_sha256


def test_kind_is_mandatory(completed):
    _, res = completed
    with pytest.raises(ValidationError, match="not a run-results file"):
        rebuilt(res, lambda d: d.pop("kind"))


def test_freezing_is_shallow_and_the_checksum_notices(completed):
    """Documented behaviour: attributes are frozen, nested containers are not."""
    _, res = completed
    copy = RunResults.from_json(res.to_json())
    with pytest.raises(ValidationError):
        copy.status = "failed"
    copy.items[0].scores["depth"] = 0.0 if copy.items[0].scores["depth"] else 1.0
    assert copy.verify_content_sha256() is False


def test_same_inputs_give_identical_bytes(completed):
    kwargs, res = completed
    assert build_results(**run_pipeline()).to_json() == res.to_json()


def test_identical_across_processes_with_different_hash_seeds(tmp_path):
    code = (
        "import sys; sys.path.insert(0, 'tests');"
        "from tests.results_helpers import run_pipeline; from evalharness.results import build_results;"
        "print(build_results(**run_pipeline()).to_json(), end='')"
    )
    outs = set()
    for hash_seed in ("1", "2", "random"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        proc = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True,
                              text=True, check=True, cwd=os.path.dirname(os.path.dirname(__file__)))
        outs.add(proc.stdout)
    assert len(outs) == 1


def test_json_has_no_non_finite_tokens(completed):
    _, res = completed
    text = res.to_json()
    for token in ("NaN", "Infinity"):
        assert token not in text
    json.loads(text, parse_constant=lambda c: pytest.fail(f"non-finite constant {c}"))


def test_json_schema_is_exportable_and_names_the_kind():
    schema = RunResults.model_json_schema()
    assert schema["properties"]["kind"]["const"] == "evalharness.run_results"
    assert json.dumps(schema, sort_keys=True) == json.dumps(RunResults.model_json_schema(), sort_keys=True)


# --- privacy -----------------------------------------------------------------

def test_no_answer_text_paths_or_environment_in_the_record(completed, monkeypatch):
    kwargs, res = completed
    text = res.to_json()
    for a in kwargs["references"]:
        assert a.text not in text
        assert a.text[:40] not in text
    for r in kwargs["results"]:
        assert r.perturbed.answer.text[:40] not in text
        meta = r.perturbed.answer.metadata
        for key in ("dropped_sentence", "mutation"):
            if key in meta:
                assert str(meta[key]) not in text
    assert os.path.expanduser("~") not in text
    assert "/Users/" not in text and "/tmp" not in text


def test_dropped_clause_metadata_is_omitted_by_name_only(completed):
    _, res = completed
    item = next(i for i in res.items if i.perturbation == "dropped_clause" and i.status == "scored")
    assert item.details == {"dropped_sentence_index": item.details["dropped_sentence_index"]}
    assert item.omitted_detail_keys == ["dropped_sentence"]


def test_allowlisted_details():
    kept, omitted = allowlisted_details({
        "seed": 5, "typo_rate": 0.02, "dropped_sentence_index": 1,
        "dropped_sentence": "secret text", "mutation": "year 1976->1979",
        "identity_fallback": "x", "extra": [1],
    })
    assert kept == {"dropped_sentence_index": 1, "seed": "5", "typo_rate": 0.02}
    assert omitted == ["dropped_sentence", "extra", "identity_fallback", "mutation"]


@pytest.mark.parametrize("meta", [
    {"seed": "5"}, {"seed": True}, {"seed": 1.5}, {"typo_rate": "0.02"},
    {"typo_rate": math.nan}, {"typo_rate": math.inf}, {"dropped_sentence_index": "1"},
    {"seed": -1}, {"seed": 2**64}, {"dropped_sentence_index": -1},
])
def test_allowlisted_keys_with_wrong_types_are_omitted(meta):
    kept, omitted = allowlisted_details(meta)
    assert kept == {} and omitted == list(meta)
