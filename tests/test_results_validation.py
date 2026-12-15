"""Step 5a corrections: perturbation metadata without ``apply``, metric validation,
cross-record consistency of partial runs, and independent oracles for the metrics."""
import json
import random
import re
import tempfile
from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.results_helpers import run_pipeline, with_clear_signal
from evalharness.fixtures.loader import load_demo_answers
from evalharness.metrics import invariance_rate, regression_precision_at_recall
from evalharness.perturbations.registry import (
    ALL_PERTURBATIONS,
    MUTATING_PERTURBATIONS,
    PRESERVING_PERTURBATIONS,
)
from evalharness.report import emit_markdown, format_percent
from evalharness.results import (
    RunResults,
    build_results,
    describe_perturbation,
    error_record_from_exception,
)
from evalharness.types import ALL_CRITERIA, ExpectedEffect, PerturbedAnswer


def doc(res):
    return json.loads(res.to_json())


# --- perturbation metadata is declared, never probed -------------------------

class Stub:
    name = "stub"
    expected_effect = ExpectedEffect.PRESERVE
    target_criterion = None
    expected_direction = None

    def __init__(self):
        self.applied = []

    def apply(self, answer, seed=0):
        self.applied.append(answer.id)
        raise AssertionError("apply must not be called to describe a perturbation")


def test_describing_a_perturbation_never_calls_apply():
    stub = Stub()
    assert describe_perturbation(stub) == ("preserve", None, None)
    assert stub.applied == []


def test_building_results_never_calls_apply(monkeypatch):
    kwargs = run_pipeline()  # real runs happen before the patch

    def boom(self, answer, seed=0):
        raise AssertionError("apply was called by build_results")

    for p in ALL_PERTURBATIONS:
        monkeypatch.setattr(type(p), "apply", boom)
    assert build_results(**kwargs).status == "completed"


def test_describing_perturbations_leaves_global_random_state_alone():
    kwargs = run_pipeline()
    random.seed(1234)
    state = random.getstate()
    for p in ALL_PERTURBATIONS:
        describe_perturbation(p)
    build_results(**kwargs)
    assert random.getstate() == state


def test_expected_values_of_built_ins():
    got = {p.name: describe_perturbation(p) for p in ALL_PERTURBATIONS}
    assert got == {
        "paraphrase": ("preserve", None, None),
        "typo_injection": ("preserve", None, None),
        "dropped_clause": ("mutate", "depth", "down"),
        "injected_false_fact": ("mutate", "facts", "down"),
    }


@pytest.mark.parametrize("seed", [0, 1, 99, 2**40])
def test_declared_metadata_equals_what_apply_returns(seed):
    """The class attributes and the tags on real output cannot drift apart."""
    for answer in load_demo_answers():
        for p in ALL_PERTURBATIONS:
            out = p.apply(answer, seed=seed)
            assert (out.expected_effect.value, out.target_criterion, out.expected_direction) == \
                describe_perturbation(p), (p.name, answer.id)


def test_registry_lists_follow_the_declared_effect():
    assert [p.name for p in PRESERVING_PERTURBATIONS] == ["paraphrase", "typo_injection"]
    assert [p.name for p in MUTATING_PERTURBATIONS] == ["dropped_clause", "injected_false_fact"]


class Exploding(Stub):
    name = "exploding"
    expected_effect = ExpectedEffect.MUTATE
    target_criterion = "depth"
    expected_direction = "down"


def test_failure_of_a_perturbations_apply_can_still_be_recorded():
    kwargs = run_pipeline()
    first = kwargs["references"][0]
    exploding = Exploding()
    with pytest.raises(AssertionError):
        exploding.apply(first)  # it really does raise
    err = error_record_from_exception(
        RuntimeError("apply exploded"), stage="perturbation_apply",
        reference_id=first.id, perturbation="exploding")
    res = build_results(**{
        **kwargs,
        "perturbations": [*ALL_PERTURBATIONS, exploding],
        "results": [r for r in kwargs["results"] if r.reference.id == first.id],
        "skipped": [s for s in kwargs["skipped"] if s.reference_id == first.id],
        "errors": [err], "invariance": None, "regression": None,
    })
    assert res.status == "failed" and res.metrics is None
    failed = [i for i in res.items if i.status == "error"]
    assert [i.variant_id for i in failed] == [f"{first.id}::exploding"]
    assert (failed[0].expected_effect, failed[0].target_criterion) == ("mutate", "depth")
    assert res.errors[0].category == "perturbation_failed"
    s = res.summary
    assert s.n_variants == 3 * 5 and s.errors == 1
    assert s.scored + s.skipped + s.errors + s.not_attempted == s.n_variants
    assert RunResults.from_json(res.to_json()).to_json() == res.to_json()


def make(**attrs):
    return type("P", (), {"name": "p", "apply": lambda self, a, seed=0: None, **attrs})()


@pytest.mark.parametrize("perturbation,match", [
    (type("P", (), {"name": "p"})(), "must declare expected_effect, target_criterion, expected_direction"),
    (make(expected_effect=ExpectedEffect.PRESERVE), "must declare target_criterion, expected_direction"),
    (make(expected_effect="bogus", target_criterion=None, expected_direction=None), "'preserve' or 'mutate'"),
    (make(expected_effect=None, target_criterion=None, expected_direction=None), "'preserve' or 'mutate'"),
    (make(expected_effect="mutate", target_criterion=None, expected_direction="down"), "target_criterion must be one of"),
    (make(expected_effect="mutate", target_criterion="nope", expected_direction="down"), "target_criterion must be one of"),
    (make(expected_effect="mutate", target_criterion="depth", expected_direction="sideways"), "expected_direction 'down' or 'up'"),
    (make(expected_effect="preserve", target_criterion="depth", expected_direction=None), "must be None"),
    (make(expected_effect="preserve", target_criterion=None, expected_direction="down"), "must be None"),
    (make(name="", expected_effect="preserve", target_criterion=None, expected_direction=None), "non-empty string 'name'"),
])
def test_missing_or_invalid_metadata_is_a_clear_error(perturbation, match):
    with pytest.raises(ValueError, match=match):
        describe_perturbation(perturbation)


def test_build_results_rejects_a_perturbation_without_metadata():
    kwargs = run_pipeline()
    bad = type("P", (), {"name": "extra", "apply": lambda self, a, seed=0: None})()
    with pytest.raises(ValueError, match="must declare"):
        build_results(**{**kwargs, "perturbations": [*ALL_PERTURBATIONS, bad]})


def test_a_scored_variant_that_contradicts_the_declaration_is_rejected():
    kwargs = run_pipeline()
    r = kwargs["results"][0]
    other = PerturbedAnswer(
        perturbation_name=r.perturbed.perturbation_name, expected_effect=ExpectedEffect.MUTATE,
        target_criterion="facts", expected_direction="down", reference_id=r.reference.id,
        answer=r.perturbed.answer)
    kwargs["results"] = [r.model_copy(update={"perturbed": other}), *kwargs["results"][1:]]
    with pytest.raises(ValueError, match="disagrees with its perturbation"):
        build_results(**kwargs)


# --- achieved_target is validated against recall and target -------------------

def edit(res, mutate):
    d = doc(res)
    mutate(d)
    return RunResults.model_validate(d)


def test_achieved_target_false_branch():
    res = build_results(**run_pipeline(seed=2, n=6))
    reg = res.metrics.regression
    assert reg.achieved_recall < reg.target_recall and reg.achieved_target is False
    with pytest.raises(ValidationError, match="achieved_recall >= target_recall"):
        edit(res, lambda d: d["metrics"]["regression"].update(achieved_target=True))


def test_achieved_target_true_branch():
    res = build_results(**with_clear_signal(run_pipeline(seed=2, n=6)))
    reg = res.metrics.regression
    assert reg.achieved_recall >= reg.target_recall and reg.achieved_target is True
    assert res.warnings == [] and (reg.true_positives, reg.false_positives, reg.false_negatives) == (12, 0, 0)
    with pytest.raises(ValidationError, match="achieved_recall >= target_recall"):
        edit(res, lambda d: d["metrics"]["regression"].update(achieved_target=False))


def test_exactly_at_the_target_counts_as_achieved():
    kwargs = with_clear_signal(run_pipeline(seed=2, n=6))
    res = build_results(**kwargs)
    assert res.metrics.regression.achieved_recall == 1.0
    again = build_results(**{**kwargs, "target_recall": 1.0,
                             "regression": regression_precision_at_recall(kwargs["results"], target_recall=1.0)})
    assert again.metrics.regression.achieved_target is True


def test_outcome_computed_for_another_target_is_rejected():
    kwargs = run_pipeline(seed=2, n=6)
    easy = regression_precision_at_recall(kwargs["results"], target_recall=0.5)
    assert easy.achieved_target  # recall 0.5 meets a 0.5 target...
    with pytest.raises(ValueError, match="achieved_recall >= target_recall"):
        build_results(**{**kwargs, "regression": easy})  # ...but not the recorded 0.9
    clear = with_clear_signal(kwargs)
    strict = regression_precision_at_recall(clear["results"], target_recall=1.0)
    ok = build_results(**{**clear, "regression": strict, "target_recall": 1.0})
    assert ok.run.target_recall == 1.0
    hard = regression_precision_at_recall(kwargs["results"], target_recall=0.9)
    with pytest.raises(ValueError, match="achieved_recall >= target_recall"):
        build_results(**{**kwargs, "regression": hard, "target_recall": 0.4})


# --- cross-record consistency of failed and partial runs ---------------------

def reference_failure(index, n=3):
    """A run that failed while scoring reference ``index`` (earlier ones scored)."""
    kwargs = run_pipeline(n=n)
    refs = kwargs["references"]
    err = error_record_from_exception(
        RuntimeError("down"), stage="reference_scoring", reference_id=refs[index].id)
    return build_results(**{
        **kwargs,
        "reference_evals": {r.id: kwargs["reference_evals"][r.id] for r in refs[:index]},
        "results": [], "skipped": [], "errors": [err], "invariance": None, "regression": None,
    })


def variant_failure(target=None):
    probe = run_pipeline()
    target = target or (probe["results"][5].reference.id, probe["results"][5].perturbed.perturbation_name)
    return build_results(**run_pipeline(fail_variant=target))


@pytest.mark.parametrize("make_record", [
    lambda: reference_failure(0),
    lambda: reference_failure(1),
    lambda: reference_failure(2),
    lambda: variant_failure(),
    lambda: variant_failure((load_demo_answers()[0].id, "paraphrase")),
])
def test_legitimate_partial_failures_are_accepted_and_round_trip(make_record):
    res = make_record()
    assert res.status == "failed"
    assert RunResults.from_json(res.to_json()).to_json() == res.to_json()
    s = res.summary
    assert s.scored + s.skipped + s.errors + s.not_attempted == s.n_variants
    assert res.verify_content_sha256()


def test_reference_failure_statuses_are_ordered_scored_error_not_attempted():
    res = reference_failure(1)
    assert [r.status for r in res.references] == ["scored", "error", "not_attempted"]
    assert res.items == [] and res.summary.not_attempted == 12 and res.summary.errors == 0


def test_variant_failure_with_skipped_and_scored_items_before_it():
    res = variant_failure()
    statuses = [i.status for i in res.items]
    assert statuses.count("error") == 1 and statuses[-1] == "error"
    assert "scored" in statuses
    assert [r.status for r in res.references] == ["scored"] * 3


def test_a_scored_reference_cannot_also_have_a_reference_scoring_error():
    res = variant_failure()
    ref = res.references[0].id
    with pytest.raises(ValidationError, match="reference_scoring error but its status is 'scored'"):
        edit(res, lambda d: d["errors"].append({
            "stage": "reference_scoring", "category": "evaluator_raised", "type": "X",
            "description": "The evaluator raised an exception while scoring.", "reference_id": ref}))


def test_builder_rejects_a_scored_reference_that_also_errored():
    kwargs = run_pipeline()
    err = error_record_from_exception(
        RuntimeError("x"), stage="reference_scoring", reference_id=kwargs["references"][0].id)
    with pytest.raises(ValueError, match="reference_scoring error but its status is 'scored'"):
        build_results(**{**kwargs, "errors": [err], "invariance": None, "regression": None})


def completed_items_for(ref_id):
    return [i for i in doc(build_results(**run_pipeline()))["items"] if i["reference_id"] == ref_id]


@pytest.mark.parametrize("index,status", [(1, "error"), (2, "not_attempted")])
def test_items_cannot_exist_for_an_unscored_reference(index, status):
    res = reference_failure(1)
    ref = res.references[index].id
    assert res.references[index].status == status
    d = doc(res)
    d["items"] = completed_items_for(ref)[:1]
    with pytest.raises(ValidationError, match="reference is not|not scored"):
        RunResults.model_validate(d)


def test_a_skipped_item_for_an_unscored_reference_is_rejected():
    res = reference_failure(1)
    ref = res.references[2].id
    d = doc(res)
    d["items"] = [{
        "reference_id": ref, "perturbation": "paraphrase", "variant_id": f"{ref}::paraphrase",
        "expected_effect": "preserve", "status": "skipped", "skip_reason": "text_unchanged"}]
    with pytest.raises(ValidationError, match=f"reference '{ref}' is 'not_attempted', not scored"):
        RunResults.model_validate(d)


def test_every_error_maps_to_one_failed_record():
    res = variant_failure()
    ref, pert = doc(res)["errors"][0]["reference_id"], doc(res)["errors"][0]["perturbation"]

    def duplicate(d):
        d["errors"].append(dict(d["errors"][0]))

    with pytest.raises(ValidationError, match="has 2 errors"):
        edit(res, duplicate)

    def orphan(d):
        other = next(p for p in ("paraphrase", "typo_injection", "dropped_clause", "injected_false_fact")
                     if p != pert and not any(i["perturbation"] == p and i["reference_id"] == ref
                                              for i in d["items"]))
        d["errors"].append(dict(d["errors"][0], perturbation=other, variant_id=f"{ref}::{other}"))

    with pytest.raises(ValidationError, match="no such item has status 'error'"):
        edit(res, orphan)

    def unknown_reference(d):
        d["errors"].append(dict(d["errors"][0], reference_id="ghost", variant_id=f"ghost::{pert}"))

    with pytest.raises(ValidationError, match="unknown reference"):
        edit(res, unknown_reference)

    with pytest.raises(ValidationError, match="no matching errors"):
        edit(res, lambda d: d["errors"].__setitem__(slice(None), []))


def test_reference_error_entries_must_map_to_an_errored_reference():
    res = reference_failure(1)
    with pytest.raises(ValidationError, match="expected one"):
        edit(res, lambda d: d["errors"].append(dict(d["errors"][0])))
    with pytest.raises(ValidationError, match="status is 'not_attempted'"):
        edit(res, lambda d: d["errors"][0].update(reference_id=d["references"][2]["id"]))
    with pytest.raises(ValidationError, match="no matching errors"):
        edit(res, lambda d: d["references"][2].update(status="error"))


def test_error_item_whose_entry_is_missing_is_rejected():
    res = variant_failure()
    with pytest.raises(ValidationError):
        edit(res, lambda d: d.update(errors=[]))


def test_failed_status_cannot_be_flipped_to_completed():
    res = variant_failure()
    with pytest.raises(ValidationError):
        edit(res, lambda d: d.update(status="completed"))


def test_completed_status_cannot_hide_an_error():
    res = build_results(**run_pipeline())
    with pytest.raises(ValidationError):
        edit(res, lambda d: d.update(status="failed"))
    with pytest.raises(ValidationError):
        edit(res, lambda d: d["items"][0].update(status="error", scores=None, deltas=None, outcome=None))


# --- independent oracle: recompute everything from raw scores ----------------

def oracle(kwargs, target=0.9):
    """The metrics from raw scores alone: no metric function, no ``results`` module."""
    eps = kwargs["calibration"].epsilon_per_criterion
    rows = []
    for r in kwargs["results"]:
        ref = {s.criterion: s.score for s in r.reference_eval.scores}
        per = {s.criterion: s.score for s in r.perturbed_eval.scores}
        delta = {c: round(per[c] - ref[c], 9) for c in ALL_CRITERIA}
        mutate = r.perturbed.expected_effect.value == "mutate"
        if mutate:
            d = delta[r.perturbed.target_criterion]
            signal = -d if r.perturbed.expected_direction == "down" else d
        else:
            signal = max(-d for d in delta.values())
        rows.append({
            "id": r.perturbed.answer.id, "name": r.perturbed.perturbation_name, "mutate": mutate,
            "delta": delta, "signal": round(max(0.0, signal), 9),
            "within": None if mutate else all(abs(delta[c]) <= round(eps[c], 9) for c in ALL_CRITERIA),
        })
    mut = [x for x in rows if x["mutate"]]
    pre = [x for x in rows if not x["mutate"]]
    out = {"rows": rows, "inv_total": len(pre), "inv_within": sum(x["within"] for x in pre),
           "defined": bool(mut)}
    if not mut:
        return out
    best = None  # (recall, threshold, tp, fp)
    achieved = False
    for t in sorted({x["signal"] for x in rows if x["signal"] > 0}, reverse=True):
        tp = sum(x["signal"] >= t for x in mut)
        fp = sum(x["signal"] >= t for x in pre)
        recall = tp / len(mut)
        if recall >= target:
            best, achieved = (recall, t, tp, fp), True
            break
        if best is None or recall > best[0]:
            best = (recall, t, tp, fp)
    recall, t, tp, fp = best if best else (0.0, None, 0, 0)
    out.update(achieved=achieved, recall=recall, threshold=t, tp=tp, fp=fp, fn=len(mut) - tp,
               precision=(tp / (tp + fp) if tp + fp else 0.0))
    return out


def assert_matches_oracle(res, kwargs, target=0.9):
    o = oracle(kwargs, target)
    m = res.metrics
    assert (m.invariance.total, m.invariance.within_tolerance) == (o["inv_total"], o["inv_within"])
    assert m.invariance.rate == (o["inv_within"] / o["inv_total"] if o["inv_total"] else None)
    reg = m.regression
    assert reg.defined == o["defined"]
    if o["defined"]:
        assert reg.achieved_target == o["achieved"]
        assert reg.achieved_recall == pytest.approx(o["recall"])
        assert reg.threshold == o["threshold"]
        assert (reg.true_positives, reg.false_positives, reg.false_negatives) == (o["tp"], o["fp"], o["fn"])
        assert reg.precision == pytest.approx(o["precision"])
    by_id = {x["id"]: x for x in o["rows"]}
    for item in res.items:
        if item.status != "scored":
            continue
        x = by_id[item.variant_id]
        assert item.deltas == pytest.approx(x["delta"], abs=1e-9)
        assert item.outcome.regression_signal == pytest.approx(x["signal"], abs=1e-9)
        assert item.outcome.within_tolerance == x["within"]
        if o["defined"]:
            assert item.outcome.flagged == (o["threshold"] is not None and x["signal"] >= o["threshold"])
    for p in res.perturbations:
        mine = [x for x in o["rows"] if x["name"] == p.name]
        if not mine:
            assert p.drift is None
            continue
        for c in ALL_CRITERIA:
            assert p.drift[c] == pytest.approx(sum(abs(x["delta"][c]) for x in mine) / len(mine), abs=1e-9)
        if p.invariance:
            assert (p.invariance.hits, p.invariance.total) == (sum(x["within"] for x in mine), len(mine))
        if p.flag_rate and o["defined"]:
            hits = sum(o["threshold"] is not None and x["signal"] >= o["threshold"] for x in mine)
            assert (p.flag_rate.hits, p.flag_rate.total) == (hits, len(mine))
    return o


@pytest.mark.parametrize("seed,n", [(7, 3), (1, 6), (2, 12), (99, 12), (31337, 8)])
def test_metrics_match_an_independent_recomputation(seed, n):
    kwargs = run_pipeline(seed=seed, n=n)
    o = assert_matches_oracle(build_results(**kwargs), kwargs)
    assert o["defined"]


def test_oracle_agrees_when_the_recall_target_is_achieved():
    kwargs = with_clear_signal(run_pipeline(seed=2, n=6))
    res = build_results(**kwargs)
    o = assert_matches_oracle(res, kwargs)
    assert o["achieved"] is True and res.metrics.regression.achieved_target is True
    assert (o["tp"], o["fp"], o["fn"]) == (12, 0, 0) and o["precision"] == 1.0


@pytest.mark.parametrize("target", [0.3, 0.5, 0.75, 1.0])
def test_oracle_agrees_for_other_recall_targets(target):
    kwargs = run_pipeline(seed=2, n=6)
    kwargs["regression"] = regression_precision_at_recall(kwargs["results"], target_recall=target)
    res = build_results(**{**kwargs, "target_recall": target})
    assert_matches_oracle(res, kwargs, target)


def test_oracle_agrees_with_all_epsilon_zero():
    zeros = {c: 0.0 for c in ALL_CRITERIA}
    kwargs = run_pipeline(seed=2, n=6, calibration_update={
        "sigma_per_criterion": dict(zeros), "epsilon_per_criterion": dict(zeros)})
    res = build_results(**kwargs)
    assert "all_epsilon_zero" in res.warnings
    assert all(f.sigma == 0.0 and f.epsilon == 0.0 for f in res.calibration.noise_floor.values())
    o = assert_matches_oracle(res, kwargs)
    # With no tolerance, a variant is "within" only if nothing moved at all.
    assert o["inv_within"] == sum(all(v == 0 for v in x["delta"].values())
                                  for x in o["rows"] if not x["mutate"])


def test_epsilon_boundary_is_inclusive():
    """|delta| exactly equal to epsilon counts as within, as in the metric."""
    kwargs = run_pipeline(seed=2, n=6)
    pre = next(r for r in kwargs["results"] if r.perturbed.expected_effect.value == "preserve")
    delta = pre.deltas()
    eps = {c: abs(delta[c]) for c in ALL_CRITERIA}
    sigma = {c: e / 3.0 for c, e in eps.items()}
    kwargs = {**kwargs, "calibration": kwargs["calibration"].model_copy(
        update={"sigma_per_criterion": sigma, "epsilon_per_criterion": eps})}
    kwargs["invariance"] = invariance_rate(
        [r for r in kwargs["results"] if r.perturbed.expected_effect.value == "preserve"],
        kwargs["calibration"])
    res = build_results(**kwargs)
    item = next(i for i in res.items if i.variant_id == pre.perturbed.answer.id)
    assert item.outcome.within_tolerance is True
    assert_matches_oracle(res, kwargs)


# --- Markdown and JSON agree --------------------------------------------------

def markdown_numbers(kwargs):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "r.md"
        emit_markdown(path, build_results(**kwargs))
        return path.read_text(encoding="utf-8")


@pytest.mark.parametrize("make", [
    lambda: run_pipeline(seed=2, n=6),
    lambda: run_pipeline(seed=99, n=12),
    lambda: with_clear_signal(run_pipeline(seed=2, n=6)),
])
def test_markdown_and_json_report_the_same_numbers(make):
    kwargs = make()
    res = build_results(**kwargs)
    md = markdown_numbers(kwargs)
    m = res.metrics
    assert (f"**Invariance rate**: {format_percent(m.invariance.rate)}  "
            f"({m.invariance.within_tolerance}/{m.invariance.total} ") in md
    reg = m.regression
    op = re.search(r"Operating point: threshold = ([0-9.]+); TP = (\d+), FP = (\d+), FN = (\d+); "
                   r"precision = ([0-9.]+)%, recall = ([0-9.]+)", md)
    assert op, md
    assert float(op[1]) == pytest.approx(reg.threshold, abs=0.005)
    assert (int(op[2]), int(op[3]), int(op[4])) == (reg.true_positives, reg.false_positives, reg.false_negatives)
    assert float(op[5]) == pytest.approx(reg.precision * 100, abs=0.05)
    assert float(op[6]) == pytest.approx(reg.achieved_recall, abs=0.005)
    for p in res.perturbations:
        rate = (p.invariance or p.flag_rate).rate
        assert f"- `{p.name}`: {rate:.1%}" in md
        row = re.search(rf"\| `{p.name}` \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \|", md)
        assert [float(x) for x in row.groups()] == pytest.approx(
            [round(p.drift[c], 2) for c in ALL_CRITERIA], abs=0.0101)
    cal = res.calibration.noise_floor
    for c in ALL_CRITERIA:
        assert f"| {c} | {cal[c].sigma:.3f} | {cal[c].epsilon:.3f} |" in md
