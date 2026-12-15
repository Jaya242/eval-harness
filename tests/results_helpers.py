"""Shared fixtures for the run-results tests: the ``cli.run`` loop without the CLI."""
import json

from evalharness.calibration import calibrate, evaluate_checked
from evalharness.evaluators import get_evaluator
from evalharness.experiment import build_experiment_config, derive_seed
from evalharness.fixtures.loader import load_demo_answers
from evalharness.metrics import (
    SkippedVariant,
    invariance_rate,
    noop_reason,
    regression_precision_at_recall,
)
from evalharness.perturbations.registry import ALL_PERTURBATIONS
from evalharness.results import ExecutionInfo, build_results, error_record_from_exception
from evalharness.types import EvalResult, PerturbationResult, CriterionScore

EXECUTION = ExecutionInfo(
    generated_at="2026-12-14T09:30:00+00:00",
    duration_seconds=1.5,
    calibration_source="computed",
    evaluator_calls={"calibration": 9, "reference_scoring": 3, "variant_scoring": 10},
)


def run_pipeline(
    seed=7,
    n=3,
    *,
    answers=None,
    fail_variant=None,
    fail_exc=None,
    calibration_update=None,
    execution=EXECUTION,
    dataset_source="demo",
):
    """Run the harness loop on the fixture evaluator; return ``build_results`` kwargs.

    ``fail_variant=(reference_id, perturbation)`` stops the run there with a failed
    variant, as ``cli.run`` would; ``fail_exc`` is the exception it failed with.
    """
    ev = get_evaluator("fixture", seed=derive_seed(seed, "evaluator", "run"))
    answers = list(answers) if answers is not None else load_demo_answers()[:n]
    cal = calibrate(
        get_evaluator("fixture", seed=derive_seed(seed, "evaluator", "calibration")),
        answers, k_runs=3, seed=seed,
    )
    if calibration_update:
        cal = cal.model_copy(update=calibration_update)
    refs = {a.id: evaluate_checked(ev, a) for a in answers}
    results, skipped, errors = [], [], []
    for a in answers:
        for p in ALL_PERTURBATIONS:
            pa = p.apply(a, seed=derive_seed(seed, "perturbation", a.id, p.name))
            reason = noop_reason(a, pa)
            if reason:
                skipped.append(SkippedVariant(a.id, p.name, reason))
                continue
            if fail_variant == (a.id, p.name):
                errors.append(error_record_from_exception(
                    fail_exc or RuntimeError("boom"), stage="variant_scoring",
                    reference_id=a.id, perturbation=p.name,
                ))
                break
            results.append(PerturbationResult(
                reference=a, reference_eval=refs[a.id], perturbed=pa,
                perturbed_eval=evaluate_checked(ev, pa.answer),
            ))
        if errors:
            break
    failed = bool(errors)
    inv = None if failed else invariance_rate(
        [r for r in results if r.perturbed.expected_effect.value == "preserve"], cal
    )
    reg = None if failed else regression_precision_at_recall(results)
    return dict(
        experiment=build_experiment_config(ev, answers, 3, seed),
        seed=seed, seed_explicit=True, dataset_source=dataset_source, calibration=cal,
        references=answers, reference_evals=refs, results=results, skipped=skipped,
        errors=errors, invariance=inv, regression=reg, execution=execution,
        perturbations=ALL_PERTURBATIONS,
    )


# The keys of a calibration file written before experiment metadata existed (the format of an
# early local ``calibration.json``). Tests build one in ``tmp_path`` instead of reading a file from the
# repository root, which is git-ignored and therefore absent from a fresh clone.
LEGACY_CALIBRATION_KEYS = frozenset({
    "evaluator_name", "k_runs_per_answer", "n_reference_answers",
    "sigma_per_criterion", "epsilon_per_criterion",
})


def write_legacy_calibration(path):
    """Write a calibration file in the original, pre-metadata format to ``path`` and return it."""
    data = json.loads(run_pipeline()["calibration"].model_dump_json())
    del data["experiment"]
    assert set(data) == LEGACY_CALIBRATION_KEYS
    path.write_text(json.dumps(data))
    return path


def with_clear_signal(kwargs):
    """The same variants, but scored by an ideal evaluator: preserving variants score
    exactly like their reference and mutating ones drop 2.0 on their target criterion.
    Every mutation is then detected, so the 0.9 recall target is achieved."""
    out = []
    for r in kwargs["results"]:
        scores = {s.criterion: s.score for s in r.reference_eval.scores}
        if r.perturbed.expected_effect.value == "mutate":
            c = r.perturbed.target_criterion
            scores[c] = max(0.0, scores[c] - 2.0)
        perturbed_eval = EvalResult(
            answer_id=r.perturbed.answer.id,
            scores=tuple(CriterionScore(criterion=c, score=v) for c, v in scores.items()),
        )
        out.append(r.model_copy(update={"perturbed_eval": perturbed_eval}))
    pre = [r for r in out if r.perturbed.expected_effect.value == "preserve"]
    return {
        **kwargs,
        "results": out,
        "invariance": invariance_rate(pre, kwargs["calibration"]),
        "regression": regression_precision_at_recall(out),
    }


# --- hand-made results, for report tests that need exact scores -----------------------------

class StubPerturbation:
    """Only the class-level metadata ``build_results`` reads."""

    def __init__(self, name, effect, target=None, direction=None):
        self.name, self.expected_effect = name, effect
        self.target_criterion, self.expected_direction = target, direction

    def apply(self, answer, seed=0):  # pragma: no cover - never applied
        raise AssertionError("a stub perturbation is never applied")


PRESERVING = ("pres", "preserve", None, None)
MUTATING = ("mut", "mutate", "facts", "down")


def synthetic_results(grid, perturbations=(PRESERVING, MUTATING), *, eps=0.6, execution=EXECUTION,
                      seed_explicit=True, dataset_source="demo"):
    """A completed ``RunResults`` with exactly the scores given.

    ``grid`` maps reference id -> {perturbation name: (facts_reference, facts_variant)} or
    a skip reason string. Every other criterion scores 5.0. The metrics come from the real
    metric functions (the same ones ``cli.run`` uses); only the *scores* are chosen.
    """
    from evalharness.metrics import SkippedVariant
    from evalharness.types import ALL_CRITERIA, Answer, ExpectedEffect, PerturbedAnswer

    perts = [StubPerturbation(*p) for p in perturbations]
    ev = get_evaluator("fixture", seed=1)
    answers = [Answer(id=rid, text=f"text of {rid}") for rid in grid]
    cal = calibrate(get_evaluator("fixture", seed=2), answers, k_runs=2, seed=1)
    cal = cal.model_copy(update={
        "sigma_per_criterion": {c: eps / 3 for c in ALL_CRITERIA},
        "epsilon_per_criterion": {c: eps for c in ALL_CRITERIA},
    })

    def scored(rid, facts):
        return EvalResult(answer_id=rid, scores=tuple(
            CriterionScore(criterion=c, score=facts if c == "facts" else 5.0) for c in ALL_CRITERIA))

    refs, results, skipped = {}, [], []
    for answer in answers:
        row = grid[answer.id]
        refs[answer.id] = scored(answer.id, next(
            (v[0] for v in row.values() if not isinstance(v, str)), 5.0))
        for p in perts:
            cell = row[p.name]
            if isinstance(cell, str):
                skipped.append(SkippedVariant(answer.id, p.name, cell))
                continue
            ref_facts, facts = cell
            refs[answer.id] = scored(answer.id, ref_facts)
            variant = Answer(id=f"{answer.id}::{p.name}", text="changed")
            results.append(PerturbationResult(
                reference=answer, reference_eval=refs[answer.id],
                perturbed=PerturbedAnswer(
                    perturbation_name=p.name, expected_effect=ExpectedEffect(p.expected_effect),
                    target_criterion=p.target_criterion, expected_direction=p.expected_direction,
                    reference_id=answer.id, answer=variant),
                perturbed_eval=scored(variant.id, facts)))
    preserving = [r for r in results if r.perturbed.expected_effect.value == "preserve"]
    return build_results(
        experiment=build_experiment_config(ev, answers, 2, 1), seed=1, seed_explicit=seed_explicit,
        dataset_source=dataset_source, calibration=cal, references=answers, reference_evals=refs,
        results=results, skipped=skipped, errors=[],
        invariance=invariance_rate(preserving, cal), regression=regression_precision_at_recall(results),
        execution=execution, perturbations=perts,
    )
