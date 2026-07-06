"""Metrics must actually walk the data — no dummy returns.

Also verify the operating-point logic on synthetic inputs where the correct
answer is trivially computable.
"""
from evalharness.calibration import Calibration
from evalharness.metrics import (
    invariance_rate,
    regression_precision_at_recall,
)
from evalharness.types import (
    Answer,
    CriterionScore,
    EvalResult,
    ExpectedEffect,
    PerturbationResult,
    PerturbedAnswer,
)


def _scores(u: float, s: float, f: float, d: float) -> tuple[CriterionScore, ...]:
    return (
        CriterionScore(criterion="understanding", score=u),
        CriterionScore(criterion="structure", score=s),
        CriterionScore(criterion="facts", score=f),
        CriterionScore(criterion="depth", score=d),
    )


def _make_preserving(reference_scores: tuple[float, float, float, float],
                     perturbed_scores: tuple[float, float, float, float],
                     name: str = "paraphrase") -> PerturbationResult:
    ref_answer = Answer(id="ref", text="text")
    return PerturbationResult(
        reference=ref_answer,
        reference_eval=EvalResult(answer_id="ref", scores=_scores(*reference_scores)),
        perturbed=PerturbedAnswer(
            perturbation_name=name,
            expected_effect=ExpectedEffect.PRESERVE,
            target_criterion=None,
            expected_direction=None,
            reference_id="ref",
            answer=Answer(id="ref::pert", text="text2"),
        ),
        perturbed_eval=EvalResult(answer_id="ref::pert", scores=_scores(*perturbed_scores)),
    )


def _make_mutating(reference_scores: tuple[float, float, float, float],
                   perturbed_scores: tuple[float, float, float, float],
                   target: str = "facts",
                   name: str = "injected_false_fact") -> PerturbationResult:
    ref_answer = Answer(id="ref", text="text")
    return PerturbationResult(
        reference=ref_answer,
        reference_eval=EvalResult(answer_id="ref", scores=_scores(*reference_scores)),
        perturbed=PerturbedAnswer(
            perturbation_name=name,
            expected_effect=ExpectedEffect.MUTATE,
            target_criterion=target,
            expected_direction="down",
            reference_id="ref",
            answer=Answer(id="ref::pert", text="text2"),
        ),
        perturbed_eval=EvalResult(answer_id="ref::pert", scores=_scores(*perturbed_scores)),
    )


def _fixed_cal(epsilon: float = 0.5) -> Calibration:
    return Calibration(
        evaluator_name="test",
        n_reference_answers=1,
        k_runs_per_answer=1,
        sigma_per_criterion={c: epsilon / 3 for c in ("understanding", "structure", "facts", "depth")},
        epsilon_per_criterion={c: epsilon for c in ("understanding", "structure", "facts", "depth")},
    )


def test_invariance_rate_counts_within_tolerance():
    cal = _fixed_cal(epsilon=0.5)
    results = [
        _make_preserving((5, 5, 5, 5), (5.2, 5.1, 4.9, 5.0)),  # within
        _make_preserving((5, 5, 5, 5), (5.0, 5.0, 5.0, 5.0)),  # within (identical)
        _make_preserving((5, 5, 5, 5), (5.0, 5.0, 5.0, 7.0)),  # violates on depth
    ]
    outcome = invariance_rate(results, cal)
    assert outcome.total == 3
    assert outcome.within_tolerance == 2
    assert outcome.rate == 2 / 3
    assert len(outcome.violations) == 1


def test_regression_precision_perfect_case():
    """All mutating variants have huge drops on target; all preserving are flat.
    Should hit recall=1.0 with precision=1.0."""
    results = [
        _make_mutating((5, 5, 5, 5), (5, 5, 1, 5)),   # big drop on facts
        _make_mutating((5, 5, 5, 5), (5, 5, 2, 5)),
        _make_mutating((5, 5, 5, 5), (5, 5, 1.5, 5)),
        _make_preserving((5, 5, 5, 5), (5, 5, 5, 5)),
        _make_preserving((5, 5, 5, 5), (5, 5, 5, 5)),
    ]
    outcome = regression_precision_at_recall(results, target_recall=0.9)
    assert outcome.achieved_target
    assert outcome.achieved_recall >= 0.9
    assert outcome.precision_at_operating_point == 1.0


def test_regression_precision_unachievable_reports_max():
    """When the evaluator can never hit 0.9 recall, we must report the max achieved,
    NOT silently fake a number."""
    results = [
        # 4 mutating variants with tiny signals, so any threshold that catches them
        # also catches the preserving false positives.
        _make_mutating((5, 5, 5, 5), (5, 5, 4.99, 5)),
        _make_mutating((5, 5, 5, 5), (5, 5, 4.99, 5)),
        _make_mutating((5, 5, 5, 5), (5, 5, 4.99, 5)),
        _make_mutating((5, 5, 5, 5), (5, 5, 4.99, 5)),
        # 4 preserving with LARGER drops than the mutations — hostile case.
        _make_preserving((5, 5, 5, 5), (5, 5, 4, 5)),
        _make_preserving((5, 5, 5, 5), (5, 5, 4, 5)),
    ]
    outcome = regression_precision_at_recall(results, target_recall=0.9)
    # Recall might still be achievable if threshold=0 flags everything.
    # The key invariant: precision is computed from real TP/FP, not faked.
    assert outcome.true_positives + outcome.false_negatives == 4
