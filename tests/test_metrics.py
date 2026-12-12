"""Metrics must actually walk the data — no dummy returns.

Also verify the operating-point logic on synthetic inputs where the correct
answer is trivially computable.
"""
import itertools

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


_ref_ids = itertools.count()


def _scores(u: float, s: float, f: float, d: float) -> tuple[CriterionScore, ...]:
    return (
        CriterionScore(criterion="understanding", score=u),
        CriterionScore(criterion="structure", score=s),
        CriterionScore(criterion="facts", score=f),
        CriterionScore(criterion="depth", score=d),
    )


def _make_preserving(reference_scores: tuple[float, float, float, float],
                     perturbed_scores: tuple[float, float, float, float],
                     name: str = "paraphrase",
                     ref_id: str | None = None) -> PerturbationResult:
    rid = ref_id or f"ref{next(_ref_ids)}"
    ref_answer = Answer(id=rid, text="text")
    return PerturbationResult(
        reference=ref_answer,
        reference_eval=EvalResult(answer_id=rid, scores=_scores(*reference_scores)),
        perturbed=PerturbedAnswer(
            perturbation_name=name,
            expected_effect=ExpectedEffect.PRESERVE,
            target_criterion=None,
            expected_direction=None,
            reference_id=rid,
            answer=Answer(id=f"{rid}::pert", text="text2"),
        ),
        perturbed_eval=EvalResult(answer_id=f"{rid}::pert", scores=_scores(*perturbed_scores)),
    )


def _make_mutating(reference_scores: tuple[float, float, float, float],
                   perturbed_scores: tuple[float, float, float, float],
                   target: str = "facts",
                   name: str = "injected_false_fact",
                   ref_id: str | None = None) -> PerturbationResult:
    rid = ref_id or f"ref{next(_ref_ids)}"
    ref_answer = Answer(id=rid, text="text")
    return PerturbationResult(
        reference=ref_answer,
        reference_eval=EvalResult(answer_id=rid, scores=_scores(*reference_scores)),
        perturbed=PerturbedAnswer(
            perturbation_name=name,
            expected_effect=ExpectedEffect.MUTATE,
            target_criterion=target,
            expected_direction="down",
            reference_id=rid,
            answer=Answer(id=f"{rid}::pert", text="text2"),
        ),
        perturbed_eval=EvalResult(answer_id=f"{rid}::pert", scores=_scores(*perturbed_scores)),
    )


def _fixed_cal(epsilon: float = 0.5) -> Calibration:
    return Calibration(
        evaluator_name="test",
        n_reference_answers=1,
        k_runs_per_answer=2,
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


# --- Day 2: invariance edge cases ----------------------------------------------------

import math

import pytest

from evalharness.metrics import RegressionOutcome

REF = (5, 5, 5, 5)


def _mut(delta: float, target: str = "facts", name: str = "injected_false_fact"):
    """Mutating variant whose target criterion moves by `delta` (negative = drop)."""
    idx = ("understanding", "structure", "facts", "depth").index(target)
    pert = list(REF)
    pert[idx] = REF[idx] + delta
    return _make_mutating(REF, tuple(pert), target=target, name=name)


def _pres(drop: float, name: str = "paraphrase"):
    return _make_preserving(REF, (REF[0], REF[1], REF[2] - drop, REF[3]), name=name)


def test_invariance_empty_input_is_explicit():
    outcome = invariance_rate([], _fixed_cal())
    assert outcome.total == 0
    assert outcome.within_tolerance == 0
    assert outcome.violations == []
    assert outcome.per_perturbation_rate == {}
    assert math.isnan(outcome.rate)  # undefined, not a fake 0% or 100%


def test_invariance_accepts_generator():
    outcome = invariance_rate((_pres(0.0) for _ in range(3)), _fixed_cal())
    assert outcome.total == 3 and outcome.rate == 1.0


def test_invariance_boundary_is_inclusive():
    # |delta| == epsilon counts as within tolerance; just above does not.
    cal = _fixed_cal(epsilon=0.5)
    outcome = invariance_rate([_pres(0.5), _pres(0.51)], cal)
    assert outcome.within_tolerance == 1
    assert len(outcome.violations) == 1


def test_invariance_rises_count_as_violations_too():
    cal = _fixed_cal(epsilon=0.5)
    up = _make_preserving(REF, (5, 5, 6, 5))
    assert invariance_rate([up], cal).within_tolerance == 0


def test_invariance_zero_epsilon_requires_exact_match():
    with pytest.warns(UserWarning, match="epsilon"):
        cal = _fixed_cal(epsilon=0.0)
    outcome = invariance_rate([_pres(0.0), _pres(0.01)], cal)
    assert outcome.within_tolerance == 1


def test_invariance_per_perturbation_rates():
    cal = _fixed_cal(epsilon=0.5)
    results = [
        _pres(0.0, name="paraphrase"),
        _pres(2.0, name="paraphrase"),
        _pres(0.0, name="typo"),
    ]
    outcome = invariance_rate(results, cal)
    assert outcome.per_perturbation_rate == {"paraphrase": 0.5, "typo": 1.0}


# --- Day 2: regression edge cases ----------------------------------------------------


def _assert_consistent(outcome: RegressionOutcome, results):
    """Reported counts/rates must equal a from-scratch recount at outcome.threshold."""
    from evalharness.metrics import _regression_signal

    mut = [r for r in results if r.perturbed.expected_effect == ExpectedEffect.MUTATE]
    pre = [r for r in results if r.perturbed.expected_effect == ExpectedEffect.PRESERVE]
    tp = sum(_regression_signal(r) >= outcome.threshold for r in mut)
    fp = sum(_regression_signal(r) >= outcome.threshold for r in pre)
    assert outcome.true_positives == tp
    assert outcome.false_positives == fp
    assert outcome.false_negatives == len(mut) - tp
    assert len(outcome.missed) == len(mut) - tp
    assert outcome.achieved_recall == (tp / len(mut) if mut else 0.0)
    assert outcome.precision_at_operating_point == (tp / (tp + fp) if tp + fp else 0.0)


def test_regression_tied_signals_flagged_as_group():
    # Mutating and preserving variants tie at signal 2.0. A prefix-walk would
    # report recall/precision for a threshold that splits the tie; the correct
    # operating point flags BOTH, giving TP=1, FP=1.
    results = [_mut(-2.0), _pres(2.0)]
    outcome = regression_precision_at_recall(results, target_recall=0.9)
    assert outcome.threshold == 2.0
    assert (outcome.true_positives, outcome.false_positives, outcome.false_negatives) == (1, 1, 0)
    assert outcome.precision_at_operating_point == 0.5
    assert outcome.achieved_recall == 1.0
    assert outcome.achieved_target
    _assert_consistent(outcome, results)


def test_regression_tie_order_does_not_matter():
    base = [_mut(-2.0), _pres(2.0), _mut(-1.0), _pres(0.5)]
    a = regression_precision_at_recall(base, 0.9)
    b = regression_precision_at_recall(list(reversed(base)), 0.9)
    assert (a.threshold, a.true_positives, a.false_positives) == (
        b.threshold, b.true_positives, b.false_positives,
    )
    _assert_consistent(a, base)


def test_regression_ties_among_mutating_only():
    results = [_mut(-3.0), _mut(-3.0), _mut(-3.0), _pres(0.0)]
    outcome = regression_precision_at_recall(results, 0.9)
    assert outcome.threshold == 3.0
    assert outcome.true_positives == 3 and outcome.false_positives == 0
    assert outcome.precision_at_operating_point == 1.0


def test_regression_picks_lowest_recall_meeting_target():
    # 10 mutating signals 0.5, 1.0, ..., 5.0; at target 0.9 the threshold must be
    # 1.0 (9/10), not 0.5 (10/10).
    results = [_mut(-0.5 * i) for i in range(1, 11)]
    outcome = regression_precision_at_recall(results, 0.9)
    assert outcome.achieved_target
    assert outcome.threshold == 1.0
    assert outcome.achieved_recall == 0.9
    assert outcome.false_negatives == 1
    _assert_consistent(outcome, results)


def test_regression_unachieved_reports_max_recall_and_is_consistent():
    # Two of four mutations produce no signal (score unchanged or moved the wrong
    # way), so recall can never exceed 0.5 regardless of threshold.
    results = [
        _mut(-3.0), _mut(-1.0), _mut(0.0), _mut(+2.0),
        _pres(0.0), _pres(0.5),
    ]
    outcome = regression_precision_at_recall(results, 0.9)
    assert not outcome.achieved_target
    assert outcome.achieved_recall == 0.5
    assert outcome.true_positives == 2 and outcome.false_negatives == 2
    assert outcome.threshold == 1.0
    # FP: preserving signal 0.5 < 1.0, so none flagged.
    assert outcome.false_positives == 0
    assert outcome.precision_at_operating_point == 1.0
    _assert_consistent(outcome, results)


def test_regression_unachieved_prefers_higher_precision_on_equal_recall():
    # Max recall is 0.5 (second mutation has no signal). Recall 0.5 is reached at
    # threshold 3.0 (precision 1.0) and again at 1.0 after a FP is admitted
    # (precision 0.5); the higher threshold must win.
    results = [_mut(-3.0), _mut(0.0), _pres(1.0)]
    outcome = regression_precision_at_recall(results, 0.9)
    assert not outcome.achieved_target
    assert outcome.threshold == 3.0
    assert outcome.false_positives == 0
    assert outcome.precision_at_operating_point == 1.0
    _assert_consistent(outcome, results)


def test_regression_hostile_preserving_drops_lower_precision_not_faked():
    results = [_mut(-0.1), _mut(-0.1), _pres(4.0), _pres(4.0)]
    outcome = regression_precision_at_recall(results, 0.9)
    assert outcome.achieved_target
    assert outcome.threshold == pytest.approx(0.1)
    assert outcome.true_positives == 2 and outcome.false_positives == 2
    assert outcome.precision_at_operating_point == 0.5
    _assert_consistent(outcome, results)


def test_regression_no_signal_anywhere_flags_nothing():
    results = [_mut(0.0), _mut(+1.0), _pres(0.0)]
    outcome = regression_precision_at_recall(results, 0.9)
    assert not outcome.achieved_target
    assert math.isinf(outcome.threshold)
    assert (outcome.true_positives, outcome.false_positives) == (0, 0)
    assert outcome.false_negatives == 2
    assert outcome.achieved_recall == 0.0
    assert outcome.precision_at_operating_point == 0.0
    assert len(outcome.missed) == 2
    _assert_consistent(outcome, results)


def test_regression_no_mutating_variants():
    outcome = regression_precision_at_recall([_pres(1.0), _pres(0.0)], 0.9)
    assert not outcome.achieved_target
    assert (outcome.true_positives, outcome.false_positives, outcome.false_negatives) == (0, 0, 0)
    assert outcome.per_perturbation_flag_rate == {}
    assert outcome.missed == []


def test_regression_empty_input():
    outcome = regression_precision_at_recall([], 0.9)
    assert not outcome.achieved_target
    assert outcome.true_positives == 0 and outcome.missed == []


def test_regression_only_mutating_variants():
    results = [_mut(-1.0), _mut(-2.0)]
    outcome = regression_precision_at_recall(results, 0.9)
    assert outcome.achieved_target
    assert outcome.false_positives == 0
    assert outcome.precision_at_operating_point == 1.0
    _assert_consistent(outcome, results)


def test_regression_expected_direction_up():
    r = _mut(+2.0)
    up = r.model_copy(update={"perturbed": r.perturbed.model_copy(update={"expected_direction": "up"})})
    outcome = regression_precision_at_recall([up], 0.9)
    assert outcome.achieved_target and outcome.threshold == 2.0


def test_regression_per_perturbation_flag_rate_matches_threshold():
    results = [
        _mut(-5.0, name="a"), _mut(-1.0, name="a"),
        _mut(-4.0, name="b"),
    ]
    outcome = regression_precision_at_recall(results, 0.6)
    # recall 2/3 >= 0.6 reached at threshold 4.0 -> flags a(5.0) and b(4.0), misses a(1.0).
    assert outcome.threshold == 4.0
    assert outcome.per_perturbation_flag_rate == {"a": 0.5, "b": 1.0}
    assert len(outcome.missed) == 1
    _assert_consistent(outcome, results)


def test_regression_preserving_signal_is_max_drop_over_all_criteria():
    # A drop on a non-"facts" criterion in a preserving variant still counts as a FP.
    pres = _make_preserving(REF, (5, 2, 5, 5))  # structure drops by 3
    results = [_mut(-3.0), pres]
    outcome = regression_precision_at_recall(results, 0.9)
    assert outcome.false_positives == 1
    assert outcome.precision_at_operating_point == 0.5


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5])
def test_regression_invalid_target_recall(bad):
    with pytest.raises(ValueError, match="target_recall"):
        regression_precision_at_recall([_mut(-1.0)], target_recall=bad)


def test_regression_target_recall_one_requires_all():
    results = [_mut(-3.0), _mut(-1.0), _pres(2.0)]
    outcome = regression_precision_at_recall(results, 1.0)
    assert outcome.achieved_target
    assert outcome.threshold == 1.0
    assert outcome.true_positives == 2 and outcome.false_positives == 1
    _assert_consistent(outcome, results)


# --- Day 3: float-noise ties, boundary, tag validation -------------------------------


def _facts(ref: float, pert: float):
    """Reference/perturbed score tuples that differ only on `facts`."""
    return (5, 5, ref, 5), (5, 5, pert, 5)


def _mut_facts(ref, pert):
    r, p = _facts(ref, pert)
    return _make_mutating(r, p, target="facts")


def _pres_facts(ref, pert):
    r, p = _facts(ref, pert)
    return _make_preserving(r, p)


def test_float_noise_does_not_split_equal_signals():
    # 1.0 -> 0.70 and 1.12 -> 0.82 are both a drop of exactly 0.30 at 2 decimals,
    # but as raw floats the differences are 0.30000000000000004 vs 0.30000000000000016.
    from evalharness.metrics import _regression_signal

    a = _mut_facts(1.0, 0.70)
    b = _pres_facts(1.12, 0.82)
    assert (1.0 - 0.70) != (1.12 - 0.82)  # the premise: raw floats really differ
    assert _regression_signal(a) == _regression_signal(b) == 0.3

    # The two variants tie, so both are flagged together: TP=1, FP=1.
    outcome = regression_precision_at_recall([a, b], target_recall=0.9)
    assert (outcome.true_positives, outcome.false_positives) == (1, 1)
    assert outcome.precision_at_operating_point == 0.5

    # Swapping which one is the mutating variant must not change the result.
    swapped = regression_precision_at_recall(
        [_mut_facts(1.12, 0.82), _pres_facts(1.0, 0.70)], target_recall=0.9
    )
    assert (swapped.true_positives, swapped.false_positives) == (1, 1)
    assert swapped.threshold == outcome.threshold


def test_signal_noise_below_nine_decimals_is_zero():
    from evalharness.metrics import _regression_signal

    assert _regression_signal(_mut_facts(5.0, 5.0)) == 0.0


@pytest.mark.parametrize("ref,pert", [
    (5.0, 5.3),   # raw delta 0.2999999999999998
    (5.1, 5.4),   # raw delta 0.3000000000000007 (> 0.3 in raw floats)
    (5.3, 5.0),   # drop of 0.3
    (7.2, 6.9),
])
def test_invariance_delta_equal_to_epsilon_is_within(ref, pert):
    cal = _fixed_cal(epsilon=0.3)
    outcome = invariance_rate([_pres_facts(ref, pert)], cal)
    assert outcome.within_tolerance == 1


def test_invariance_delta_just_above_epsilon_is_violation():
    cal = _fixed_cal(epsilon=0.3)
    assert invariance_rate([_pres_facts(5.0, 5.31)], cal).within_tolerance == 0


def test_invariance_rejects_mutating_variants():
    with pytest.raises(ValueError, match="only PRESERVE"):
        invariance_rate([_mut_facts(5.0, 2.0)], _fixed_cal())


def test_regression_signal_rejects_untagged_mutate_instead_of_asserting():
    from evalharness.metrics import _regression_signal
    from evalharness.types import PerturbedAnswer

    good = _mut_facts(5.0, 2.0)
    for update in ({"target_criterion": None}, {"expected_direction": None}):
        bad_pert = PerturbedAnswer.model_construct(**{**good.perturbed.__dict__, **update})
        bad = PerturbationResult.model_construct(**{**good.__dict__, "perturbed": bad_pert})
        with pytest.raises(ValueError, match="needs target_criterion and expected_direction"):
            _regression_signal(bad)


# --- Day 3: no-op variants ---------------------------------------------------------------

from evalharness.metrics import SkippedVariant, noop_reason


def _perturbed(text: str, metadata=None, effect=ExpectedEffect.PRESERVE):
    return PerturbedAnswer(
        perturbation_name="p",
        expected_effect=effect,
        target_criterion="facts" if effect == ExpectedEffect.MUTATE else None,
        expected_direction="down" if effect == ExpectedEffect.MUTATE else None,
        reference_id="ref",
        answer=Answer(id="ref::p", text=text, metadata=metadata or {}),
    )


def test_noop_reason_changed_text_is_not_a_noop():
    assert noop_reason(Answer(id="ref", text="a b"), _perturbed("a c")) is None


def test_noop_reason_identical_text():
    assert noop_reason(Answer(id="ref", text="same"), _perturbed("same")) == "text_unchanged"


def test_noop_reason_identity_fallback_metadata_wins_even_if_text_differs():
    p = _perturbed("different", {"identity_fallback": "single_sentence"}, ExpectedEffect.MUTATE)
    assert noop_reason(Answer(id="ref", text="orig"), p) == "identity_fallback: single_sentence"


def test_noop_reason_whitespace_only_change_is_a_real_change():
    assert noop_reason(Answer(id="ref", text="a b"), _perturbed("a  b")) is None


def test_skipped_variant_is_a_simple_record():
    v = SkippedVariant("ref", "paraphrase", "text_unchanged")
    assert (v.reference_id, v.perturbation_name, v.reason) == ("ref", "paraphrase", "text_unchanged")


# --- Day 3: duplicate perturbation records -------------------------------------------------
# The unique key is (reference answer id, perturbation name): the pipeline produces one
# variant per answer per registered perturbation. A repeated pair would be counted twice,
# so it is rejected (never silently deduplicated).


def test_invariance_rejects_duplicate_records():
    a = _make_preserving((5, 5, 5, 5), (5, 5, 5, 5), ref_id="dup")
    b = _make_preserving((5, 5, 5, 5), (5, 5, 9, 5), ref_id="dup")  # same key, different scores
    with pytest.raises(ValueError, match=r"Duplicate perturbation results.*\('dup', 'paraphrase'\) x2"):
        invariance_rate([a, b], _fixed_cal())


def test_invariance_rejects_the_same_record_passed_twice():
    a = _make_preserving((5, 5, 5, 5), (5, 5, 5, 5))
    with pytest.raises(ValueError, match="Duplicate perturbation results"):
        invariance_rate([a, a, a], _fixed_cal())


def test_regression_rejects_duplicate_records():
    m = _make_mutating((5, 5, 5, 5), (5, 5, 1, 5), ref_id="dup")
    with pytest.raises(ValueError, match=r"\('dup', 'injected_false_fact'\) x2"):
        regression_precision_at_recall([m, m, _make_preserving((5, 5, 5, 5), (5, 5, 5, 5))])


def test_per_criterion_drift_rejects_duplicate_records():
    from evalharness.metrics import per_criterion_drift

    m = _make_mutating((5, 5, 5, 5), (5, 5, 1, 5), ref_id="dup")
    with pytest.raises(ValueError, match="Duplicate perturbation results"):
        per_criterion_drift([m, m])


def test_same_reference_with_different_perturbations_is_not_a_duplicate():
    results = [
        _make_preserving((5, 5, 5, 5), (5, 5, 5, 5), name="paraphrase", ref_id="a"),
        _make_preserving((5, 5, 5, 5), (5, 5, 5, 5), name="typo_injection", ref_id="a"),
        _make_preserving((5, 5, 5, 5), (5, 5, 5, 5), name="paraphrase", ref_id="b"),
    ]
    assert invariance_rate(results, _fixed_cal()).total == 3


def test_duplicate_error_lists_at_most_five_pairs():
    results = []
    for i in range(7):
        results += [_make_preserving((5, 5, 5, 5), (5, 5, 5, 5), ref_id=f"d{i}") for _ in range(2)]
    with pytest.raises(ValueError) as info:
        invariance_rate(results, _fixed_cal())
    assert "and 2 more" in str(info.value)


def test_registered_perturbation_names_are_unique():
    # A name collision in the registry would make two perturbations share a key.
    from evalharness.perturbations import ALL_PERTURBATIONS

    names = [p.name for p in ALL_PERTURBATIONS]
    assert len(names) == len(set(names))


def test_demo_reference_ids_are_unique_so_the_cli_cannot_produce_duplicates():
    from evalharness.fixtures.loader import load_demo_answers

    ids = [a.id for a in load_demo_answers()]
    assert len(ids) == len(set(ids))
