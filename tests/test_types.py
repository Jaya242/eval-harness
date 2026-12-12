"""Type-level validation: perturbation tags and delta computation."""
import pytest

from evalharness.types import (
    ALL_CRITERIA,
    Answer,
    CriterionScore,
    EvalResult,
    ExpectedEffect,
    PerturbationResult,
    PerturbedAnswer,
)


def _answer():
    return Answer(id="r::p", text="t")


def _pa(effect, target=None, direction=None):
    return PerturbedAnswer(
        perturbation_name="p",
        expected_effect=effect,
        target_criterion=target,
        expected_direction=direction,
        reference_id="r",
        answer=_answer(),
    )


def _eval(*, skip=()):
    scores = [CriterionScore(criterion=c, score=5.0) for c in ALL_CRITERIA if c not in skip]
    return EvalResult(answer_id="r", scores=tuple(scores))


def test_valid_tags_accepted():
    assert _pa(ExpectedEffect.MUTATE, "facts", "down").target_criterion == "facts"
    assert _pa(ExpectedEffect.PRESERVE).target_criterion is None


@pytest.mark.parametrize(
    "target,direction",
    [(None, "down"), ("facts", None), (None, None)],
)
def test_mutate_requires_target_and_direction(target, direction):
    with pytest.raises(ValueError, match="MUTATE.*requires both"):
        _pa(ExpectedEffect.MUTATE, target, direction)


@pytest.mark.parametrize(
    "target,direction",
    [("facts", None), (None, "down"), ("facts", "up")],
)
def test_preserve_must_not_set_target_or_direction(target, direction):
    with pytest.raises(ValueError, match="PRESERVE.*must not set"):
        _pa(ExpectedEffect.PRESERVE, target, direction)


def _result(ref_eval, pert_eval):
    return PerturbationResult(
        reference=Answer(id="r", text="t"),
        reference_eval=ref_eval,
        perturbed=_pa(ExpectedEffect.PRESERVE),
        perturbed_eval=pert_eval,
    )


def test_deltas_complete():
    d = _result(_eval(), _eval()).deltas()
    assert set(d) == set(ALL_CRITERIA)


@pytest.mark.parametrize("ref_kw,pert_kw", [
    ({"skip": ("depth",)}, {}),   # reference missing a criterion (used to be dropped silently)
    ({}, {"skip": ("depth",)}),   # perturbed missing a criterion (used to be a bare KeyError)
])
def test_deltas_reject_incomplete_scores(ref_kw, pert_kw):
    with pytest.raises(ValueError, match="Cannot compute deltas"):
        _result(_eval(**ref_kw), _eval(**pert_kw)).deltas()
