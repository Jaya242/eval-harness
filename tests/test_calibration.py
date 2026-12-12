"""Calibration must actually run K runs and produce nonzero sigma for a stochastic
evaluator. If sigma is always zero, we're calibrating a deterministic mock, not
the real thing."""
from evalharness.calibration import calibrate
from evalharness.evaluators.fixture import FixtureEvaluator
from evalharness.fixtures.loader import load_demo_answers
from evalharness.types import ALL_CRITERIA


def test_calibration_produces_nonzero_sigma():
    ev = FixtureEvaluator()
    answers = load_demo_answers()[:5]
    cal = calibrate(ev, answers, k_runs=5)
    assert cal.n_reference_answers == 5
    assert cal.k_runs_per_answer == 5
    for c in ALL_CRITERIA:
        assert cal.sigma_per_criterion[c] > 0, f"σ for {c} must be > 0 for a stochastic evaluator"
        assert cal.epsilon_per_criterion[c] == 3 * cal.sigma_per_criterion[c], (
            "ε must equal 3σ"
        )


def test_calibration_persist_and_load(tmp_path):
    ev = FixtureEvaluator()
    answers = load_demo_answers()[:3]
    cal = calibrate(ev, answers, k_runs=3)
    p = tmp_path / "cal.json"
    cal.save(p)
    from evalharness.calibration import Calibration
    loaded = Calibration.load(p)
    assert loaded.sigma_per_criterion == cal.sigma_per_criterion
    assert loaded.epsilon_per_criterion == cal.epsilon_per_criterion


# --- Validation and methodology tests -------------------------------------------------

import statistics

import pytest

from evalharness.calibration import Calibration
from evalharness.types import Answer, CriterionScore, EvalResult


class ScriptedEvaluator:
    """Returns a pre-scripted list of score tuples, one per call (cycling)."""

    name = "scripted"

    def __init__(self, outputs):
        self._outputs = list(outputs)
        self.calls = 0

    def evaluate(self, answer: Answer) -> EvalResult:
        scores = self._outputs[self.calls % len(self._outputs)]
        self.calls += 1
        return EvalResult(answer_id=answer.id, scores=tuple(scores))


def _full(value: float = 5.0, **overrides: float):
    return [
        CriterionScore(criterion=c, score=overrides.get(c, value)) for c in ALL_CRITERIA
    ]


def _answers(n: int = 2):
    return [Answer(id=f"a{i}", text=f"answer {i}") for i in range(n)]


def test_valid_calibration_uses_per_answer_sample_stdev_then_mean():
    # Answer a0 sees depth 2,4 (sample sd = sqrt(2)); answer a1 sees depth 6,6 (sd = 0).
    depth_by_call = [2.0, 4.0, 6.0, 6.0]
    ev = ScriptedEvaluator([_full(depth=d) for d in depth_by_call])
    cal = calibrate(ev, _answers(2), k_runs=2)

    expected_sigma = statistics.mean([statistics.stdev([2.0, 4.0]), 0.0])
    assert cal.sigma_per_criterion["depth"] == pytest.approx(expected_sigma)
    assert cal.epsilon_per_criterion["depth"] == pytest.approx(3 * expected_sigma)
    assert cal.evaluator_name == "scripted"
    assert cal.n_reference_answers == 2
    assert cal.k_runs_per_answer == 2
    assert ev.calls == 4  # 2 answers x 2 runs, no extra calls


def test_default_k_runs_is_five():
    ev = ScriptedEvaluator([_full()])
    cal = calibrate(ev, _answers(2))
    assert cal.k_runs_per_answer == 5
    assert ev.calls == 10


def test_identical_scores_give_zero_sigma_and_epsilon():
    ev = ScriptedEvaluator([_full(7.0)])
    cal = calibrate(ev, _answers(3), k_runs=4)
    for c in ALL_CRITERIA:
        assert cal.sigma_per_criterion[c] == 0.0
        assert cal.epsilon_per_criterion[c] == 0.0


@pytest.mark.parametrize("bad_k", [1, 0, -3, 2.0, 2.5, "5", None, True])
def test_invalid_k_runs_rejected(bad_k):
    ev = ScriptedEvaluator([_full()])
    with pytest.raises(ValueError, match="k_runs"):
        calibrate(ev, _answers(1), k_runs=bad_k)
    assert ev.calls == 0  # fail fast, before any evaluator call


@pytest.mark.parametrize("empty", [[], (), iter(())])
def test_empty_reference_answers_rejected(empty):
    ev = ScriptedEvaluator([_full()])
    with pytest.raises(ValueError, match="reference answer"):
        calibrate(ev, empty, k_runs=3)
    assert ev.calls == 0


def test_generator_of_reference_answers_is_accepted():
    ev = ScriptedEvaluator([_full()])
    cal = calibrate(ev, (a for a in _answers(2)), k_runs=2)
    assert cal.n_reference_answers == 2


def test_missing_criterion_rejected():
    incomplete = [s for s in _full() if s.criterion != "facts"]
    ev = ScriptedEvaluator([incomplete])
    with pytest.raises(ValueError, match=r"(?i)missing.*facts"):
        calibrate(ev, _answers(1), k_runs=2)


def test_missing_criterion_on_later_run_rejected():
    # First run is fine; second run drops a criterion. Must not be averaged over.
    ev = ScriptedEvaluator([_full(), [s for s in _full() if s.criterion != "depth"]])
    with pytest.raises(ValueError, match=r"(?i)missing.*run 2.*depth"):
        calibrate(ev, _answers(1), k_runs=2)


def test_duplicate_criterion_rejected():
    dup = _full() + [CriterionScore(criterion="structure", score=1.0)]
    ev = ScriptedEvaluator([dup])
    with pytest.raises(ValueError, match=r"(?i)duplicate.*structure"):
        calibrate(ev, _answers(1), k_runs=2)


def test_unexpected_criterion_rejected():
    # CriterionScore's Literal rejects unknown keys at construction, so bypass
    # validation to simulate a misbehaving evaluator.
    rogue = CriterionScore.model_construct(criterion="style", score=5.0, rationale="")
    ev = ScriptedEvaluator([_full() + [rogue]])
    with pytest.raises(ValueError, match=r"(?i)unexpected.*style"):
        calibrate(ev, _answers(1), k_runs=2)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_score_rejected(bad):
    broken = CriterionScore.model_construct(criterion="depth", score=bad, rationale="")
    scores = [s for s in _full() if s.criterion != "depth"] + [broken]
    ev = ScriptedEvaluator([scores])
    with pytest.raises(ValueError, match=r"(?i)non-finite.*depth"):
        calibrate(ev, _answers(1), k_runs=2)


def test_save_load_round_trip_preserves_all_fields(tmp_path):
    ev = ScriptedEvaluator([_full(depth=d) for d in (1.0, 3.0, 5.0, 9.0)])
    cal = calibrate(ev, _answers(2), k_runs=2)
    p = tmp_path / "cal.json"
    cal.save(p)
    loaded = Calibration.load(p)
    assert loaded == cal
    assert loaded.epsilon("depth") == cal.epsilon("depth")
