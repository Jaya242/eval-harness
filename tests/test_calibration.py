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
