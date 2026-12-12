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
    with pytest.warns(UserWarning, match="epsilon"):
        cal = calibrate(ev, _answers(2))
    assert cal.k_runs_per_answer == 5
    assert ev.calls == 10


def test_identical_scores_give_zero_sigma_and_epsilon():
    ev = ScriptedEvaluator([_full(7.0)])
    with pytest.warns(UserWarning, match="epsilon"):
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
    with pytest.warns(UserWarning, match="epsilon"):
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


# --- Day 3: shared evaluator boundary ---------------------------------------------------

from evalharness.calibration import evaluate_checked


class _RawEvaluator:
    """Returns whatever it was constructed with (or raises it)."""

    name = "raw"

    def __init__(self, output):
        self._output = output

    def evaluate(self, answer):
        if isinstance(self._output, BaseException):
            raise self._output
        return self._output


def _ok_result(answer_id="a0"):
    return EvalResult(answer_id=answer_id, scores=tuple(_full()))


def test_evaluate_checked_passes_valid_result_through():
    result = _ok_result()
    assert evaluate_checked(_RawEvaluator(result), Answer(id="a0", text="t")) is result


def test_evaluate_checked_rejects_non_eval_result():
    with pytest.raises(ValueError, match=r"(?i)invalid return type.*answer 'a0'.*got dict"):
        evaluate_checked(_RawEvaluator({"facts": 5}), Answer(id="a0", text="t"))


def test_evaluate_checked_rejects_answer_id_mismatch():
    with pytest.raises(ValueError, match=r"(?i)mismatched answer_id.*expected 'a0'.*'OTHER'"):
        evaluate_checked(_RawEvaluator(_ok_result("OTHER")), Answer(id="a0", text="t"))


@pytest.mark.parametrize("bad", [-0.5, 10.5, 85.0])
def test_evaluate_checked_rejects_out_of_range_scores(bad):
    broken = CriterionScore.model_construct(criterion="depth", score=bad, rationale="")
    scores = [s for s in _full() if s.criterion != "depth"] + [broken]
    ev = _RawEvaluator(EvalResult(answer_id="a0", scores=tuple(scores)))
    with pytest.raises(ValueError, match=r"(?i)out-of-range.*depth"):
        evaluate_checked(ev, Answer(id="a0", text="t"))


@pytest.mark.parametrize("bad", ["7", None, True])
def test_evaluate_checked_rejects_non_numeric_scores(bad):
    broken = CriterionScore.model_construct(criterion="depth", score=bad, rationale="")
    scores = [s for s in _full() if s.criterion != "depth"] + [broken]
    ev = _RawEvaluator(EvalResult(answer_id="a0", scores=tuple(scores)))
    with pytest.raises(ValueError, match=r"(?i)invalid score.*depth"):
        evaluate_checked(ev, Answer(id="a0", text="t"))


def test_evaluate_checked_error_names_evaluator_answer_and_context():
    incomplete = EvalResult(answer_id="a0", scores=tuple(_full())[:3])
    with pytest.raises(ValueError) as info:
        evaluate_checked(_RawEvaluator(incomplete), Answer(id="a0", text="t"),
                         context="perturbation 'paraphrase'")
    msg = str(info.value)
    assert "'raw'" in msg and "'a0'" in msg and "perturbation 'paraphrase'" in msg


def test_evaluate_checked_wraps_evaluator_exceptions_with_context():
    boom = TimeoutError("api timeout")
    with pytest.raises(RuntimeError, match=r"'raw' failed for answer 'a0', run 3 of 5.*TimeoutError") as info:
        evaluate_checked(_RawEvaluator(boom), Answer(id="a0", text="t"), context="run 3 of 5")
    assert info.value.__cause__ is boom


def test_calibrate_failure_reports_answer_and_run():
    class FailsOnThirdCall(ScriptedEvaluator):
        def evaluate(self, answer):
            if self.calls == 2:
                raise TimeoutError("api timeout")
            return super().evaluate(answer)

    ev = FailsOnThirdCall([_full()])
    with pytest.raises(RuntimeError, match=r"answer 'a0', run 3 of 3"):
        calibrate(ev, _answers(1), k_runs=3)


def test_calibrate_rejects_malformed_output_with_answer_id_and_run():
    ev = ScriptedEvaluator([_full(), _full()[:3]])
    with pytest.raises(ValueError, match=r"(?i)missing.*answer 'a1', run 2 of 2") as info:
        calibrate(ev, _answers(2)[1:], k_runs=2)  # only answer a1
    assert "'scripted'" in str(info.value)


def test_calibrate_rejects_duplicate_reference_ids():
    ev = ScriptedEvaluator([_full()])
    dup = [Answer(id="x", text="1"), Answer(id="y", text="2"), Answer(id="x", text="3")]
    with pytest.raises(ValueError, match=r"Duplicate reference answer ids: \['x'\]"):
        calibrate(ev, dup, k_runs=2)
    assert ev.calls == 0


@pytest.mark.parametrize("bad_name", ["", "   ", None, 5])
def test_calibrate_rejects_evaluator_without_usable_name(bad_name):
    class Nameless(ScriptedEvaluator):
        name = bad_name

    with pytest.raises(ValueError, match="non-empty string 'name'"):
        calibrate(Nameless([_full()]), _answers(1), k_runs=2)


# --- Day 3: Calibration model validation --------------------------------------------------


def _cal_kwargs(**overrides):
    kw = dict(
        evaluator_name="judge",
        n_reference_answers=3,
        k_runs_per_answer=5,
        sigma_per_criterion={c: 0.2 for c in ALL_CRITERIA},
        epsilon_per_criterion={c: 0.6 for c in ALL_CRITERIA},
    )
    kw.update(overrides)
    return kw


def test_calibration_valid_model_accepted():
    assert Calibration(**_cal_kwargs()).epsilon("facts") == 0.6


@pytest.mark.parametrize("overrides,match", [
    ({"evaluator_name": ""}, "evaluator_name"),
    ({"evaluator_name": "   "}, "evaluator_name"),
    ({"n_reference_answers": 0}, "n_reference_answers"),
    ({"k_runs_per_answer": 1}, "k_runs_per_answer"),
    ({"k_runs_per_answer": 0}, "k_runs_per_answer"),
    ({"sigma_per_criterion": {"facts": 0.2}, "epsilon_per_criterion": {"facts": 0.6}}, "exactly the criteria"),
    ({"sigma_per_criterion": {**{c: 0.2 for c in ALL_CRITERIA}, "style": 0.2}}, "exactly the criteria"),
    ({"sigma_per_criterion": {c: -0.2 for c in ALL_CRITERIA}, "epsilon_per_criterion": {c: -0.6 for c in ALL_CRITERIA}}, "finite and >= 0"),
    ({"sigma_per_criterion": {c: float("nan") for c in ALL_CRITERIA}, "epsilon_per_criterion": {c: float("nan") for c in ALL_CRITERIA}}, "finite and >= 0"),
    ({"epsilon_per_criterion": {c: float("inf") for c in ALL_CRITERIA}}, "finite and >= 0"),
    ({"epsilon_per_criterion": {c: 0.5 for c in ALL_CRITERIA}}, "not 3 x sigma"),
])
def test_calibration_rejects_invalid_fields(overrides, match):
    with pytest.raises(ValueError, match=match):
        Calibration(**_cal_kwargs(**overrides))


def test_calibration_epsilon_tolerance_allows_float_noise():
    sigma = {c: 0.1 + 0.2 for c in ALL_CRITERIA}  # 0.30000000000000004
    eps = {c: 0.9 for c in ALL_CRITERIA}          # 3 * sigma is 0.9000000000000001
    assert Calibration(**_cal_kwargs(sigma_per_criterion=sigma, epsilon_per_criterion=eps))


def test_calibration_warns_when_all_epsilons_zero():
    zeros = {c: 0.0 for c in ALL_CRITERIA}
    with pytest.warns(UserWarning, match="All calibration epsilon values are 0"):
        Calibration(**_cal_kwargs(sigma_per_criterion=zeros, epsilon_per_criterion=zeros))


def test_calibration_no_warning_when_any_epsilon_nonzero(recwarn):
    sigma = {**{c: 0.0 for c in ALL_CRITERIA}, "facts": 0.1}
    eps = {**{c: 0.0 for c in ALL_CRITERIA}, "facts": 0.3}
    Calibration(**_cal_kwargs(sigma_per_criterion=sigma, epsilon_per_criterion=eps))
    assert not [w for w in recwarn if "epsilon" in str(w.message)]


def test_calibration_load_rejects_corrupt_json_with_path(tmp_path):
    p = tmp_path / "cal.json"
    p.write_text('{"evaluator_name": "judge"', encoding="utf-8")
    with pytest.raises(ValueError, match=r"Invalid calibration file '.*cal\.json'"):
        Calibration.load(p)


def test_calibration_load_rejects_semantically_invalid_file(tmp_path):
    p = tmp_path / "cal.json"
    bad = Calibration(**_cal_kwargs()).model_dump()
    bad["k_runs_per_answer"] = 1
    import json as _json
    p.write_text(_json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid calibration file"):
        Calibration.load(p)


def test_calibration_file_is_utf8(tmp_path):
    cal = Calibration(**_cal_kwargs(evaluator_name="σ-judge ε"))
    p = tmp_path / "cal.json"
    cal.save(p)
    assert "σ-judge ε" in p.read_bytes().decode("utf-8")
    assert Calibration.load(p) == cal
