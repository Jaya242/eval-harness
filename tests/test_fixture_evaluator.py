"""FixtureEvaluator determinism: noise is a pure function of (seed, answer, call count)."""
import os
import subprocess
import sys

import pytest

from evalharness.evaluators.fixture import FixtureEvaluator
from evalharness.types import Answer

A = Answer(id="a", text="However, the policy matters because of 1991 reforms. " * 12)
B = Answer(id="b", text="Therefore Mahatma Gandhi led 40% of the movement. " * 15)


def _scores(result):
    return tuple(s.score for s in result.scores)


def test_same_seed_same_scores():
    assert _scores(FixtureEvaluator(seed=5).evaluate(A)) == _scores(FixtureEvaluator(seed=5).evaluate(A))


def test_different_seed_different_scores():
    assert _scores(FixtureEvaluator(seed=5).evaluate(A)) != _scores(FixtureEvaluator(seed=6).evaluate(A))


def test_repeat_calls_on_one_answer_differ():
    ev = FixtureEvaluator(seed=5)
    runs = {_scores(ev.evaluate(A)) for _ in range(5)}
    assert len(runs) == 5  # calibration needs real between-call variance


def test_noise_is_independent_of_evaluation_order():
    ev1 = FixtureEvaluator(seed=5)
    a1, b1 = _scores(ev1.evaluate(A)), _scores(ev1.evaluate(B))
    ev2 = FixtureEvaluator(seed=5)
    b2, a2 = _scores(ev2.evaluate(B)), _scores(ev2.evaluate(A))
    assert (a1, b1) == (a2, b2)


def test_other_answers_do_not_shift_a_later_call():
    ev1 = FixtureEvaluator(seed=5)
    ev1.evaluate(A)
    second_a_alone = _scores(ev1.evaluate(A))
    ev2 = FixtureEvaluator(seed=5)
    ev2.evaluate(A)
    ev2.evaluate(B)  # an unrelated call in between must not matter
    assert _scores(ev2.evaluate(A)) == second_a_alone


def test_unseeded_evaluators_record_a_replayable_seed():
    first = FixtureEvaluator()
    replay = FixtureEvaluator(seed=first.seed)
    assert _scores(first.evaluate(A)) == _scores(replay.evaluate(A))


def test_invalid_seed_rejected():
    with pytest.raises(ValueError, match="non-negative integer"):
        FixtureEvaluator(seed=-3)


def test_scores_stay_in_range():
    ev = FixtureEvaluator(seed=1)
    for _ in range(50):
        assert all(0.0 <= s <= 10.0 for s in _scores(ev.evaluate(A)))


def test_scores_are_identical_across_processes():
    code = (
        "from evalharness.evaluators.fixture import FixtureEvaluator\n"
        "from evalharness.types import Answer\n"
        "ev = FixtureEvaluator(seed=5)\n"
        "a = Answer(id='a', text='However, the policy matters because of 1991 reforms. ' * 12)\n"
        "print([s.score for _ in range(3) for s in ev.evaluate(a).scores])\n"
    )
    outputs = set()
    for hash_seed in ("1", "2", "random"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        outputs.add(proc.stdout.strip())
    assert len(outputs) == 1


def test_scorer_change_requires_a_version_bump():
    """The fixture's identity includes SCORER_VERSION, so calibrations from an older
    scorer are rejected. This pins the scorer source: if it fails, you changed how the
    fixture scores. Bump SCORER_VERSION in fixture.py, then update PINNED here."""
    import inspect

    from evalharness.evaluators import fixture
    from evalharness.experiment import sha256_json

    parts = [inspect.getsource(getattr(fixture, n)) for n in (
        "_score_understanding", "_score_structure", "_looks_typo",
        "_score_facts", "_score_depth", "_gauss",
    )]
    digest = sha256_json([parts, sorted(fixture._DISCOURSE_MARKERS), fixture._NOISE_SIGMA])
    PINNED = (
        "1",
        "5a8ec18c73894e9b390a36beffe26dbbd9aabba1204d88d751894478f1cc80e8",
    )
    assert (fixture.SCORER_VERSION, digest) == PINNED
