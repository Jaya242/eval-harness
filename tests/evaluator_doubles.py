"""Test doubles for evaluators the package does not ship.

``RemoteStyleEvaluator`` stands in for any evaluator that calls a remote model: it is not
seedable, and its identity (what a calibration depends on) is built from a model name, a
prompt template hash, a rubric hash and settings. The module-level constants feed the
identity, so a test can change one with ``monkeypatch.setattr`` and see exactly one identity
key change. It never makes a network call and needs no credential.
"""
from __future__ import annotations

from evalharness.experiment import sha256_json, sha256_text
from evalharness.rubrics import FOUR_CRITERIA_RUBRIC
from evalharness.types import ALL_CRITERIA, Answer, CriterionScore, EvalResult

_MODEL = "model-a"
_MAX_TOKENS = 200
_PROMPT_TEMPLATE = "Score the answer below on four criteria, 0-10 each.\n{answer}\n"
_RUBRIC = FOUR_CRITERIA_RUBRIC


class RemoteStyleEvaluator:
    name = "remote-style"
    seedable = False  # as for any remote model that offers no sampling seed
    makes_external_calls = False  # this double never touches a network, so no cost approval

    @property
    def identity(self) -> dict[str, str]:
        return {
            "model": _MODEL,
            "prompt_sha256": sha256_text(_PROMPT_TEMPLATE),
            "rubric_sha256": sha256_json(_RUBRIC),
            "max_tokens": str(_MAX_TOKENS),
            "temperature": "api-default",
        }

    def evaluate(self, answer: Answer) -> EvalResult:
        return EvalResult(
            answer_id=answer.id,
            scores=tuple(CriterionScore(criterion=c, score=5.0) for c in ALL_CRITERIA),
        )
