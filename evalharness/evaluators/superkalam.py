"""Live-mode evaluator: calls the Claude API to score an answer against the
SuperKalam 4-criterion rubric.

In a production submission this class would be replaced with a real adapter for
the SuperKalam Mains-evaluation endpoint. Using Claude here is a stand-in that:
  - shows the harness works with real stochastic LLM output
  - lets us calibrate a genuine noise floor
  - has NO dependency on SuperKalam credentials so the repo is self-contained

Requires `ANTHROPIC_API_KEY`. Fails loudly at construction time if missing,
because pretending to be live-mode when we're actually falling back to fixtures
would silently corrupt the reliability numbers.
"""
from __future__ import annotations

import json
import math
import os
import re

from evalharness.experiment import sha256_json, sha256_text
from evalharness.rubrics import SUPERKALAM_4CRIT
from evalharness.types import ALL_CRITERIA, Answer, CriterionKey, CriterionScore, EvalResult


_MODEL = "claude-sonnet-4-6"
_MAX_TOKENS = 200


_PROMPT_TEMPLATE = """You are a strict UPSC Mains examiner. Score the following
student answer on the 4-criterion rubric, each on a scale of 0-10.

Criteria:
- understanding: {understanding}
- structure: {structure}
- facts: {facts}
- depth: {depth}

Student answer:
\"\"\"
{answer}
\"\"\"

Respond with ONLY a JSON object of the form:
{{"understanding": <float 0-10>, "structure": <float 0-10>, "facts": <float 0-10>, "depth": <float 0-10>}}
No prose, no code fences, no explanation.
"""


class SuperKalamEvaluator:
    name = "superkalam"
    seedable = False  # the API offers no sampling seed

    def __init__(self) -> None:
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError(
                "SuperKalamEvaluator requires ANTHROPIC_API_KEY. Use FixtureEvaluator "
                "(--demo) for offline runs — do NOT silently downgrade in live mode."
            )
        # Import lazily so demo mode doesn't require anthropic to be importable.
        from anthropic import Anthropic  # type: ignore

        self._client = Anthropic()

    @property
    def identity(self) -> dict[str, str]:
        """What a calibration depends on. Hashes stand in for the prompt and rubric text."""
        return {
            "model": _MODEL,
            "prompt_sha256": sha256_text(_PROMPT_TEMPLATE),
            "rubric_sha256": sha256_json(SUPERKALAM_4CRIT),
            "max_tokens": str(_MAX_TOKENS),
            "temperature": "api-default",
        }

    def evaluate(self, answer: Answer) -> EvalResult:
        prompt = _PROMPT_TEMPLATE.format(answer=answer.text, **SUPERKALAM_4CRIT)
        resp = self._client.messages.create(
            model=_MODEL,
            max_tokens=_MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = "".join(
            block.text for block in resp.content if getattr(block, "type", "") == "text"
        )
        return self._parse(raw, answer.id)

    def _parse(self, raw: str, answer_id: str) -> EvalResult:
        """Parse the model's JSON reply. Invalid scores are rejected, never clipped:
        clipping would hide a model answering on the wrong scale (e.g. 85 -> 10)."""
        # Tolerate stray whitespace or code fences.
        match = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
        if not match:
            raise ValueError(f"Evaluator returned no JSON object: {raw[:200]!r}")
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Evaluator returned invalid JSON ({exc}): {match.group(0)[:200]!r}"
            ) from exc

        scores: list[CriterionScore] = []
        for c in ALL_CRITERIA:
            if c not in data:
                raise ValueError(f"Missing criterion {c!r} in evaluator response: {data}")
            value = data[c]
            if value is None:
                raise ValueError(f"Null score for criterion {c!r} in evaluator response: {data}")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"Non-numeric score for criterion {c!r}: {value!r} (expected a number 0-10)"
                )
            if not math.isfinite(value):
                raise ValueError(f"Non-finite score for criterion {c!r}: {value!r}")
            if not 0.0 <= value <= 10.0:
                raise ValueError(
                    f"Out-of-range score for criterion {c!r}: {value!r} (expected 0-10)"
                )
            scores.append(
                CriterionScore(
                    criterion=c,
                    score=round(float(value), 2),
                    rationale=SUPERKALAM_4CRIT[c],
                )
            )
        return EvalResult(answer_id=answer_id, scores=tuple(scores))
