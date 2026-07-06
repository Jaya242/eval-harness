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
import os
import re

from evalharness.rubrics import SUPERKALAM_4CRIT
from evalharness.types import ALL_CRITERIA, Answer, CriterionKey, CriterionScore, EvalResult


_MODEL = "claude-sonnet-4-6"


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

    def evaluate(self, answer: Answer) -> EvalResult:
        prompt = _PROMPT_TEMPLATE.format(answer=answer.text, **SUPERKALAM_4CRIT)
        resp = self._client.messages.create(
            model=_MODEL,
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = "".join(
            block.text for block in resp.content if getattr(block, "type", "") == "text"
        )
        return self._parse(raw, answer.id)

    def _parse(self, raw: str, answer_id: str) -> EvalResult:
        # Tolerate stray whitespace or code fences.
        match = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
        if not match:
            raise ValueError(f"Evaluator returned no JSON object: {raw[:200]!r}")
        data = json.loads(match.group(0))

        scores: list[CriterionScore] = []
        for c in ALL_CRITERIA:
            if c not in data:
                raise ValueError(f"Missing criterion {c!r} in evaluator response: {data}")
            raw_score = float(data[c])
            clipped = max(0.0, min(10.0, raw_score))
            scores.append(
                CriterionScore(
                    criterion=c,
                    score=round(clipped, 2),
                    rationale=SUPERKALAM_4CRIT[c],
                )
            )
        return EvalResult(answer_id=answer_id, scores=tuple(scores))
