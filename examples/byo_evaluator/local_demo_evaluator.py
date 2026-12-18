"""LOCAL DEMONSTRATION EVALUATOR. It is not an LLM and says nothing about any real grader.

It scores answers with simple text heuristics plus a little random noise, so that an
EvalGuard run has something to measure without an API key or any cost. Use it to learn the
workflow and to check your install. To test a real LLM grader, copy
``llm_evaluator_anthropic.py`` (or write your own) and follow docs/custom-evaluator.md.

    evalharness run --dataset examples/byo_evaluator/dataset \\
        --evaluator local_demo_evaluator:LocalDemoEvaluator \\
        --seed 7 --k-runs 3 --calibration-path /tmp/cal.json --report /tmp/out
(run from examples/byo_evaluator/ so Python can find this file)
"""
from __future__ import annotations

import hashlib
import random

from evalharness.types import EvalInput, EvalResult


class LocalDemoEvaluator:
    name = "local-demo"
    seedable = True  # noise below is a pure function of the seed, the text and the call count
    makes_external_calls = False  # no network, no cost: EvalGuard will not ask for approval
    identity = {"kind": "local-heuristic", "version": "1"}  # what a saved calibration depends on

    def __init__(self, seed: int | None = None) -> None:
        self._seed = 0 if seed is None else seed
        self._calls: dict[str, int] = {}

    def evaluate(self, item: EvalInput) -> EvalResult:
        text = item.answer
        words = text.split()
        sentences = max(1, sum(text.count(m) for m in ".!?"))
        digits = sum(ch.isdigit() for ch in text)
        markers = sum(w.strip(".,;").lower() in {"because", "therefore", "however", "moreover",
                                                  "consequently", "furthermore", "although", "since"}
                      for w in words)
        base = {
            "understanding": min(9.0, 3.0 + len(words) / 20),
            "structure": min(9.0, 4.0 + sentences * 0.6),
            "facts": min(9.0, 4.0 + min(digits, 8) * 0.5),
            "depth": min(9.0, 3.5 + markers * 1.0),
        }
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        call = self._calls.get(digest, 0)
        self._calls[digest] = call + 1
        rng = random.Random(f"{self._seed}:{digest}:{call}")
        return item.result(
            {c: round(max(0.0, min(10.0, v + rng.gauss(0.0, 0.4))), 2) for c, v in base.items()},
            rationale="local heuristic, not a real judgement",
        )
