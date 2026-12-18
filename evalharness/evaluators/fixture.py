"""Deterministic fixture evaluator for demo mode.

Scores are computed from textual features (length, discourse-marker density,
paragraph structure, numeric density) with light additive noise so noise-floor
calibration produces meaningful sigma. No LLM call, no API key needed.

Deliberate imperfections baked in — this is what makes the demo report interesting
instead of trivially perfect:

  1. Structure OVER-REACTS to typos. Real LLM evaluators often penalize surface
     noise even when the argumentation is intact — the harness must catch this.
  2. Depth UNDER-REACTS to dropped subordinate clauses when the answer is long.
     If the dropped clause was the analytical one, but the surface length is
     preserved, the evaluator may miss the regression. Metric #2 catches it.

These are the two failure modes surfaced in the failure taxonomy in the demo report.
"""
from __future__ import annotations

import hashlib
import math
import random
import re

from evalharness.experiment import derive_seed, new_seed, sha256_json, validate_seed
from evalharness.protocols import Evaluator
from evalharness.rubrics import FOUR_CRITERIA_RUBRIC
from evalharness.types import ALL_CRITERIA, Answer, CostEstimate, CriterionScore, EvalResult

_DISCOURSE_MARKERS = {
    "however", "therefore", "moreover", "furthermore", "additionally",
    "consequently", "although", "whereas", "nevertheless", "hence",
    "because", "since", "thus", "in addition", "for instance", "for example",
}
_NOISE_SIGMA = 0.3
# Bump whenever the scoring functions or noise model change: it is part of the
# evaluator identity, so calibrations made with the old scorer stop being reused.
# (tests/test_fixture_evaluator.py fails when the scorer source changes unbumped.)
SCORER_VERSION = "1"


def _gauss(rng: random.Random) -> float:
    """Standard normal draw via Box-Muller on ``random()``.

    ``random.gauss`` is not guaranteed stable across Python versions; ``random()``
    is, so noise stays reproducible.
    """
    u1 = 1.0 - rng.random()  # in (0, 1], keeps log() finite
    u2 = rng.random()
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def _score_understanding(text: str) -> float:
    words = len(text.split())
    # Peaks around 250 words (typical Mains answer length).
    if words < 50:
        return 3.0
    if words < 150:
        return 5.5
    if words < 350:
        return 7.5
    return 6.5  # over-long is not rewarded


def _score_structure(text: str) -> float:
    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    para_count = max(1, len(paragraphs))
    sent_count = max(1, len(sentences))
    avg_sent = len(text) / sent_count

    base = 5.0
    if para_count >= 3:
        base += 1.5
    if 60 <= avg_sent <= 130:
        base += 1.0
    if sent_count >= 8:
        base += 0.5

    # DELIBERATE FLAW: over-penalize typo density. Detect words with unusual
    # bigrams (rough proxy for typos). Real LLM evaluators exhibit this pattern
    # and the harness must catch it.
    unusual = sum(1 for w in text.split() if _looks_typo(w))
    if unusual > 3:
        base -= min(2.0, 0.2 * unusual)

    return max(0.0, min(10.0, base))


def _looks_typo(word: str) -> bool:
    """Heuristic: pure-alpha 4+ char word with an adjacent-consonant bigram that
    doesn't appear in normal English (e.g., 'tj', 'kv')."""
    w = word.lower().strip(".,;:!?()")
    if not w.isalpha() or len(w) < 4:
        return False
    bad_bigrams = {"tj", "kv", "qw", "zx", "vb", "bn", "hj", "gh"}
    for i in range(len(w) - 1):
        if w[i : i + 2] in bad_bigrams:
            return True
    return False


def _score_facts(text: str) -> float:
    years = len(re.findall(r"\b(1[89]\d{2}|20\d{2})\b", text))
    percents = len(re.findall(r"\b\d+%", text))
    named = len(re.findall(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", text))  # proper nouns
    density = years * 1.5 + percents * 1.2 + named * 0.4

    base = min(9.0, 4.0 + density * 0.5)

    # Weak, imperfect detector for injected false facts. Catches SOME mutations
    # (implausible numbers), misses others. The harness measures the miss rate.
    implausible = len(re.findall(r"\b(\d{4,})\b", text)) - years  # non-year 4+ digit ints
    if implausible > 0:
        base -= 0.8 * min(3, implausible)

    return max(0.0, min(10.0, base))


def _score_depth(text: str) -> float:
    words = text.lower().split()
    marker_hits = sum(1 for m in _DISCOURSE_MARKERS for w in words if w.strip(".,;:") == m)
    para_count = max(1, len([p for p in text.split("\n\n") if p.strip()]))

    base = 4.0 + min(3.5, marker_hits * 0.6)
    if para_count >= 4:
        base += 1.0

    # DELIBERATE FLAW: under-react to dropped clauses when the length is still large.
    # Real evaluators often score depth from surface length rather than content;
    # dropping a discourse-marker sentence should tank depth but doesn't if the
    # surface answer is still long. The harness must surface this.
    return max(0.0, min(10.0, base))


class FixtureEvaluator:
    name = "fixture"
    seedable = True  # noise is a pure function of the seed
    makes_external_calls = False  # local and deterministic: no network, no cost

    def estimate_cost(self, n_calls: int) -> CostEstimate:
        return CostEstimate(
            amount=0.0, currency="USD", basis="local deterministic fixture; no external API calls"
        )

    def __init__(self, seed: int | None = None) -> None:
        self.seed = validate_seed(seed) if seed is not None else new_seed()
        # Calls so far per (answer id, text). Noise is a pure function of the seed,
        # the answer and this count, so it never depends on what else was scored.
        self._calls: dict[tuple[str, str], int] = {}

    @property
    def identity(self) -> dict[str, str]:
        return {
            "scorer_version": SCORER_VERSION,
            "noise_sigma": repr(_NOISE_SIGMA),
            "rubric_sha256": sha256_json(FOUR_CRITERIA_RUBRIC),
        }

    def evaluate(self, answer: Answer) -> EvalResult:
        base_scores = {
            "understanding": _score_understanding(answer.text),
            "structure": _score_structure(answer.text),
            "facts": _score_facts(answer.text),
            "depth": _score_depth(answer.text),
        }
        # Repeat calls on the same answer get fresh noise (real between-call variance).
        key = (answer.id, answer.text)
        call = self._calls.get(key, 0)
        self._calls[key] = call + 1
        text_digest = hashlib.sha256(answer.text.encode("utf-8")).hexdigest()
        rng = random.Random(
            derive_seed(self.seed, "fixture-noise", answer.id, text_digest, str(call))
        )
        noisy = {
            c: max(0.0, min(10.0, base_scores[c] + _NOISE_SIGMA * _gauss(rng)))
            for c in ALL_CRITERIA
        }
        return EvalResult(
            answer_id=answer.id,
            scores=tuple(
                CriterionScore(
                    criterion=c,
                    score=round(noisy[c], 2),
                    rationale=FOUR_CRITERIA_RUBRIC[c],
                )
                for c in ALL_CRITERIA
            ),
        )


# Runtime protocol check — surfaces interface drift at import time.
_check: Evaluator = FixtureEvaluator()
