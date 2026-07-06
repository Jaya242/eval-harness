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
import random
import re

from evalharness.protocols import Evaluator
from evalharness.rubrics import SUPERKALAM_4CRIT
from evalharness.types import ALL_CRITERIA, Answer, CriterionScore, EvalResult

_DISCOURSE_MARKERS = {
    "however", "therefore", "moreover", "furthermore", "additionally",
    "consequently", "although", "whereas", "nevertheless", "hence",
    "because", "since", "thus", "in addition", "for instance", "for example",
}
_NOISE_SIGMA = 0.3


def _seed_for_answer(answer_text: str, run_salt: int = 0) -> int:
    """Per-call seed derived from answer text + a random salt.

    The salt varies each call so we get real per-call variance for noise-floor
    calibration — not artificial determinism.
    """
    h = hashlib.md5(f"{answer_text}::{run_salt}".encode()).hexdigest()
    return int(h[:8], 16)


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

    def __init__(self, run_salt: int | None = None) -> None:
        # New random salt per instance so different calls produce different noise.
        self._run_salt = run_salt if run_salt is not None else random.randint(0, 10**9)

    def evaluate(self, answer: Answer) -> EvalResult:
        base_scores = {
            "understanding": _score_understanding(answer.text),
            "structure": _score_structure(answer.text),
            "facts": _score_facts(answer.text),
            "depth": _score_depth(answer.text),
        }
        # Fresh salt per call so we get real between-call variance.
        self._run_salt += 1
        rng = random.Random(_seed_for_answer(answer.text, self._run_salt))
        noisy = {
            c: max(0.0, min(10.0, base_scores[c] + rng.gauss(0.0, _NOISE_SIGMA)))
            for c in ALL_CRITERIA
        }
        return EvalResult(
            answer_id=answer.id,
            scores=tuple(
                CriterionScore(
                    criterion=c,
                    score=round(noisy[c], 2),
                    rationale=SUPERKALAM_4CRIT[c],
                )
                for c in ALL_CRITERIA
            ),
        )


# Runtime protocol check — surfaces interface drift at import time.
_check: Evaluator = FixtureEvaluator()
