"""Semantic-preserving typo injection using a real QWERTY-adjacency map.

Random character noise produces nonsense; a real evaluator ignores nonsense words.
That would make invariance rate look artificially high. Instead we simulate
realistic finger slips: substitute a character with one of its physical neighbors on
a US QWERTY keyboard. These stay pronounceable and pass most spell-check leniency.

Rate is capped so we don't destroy the answer — we're testing evaluator robustness,
not evaluator error correction.
"""
from __future__ import annotations

import random

from evalharness.types import Answer, ExpectedEffect, PerturbedAnswer

# US QWERTY physical neighbors (both directions).
_QWERTY_ADJACENCY: dict[str, str] = {
    "q": "wa", "w": "qeas", "e": "wrsd", "r": "etdf", "t": "ryfg",
    "y": "tugh", "u": "yihj", "i": "uojk", "o": "ipkl", "p": "ol",
    "a": "qwsz", "s": "awedxz", "d": "serfcx", "f": "drtgvc", "g": "ftyhbv",
    "h": "gyujnb", "j": "huikmn", "k": "jiolm", "l": "kop",
    "z": "asx", "x": "zsdc", "c": "xdfv", "v": "cfgb", "b": "vghn",
    "n": "bhjm", "m": "njk",
}

TYPO_RATE = 0.02  # ~2% of alpha characters get a neighbor substitution


class TypoInjection:
    name = "typo_injection"
    # Declared once, here: results.py reads these without calling apply(), and
    # apply() tags its output from them.
    expected_effect = ExpectedEffect.PRESERVE
    target_criterion = None
    expected_direction = None

    def apply(self, answer: Answer, seed: int = 0) -> PerturbedAnswer:
        rng = random.Random(seed)
        out: list[str] = []
        for ch in answer.text:
            lower = ch.lower()
            if lower in _QWERTY_ADJACENCY and rng.random() < TYPO_RATE:
                neighbor = rng.choice(_QWERTY_ADJACENCY[lower])
                if ch.isupper():
                    neighbor = neighbor.upper()
                out.append(neighbor)
            else:
                out.append(ch)
        return PerturbedAnswer(
            perturbation_name=self.name,
            expected_effect=self.expected_effect,
            target_criterion=self.target_criterion,
            expected_direction=self.expected_direction,
            reference_id=answer.id,
            answer=Answer(
                id=f"{answer.id}::{self.name}",
                text="".join(out),
                metadata={"seed": seed, "typo_rate": TYPO_RATE},
            ),
        )
