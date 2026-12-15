"""Semantic-preserving paraphrase via deterministic synonym substitution.

Deliberately NOT LLM-backed: perturbations must be reproducible from a seed so the
harness produces identical reports on re-runs. An LLM-backed paraphraser makes the
whole reliability signal non-reproducible.

The trade-off: coverage is narrower than LLM paraphrase, but every applied change
is a genuine synonym at the token level and is trivially auditable.
"""
from __future__ import annotations

import random
import re

from evalharness.types import Answer, ExpectedEffect, PerturbedAnswer

# Word -> semantically equivalent alternatives (careful — every entry must be
# genuinely PRESERVING; an entry that shifts meaning breaks the invariance signal).
SYNONYMS: dict[str, list[str]] = {
    "important": ["significant", "crucial"],
    "significant": ["important", "notable"],
    "however": ["nevertheless", "yet"],
    "additionally": ["moreover", "furthermore"],
    "therefore": ["hence", "thus"],
    "because": ["since", "as"],
    "helps": ["aids", "assists"],
    "provides": ["offers", "supplies"],
    "shows": ["demonstrates", "reveals"],
    "many": ["several", "numerous"],
    "very": ["highly", "extremely"],
    "different": ["various", "distinct"],
    "large": ["substantial", "considerable"],
    "small": ["minor", "limited"],
    "make": ["create", "produce"],
    "get": ["obtain", "acquire"],
    "use": ["utilize", "employ"],
    "give": ["provide", "offer"],
    "improve": ["enhance", "strengthen"],
    "reduce": ["lower", "diminish"],
}


class Paraphrase:
    name = "paraphrase"
    # Declared once, here: results.py reads these without calling apply(), and
    # apply() tags its output from them.
    expected_effect = ExpectedEffect.PRESERVE
    target_criterion = None
    expected_direction = None

    def apply(self, answer: Answer, seed: int = 0) -> PerturbedAnswer:
        rng = random.Random(seed)
        text = answer.text

        # Word-boundary substitution, preserving case where possible.
        def sub_word(m: re.Match) -> str:
            w = m.group(0)
            key = w.lower()
            if key not in SYNONYMS:
                return w
            replacement = rng.choice(SYNONYMS[key])
            if w[0].isupper():
                replacement = replacement.capitalize()
            return replacement

        new_text = re.sub(r"\b[A-Za-z]+\b", sub_word, text)

        return PerturbedAnswer(
            perturbation_name=self.name,
            expected_effect=self.expected_effect,
            target_criterion=self.target_criterion,
            expected_direction=self.expected_direction,
            reference_id=answer.id,
            answer=Answer(
                id=f"{answer.id}::{self.name}",
                text=new_text,
                metadata={"seed": seed},
            ),
        )
