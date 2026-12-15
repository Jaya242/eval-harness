"""Semantic-mutating: drop a subordinate clause.

This is the exact silent-drop failure mode observed in machine translation
pipelines under length pressure: the answer's structure is preserved but a
subordinate clause carrying analytical depth vanishes. On the SuperKalam 4-crit
rubric, this should show up primarily as a drop in `depth`.

We detect subordinate clauses conservatively: sentences containing one of a small
set of discourse markers (because/since/although/however/moreover/furthermore/
additionally/for instance/for example). We drop the first such sentence found.

If the reference answer has zero detectable subordinate clauses, we fall back to
dropping the last sentence — still a MUTATE, still targeting depth.
"""
from __future__ import annotations

import re

from evalharness.types import Answer, ExpectedEffect, PerturbedAnswer

_MARKERS = (
    "because", "since", "although", "however", "moreover",
    "furthermore", "additionally", "for instance", "for example",
)


def _split_sentences(text: str) -> list[str]:
    # Split on sentence-final punctuation, keeping the punctuation attached.
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


def _has_marker(sentence: str) -> bool:
    s = sentence.lower()
    return any(m in s for m in _MARKERS)


class DroppedClause:
    name = "dropped_clause"
    # Declared once, here: results.py reads these without calling apply(), and
    # apply() tags its output from them.
    expected_effect = ExpectedEffect.MUTATE
    target_criterion = "depth"
    expected_direction = "down"

    def apply(self, answer: Answer, seed: int = 0) -> PerturbedAnswer:
        sentences = _split_sentences(answer.text)
        if not sentences:
            return self._identity_fallback(answer, reason="empty")

        drop_index = next(
            (i for i, s in enumerate(sentences) if _has_marker(s)),
            len(sentences) - 1,  # fallback: last sentence
        )
        # Never drop the only sentence.
        if len(sentences) == 1:
            return self._identity_fallback(answer, reason="single_sentence")

        kept = sentences[:drop_index] + sentences[drop_index + 1 :]
        new_text = " ".join(kept)

        return PerturbedAnswer(
            perturbation_name=self.name,
            expected_effect=self.expected_effect,
            target_criterion=self.target_criterion,
            expected_direction=self.expected_direction,
            reference_id=answer.id,
            answer=Answer(
                id=f"{answer.id}::{self.name}",
                text=new_text,
                metadata={
                    "dropped_sentence_index": drop_index,
                    "dropped_sentence": sentences[drop_index],
                },
            ),
        )

    def _identity_fallback(self, answer: Answer, reason: str) -> PerturbedAnswer:
        """When the answer is too short to meaningfully drop a clause, return unchanged.
        Marked as MUTATE so metrics know to expect drift — but the identity fallback
        also gets tagged in metadata so the failure taxonomy can surface it.
        """
        return PerturbedAnswer(
            perturbation_name=self.name,
            expected_effect=self.expected_effect,
            target_criterion=self.target_criterion,
            expected_direction=self.expected_direction,
            reference_id=answer.id,
            answer=Answer(
                id=f"{answer.id}::{self.name}",
                text=answer.text,
                metadata={"identity_fallback": reason},
            ),
        )
