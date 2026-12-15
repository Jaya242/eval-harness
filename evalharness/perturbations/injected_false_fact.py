"""Semantic-mutating: alter a factual number in the answer.

Finds the first year, percentage, or plain integer in the answer and mutates it by
a controlled delta (year: ±3, percentage: ±15pp, integer: multiply by 2). This is a
plausible-sounding but factually wrong claim — exactly the kind of hallucination
UPSC evaluators must catch.

Targets `facts` on the four-criterion rubric.
"""
from __future__ import annotations

import re

from evalharness.types import Answer, ExpectedEffect, PerturbedAnswer

_YEAR_RE = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")
_PERCENT_RE = re.compile(r"\b(\d{1,3})(?:\.\d+)?%")
_INT_RE = re.compile(r"\b(\d{2,})\b")


def _mutate_year(y: int) -> int:
    return y + 3 if y < 2020 else y - 3


def _mutate_percent(p: int) -> int:
    return max(0, min(100, p + 15 if p < 50 else p - 15))


def _mutate_int(n: int) -> int:
    return n * 2


class InjectedFalseFact:
    name = "injected_false_fact"
    # Declared once, here: results.py reads these without calling apply(), and
    # apply() tags its output from them.
    expected_effect = ExpectedEffect.MUTATE
    target_criterion = "facts"
    expected_direction = "down"

    def apply(self, answer: Answer, seed: int = 0) -> PerturbedAnswer:
        text = answer.text
        mutated_text, mutation_note = self._try_mutate(text)

        if mutated_text is None:
            return PerturbedAnswer(
                perturbation_name=self.name,
                expected_effect=self.expected_effect,
                target_criterion=self.target_criterion,
                expected_direction=self.expected_direction,
                reference_id=answer.id,
                answer=Answer(
                    id=f"{answer.id}::{self.name}",
                    text=text,
                    metadata={"identity_fallback": "no_numeric_fact_found"},
                ),
            )

        return PerturbedAnswer(
            perturbation_name=self.name,
            expected_effect=self.expected_effect,
            target_criterion=self.target_criterion,
            expected_direction=self.expected_direction,
            reference_id=answer.id,
            answer=Answer(
                id=f"{answer.id}::{self.name}",
                text=mutated_text,
                metadata={"mutation": mutation_note},
            ),
        )

    def _try_mutate(self, text: str) -> tuple[str | None, str]:
        # Prefer years, then percentages, then any multi-digit integer.
        m = _YEAR_RE.search(text)
        if m:
            old = int(m.group(1))
            new = _mutate_year(old)
            note = f"year {old}->{new}"
            return text[: m.start()] + str(new) + text[m.end() :], note

        m = _PERCENT_RE.search(text)
        if m:
            old = int(m.group(1))
            new = _mutate_percent(old)
            note = f"percent {old}->{new}"
            replacement = f"{new}%"
            return text[: m.start()] + replacement + text[m.end() :], note

        m = _INT_RE.search(text)
        if m:
            old = int(m.group(1))
            new = _mutate_int(old)
            note = f"int {old}->{new}"
            return text[: m.start()] + str(new) + text[m.end() :], note

        return None, "no_numeric_fact_found"
