"""Each perturbation must actually transform the input, not silently return it.

These tests exist because AI-generated "perturbations" have a habit of being
stubs that return the input unchanged. If any of these fail, the harness is
measuring nothing.
"""
import pytest

from evalharness.perturbations.dropped_clause import DroppedClause
from evalharness.perturbations.injected_false_fact import InjectedFalseFact
from evalharness.perturbations.paraphrase import Paraphrase
from evalharness.perturbations.typo_injection import TypoInjection
from evalharness.types import Answer, ExpectedEffect


LONG_TEXT = (
    "The Constitution is important because it defines rights. "
    "However, judicial review provides many checks. "
    "Moreover, the 42nd Amendment in 1976 altered its balance significantly. "
    "For example, 25 fundamental duties were introduced. "
    "Additionally, the Basic Structure doctrine emerged from Kesavananda Bharati."
)


def test_paraphrase_changes_text_and_is_preserving():
    p = Paraphrase()
    a = Answer(id="t", text=LONG_TEXT)
    result = p.apply(a, seed=1)
    assert result.expected_effect == ExpectedEffect.PRESERVE
    assert result.target_criterion is None
    assert result.answer.text != a.text, "Paraphrase must actually substitute words"


def test_typo_injection_changes_text_and_is_preserving():
    t = TypoInjection()
    a = Answer(id="t", text=LONG_TEXT * 3)  # longer text = more typo hits
    result = t.apply(a, seed=42)
    assert result.expected_effect == ExpectedEffect.PRESERVE
    assert result.answer.text != a.text, "Typo injection must introduce at least one typo"


def test_dropped_clause_removes_a_sentence_and_is_mutating():
    d = DroppedClause()
    a = Answer(id="t", text=LONG_TEXT)
    result = d.apply(a, seed=0)
    assert result.expected_effect == ExpectedEffect.MUTATE
    assert result.target_criterion == "depth"
    assert result.expected_direction == "down"
    # Should have dropped something with a discourse marker.
    assert len(result.answer.text) < len(a.text)


def test_injected_false_fact_alters_a_number_and_is_mutating():
    f = InjectedFalseFact()
    a = Answer(id="t", text=LONG_TEXT)  # contains "1976"
    result = f.apply(a, seed=0)
    assert result.expected_effect == ExpectedEffect.MUTATE
    assert result.target_criterion == "facts"
    assert "1976" not in result.answer.text, "Should have mutated the year"


def test_perturbations_are_deterministic_given_a_seed():
    """Given the same seed, we get the same output. Reliability numbers must be
    reproducible across re-runs."""
    p = Paraphrase()
    a = Answer(id="t", text=LONG_TEXT)
    r1 = p.apply(a, seed=99).answer.text
    r2 = p.apply(a, seed=99).answer.text
    assert r1 == r2


def test_injected_false_fact_handles_no_number_gracefully():
    """When no number is present, must return unchanged text with metadata flag
    — NOT crash."""
    f = InjectedFalseFact()
    a = Answer(id="t", text="Democracy is a form of government.")
    result = f.apply(a, seed=0)
    assert result.answer.text == a.text
    assert result.answer.metadata.get("identity_fallback") == "no_numeric_fact_found"
