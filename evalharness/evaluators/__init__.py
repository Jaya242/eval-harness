"""Evaluators = the object under test. The harness measures THEM, not the answers.

Two shipped:
  - FixtureEvaluator: deterministic, canned scores with controlled noise. Powers
    demo mode (no API key required). Also imperfect on purpose — the fixtures
    contain a semantic-preserving perturbation the fixture evaluator "fails" on,
    so demo mode produces a realistic-shaped report instead of trivially-perfect
    numbers.
  - SuperKalamEvaluator: adapter for a real Claude API call, gated on
    ANTHROPIC_API_KEY. In a production submission this would be replaced with a
    real API adapter for the SuperKalam Mains-evaluation endpoint.
"""

from __future__ import annotations

from evalharness.evaluators.fixture import FixtureEvaluator
from evalharness.evaluators.superkalam import SuperKalamEvaluator

__all__ = ["FixtureEvaluator", "SuperKalamEvaluator"]


def get_evaluator(name: str, seed: int | None = None):
    """Build an evaluator by name. ``seed`` fixes the fixture's noise; the live
    evaluator calls a remote model and cannot be seeded, so it ignores it."""
    if name in ("fixture", "demo"):
        return FixtureEvaluator(seed=seed)
    if name == "superkalam":
        return SuperKalamEvaluator()
    raise KeyError(
        f"Unknown evaluator: {name}. Registered: 'fixture' (demo), 'superkalam' (live)."
    )
