"""Evaluators = the object under test. The harness measures THEM, not the answers.

One is bundled:
  - FixtureEvaluator: deterministic, canned scores with controlled noise. Powers
    demo mode (no API key required). Also imperfect on purpose — the fixtures
    contain a semantic-preserving perturbation the fixture evaluator "fails" on,
    so demo mode produces a realistic-shaped report instead of trivially-perfect
    numbers.

Any other evaluator is a class that satisfies the ``Evaluator`` protocol
(``evalharness.protocols``): a ``name`` and ``evaluate(item: EvalInput) -> EvalResult``.
Select it with ``--evaluator module:ClassName``; see ``evalharness.evaluators.custom``.
No change to this package is needed.
"""

from __future__ import annotations

from evalharness.evaluators.fixture import FixtureEvaluator

__all__ = ["FixtureEvaluator"]


def get_evaluator(name: str, seed: int | None = None):
    """Build an evaluator: ``fixture``, or ``module:ClassName`` for your own class.

    ``seed`` fixes the fixture's noise and is passed to a custom class only if it sets
    ``seedable = True``; any other evaluator ignores it."""
    if name in ("fixture", "demo"):
        return FixtureEvaluator(seed=seed)
    if ":" in name:
        from evalharness.evaluators.custom import load_evaluator

        return load_evaluator(name, seed=seed)
    raise KeyError(f"Unknown evaluator: {name}. Use 'fixture' or 'module:ClassName'.")
