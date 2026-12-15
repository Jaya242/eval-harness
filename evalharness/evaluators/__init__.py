"""Evaluators = the object under test. The harness measures THEM, not the answers.

One is bundled:
  - FixtureEvaluator: deterministic, canned scores with controlled noise. Powers
    demo mode (no API key required). Also imperfect on purpose — the fixtures
    contain a semantic-preserving perturbation the fixture evaluator "fails" on,
    so demo mode produces a realistic-shaped report instead of trivially-perfect
    numbers.

Any other evaluator is an object that satisfies the ``Evaluator`` protocol
(``evalharness.protocols``): a ``name`` and ``evaluate(answer) -> EvalResult``. It may
also expose an ``identity`` mapping (what a calibration depends on) and
``seedable = True``. To make one selectable with ``--evaluator NAME``, import it and add
a branch to ``get_evaluator`` below; there is no automatic discovery.
"""

from __future__ import annotations

from evalharness.evaluators.fixture import FixtureEvaluator

__all__ = ["FixtureEvaluator"]


def get_evaluator(name: str, seed: int | None = None):
    """Build an evaluator by name. ``seed`` fixes the fixture's noise; an evaluator
    that cannot be seeded (it sets ``seedable`` to anything but True) ignores it."""
    if name in ("fixture", "demo"):
        return FixtureEvaluator(seed=seed)
    raise KeyError(f"Unknown evaluator: {name}. Registered: 'fixture' (demo).")
