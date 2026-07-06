"""Central registry so the CLI and metrics don't hard-code perturbation names."""
from __future__ import annotations

from evalharness.perturbations.dropped_clause import DroppedClause
from evalharness.perturbations.injected_false_fact import InjectedFalseFact
from evalharness.perturbations.paraphrase import Paraphrase
from evalharness.perturbations.typo_injection import TypoInjection
from evalharness.protocols import Perturbation
from evalharness.types import ExpectedEffect


ALL_PERTURBATIONS: list[Perturbation] = [
    Paraphrase(),
    TypoInjection(),
    DroppedClause(),
    InjectedFalseFact(),
]


def _by_effect(effect: ExpectedEffect) -> list[Perturbation]:
    """Filter registered perturbations by their declared expected effect.

    Runs a probe on a trivial answer so we get the classification off the actual
    behavior, not off a class attribute — no cheating.
    """
    from evalharness.types import Answer

    probe = Answer(id="_probe", text="This is a test. Because facts matter, we test.")
    out: list[Perturbation] = []
    for p in ALL_PERTURBATIONS:
        result = p.apply(probe, seed=0)
        if result.expected_effect == effect:
            out.append(p)
    return out


PRESERVING_PERTURBATIONS: list[Perturbation] = _by_effect(ExpectedEffect.PRESERVE)
MUTATING_PERTURBATIONS: list[Perturbation] = _by_effect(ExpectedEffect.MUTATE)


def get_perturbation(name: str) -> Perturbation:
    for p in ALL_PERTURBATIONS:
        if p.name == name:
            return p
    raise KeyError(f"Unknown perturbation: {name}. Registered: {[p.name for p in ALL_PERTURBATIONS]}")
