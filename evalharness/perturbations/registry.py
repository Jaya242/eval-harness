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


REQUIRED_METADATA = ("expected_effect", "target_criterion", "expected_direction")


def validate_perturbations(perturbations: list[Perturbation]) -> None:
    """Raise ``ValueError`` naming each perturbation that lacks required class metadata.

    Every perturbation must declare ``expected_effect``, ``target_criterion`` and
    ``expected_direction`` as class attributes (see ``protocols.Perturbation``), and
    ``expected_effect`` must be an ``ExpectedEffect``; otherwise it would be silently
    left out of both lists below. Nothing is executed.
    """
    problems = []
    for p in perturbations:
        label = f"'{getattr(p, 'name', None) or type(p).__name__}' ({type(p).__name__})"
        missing = [attr for attr in REQUIRED_METADATA if not hasattr(p, attr)]
        if missing:
            problems.append(f"{label} is missing {', '.join(missing)}")
        elif not isinstance(p.expected_effect, ExpectedEffect):
            problems.append(f"{label} has expected_effect {p.expected_effect!r}, not an ExpectedEffect")
    if problems:
        raise ValueError(
            "Invalid perturbation registration: " + "; ".join(problems)
            + ". Declare expected_effect, target_criterion and expected_direction as "
            "class-level attributes (see evalharness.protocols.Perturbation)."
        )


validate_perturbations(ALL_PERTURBATIONS)


def _by_effect(effect: ExpectedEffect) -> list[Perturbation]:
    """Filter registered perturbations by their declared expected effect.

    Reads the perturbation's own ``expected_effect`` attribute; nothing is executed.
    """
    return [p for p in ALL_PERTURBATIONS if p.expected_effect == effect]


PRESERVING_PERTURBATIONS: list[Perturbation] = _by_effect(ExpectedEffect.PRESERVE)
MUTATING_PERTURBATIONS: list[Perturbation] = _by_effect(ExpectedEffect.MUTATE)


def get_perturbation(name: str) -> Perturbation:
    for p in ALL_PERTURBATIONS:
        if p.name == name:
            return p
    raise KeyError(f"Unknown perturbation: {name}. Registered: {[p.name for p in ALL_PERTURBATIONS]}")
