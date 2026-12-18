"""Plug-in interfaces. Perturbations, Evaluators, and Rubrics are all extensions.

Adding a new perturbation type, evaluator model, or rubric = one module file + one
line in the registry. No core code change.
"""
from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

from evalharness.types import (
    Answer,
    CriterionKey,
    EvalInput,
    EvalResult,
    ExpectedEffect,
    PerturbedAnswer,
)


@runtime_checkable
class Perturbation(Protocol):
    """Turns one reference answer into one perturbed variant.

    Implementations declare their expected effect (PRESERVE or MUTATE) via the
    PerturbedAnswer they return. Deterministic perturbations should honor the seed;
    LLM-backed perturbations may not be deterministic and that's fine — they are
    still tagged with expected effect.
    """

    name: str
    # Declared on the class so they can be read without calling ``apply``; every
    # PerturbedAnswer a perturbation returns must carry the same three values.
    expected_effect: ExpectedEffect
    target_criterion: CriterionKey | None
    expected_direction: Literal["down", "up"] | None

    def apply(self, answer: Answer, seed: int = 0) -> PerturbedAnswer: ...


@runtime_checkable
class Evaluator(Protocol):
    """Scores an answer against the 4-criterion rubric. This is the object under test.

    Required: ``name`` and ``evaluate(item) -> EvalResult`` (see ``EvalInput``).
    Optional attributes the harness reads when present:

    * ``identity``: ``dict[str, str]`` of what a calibration depends on (model id, prompt
      version, ...). Calibrations are reused only when it matches.
    * ``seedable``: ``True`` if the constructor accepts ``seed=`` and scores are a pure
      function of it. Leave unset for remote models.
    * ``makes_external_calls``: ``False`` only if ``evaluate`` never reaches a paid or
      remote service. Anything else is treated as billable and needs cost approval.
    * ``estimate_cost(n_calls) -> CostEstimate | None``: your estimate of the cost of
      ``n_calls`` calls, shown before the run. Return ``None`` if you cannot say.

    The built-in fixture evaluator is a local, deterministic exception: it receives the
    internal ``Answer`` (it reads only ``id`` and ``text``). Evaluators loaded with
    ``--evaluator module:Class`` always receive an ``EvalInput``.
    """

    name: str

    def evaluate(self, item: EvalInput) -> EvalResult: ...

    # Documented for readers of the protocol; not enforced by isinstance().
    # def estimate_cost(self, n_calls: int) -> CostEstimate | None: ...
