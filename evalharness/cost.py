"""What a run will ask of the evaluator, and what the evaluator says that will cost.

EvalGuard counts calls from the real run plan. It never invents a price: a cost appears
only if the evaluator reports one (``estimate_cost``), and a run whose cost is unknown is
shown as unknown, never as free. The only evaluator known to be free is one that declares
``makes_external_calls = False``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from evalharness.metrics import noop_reason
from evalharness.types import Answer, CostEstimate
from evalharness.variants import build_variant


@dataclass(frozen=True)
class CallPlan:
    """Evaluator calls a run will start. There are no retries: a failed call is not repeated."""

    calibration: int  # 0 when a compatible calibration file is reused
    reference_scoring: int
    variant_scoring: int
    no_op_variants: int  # variants identical to their original: recorded, never scored
    unplannable_variants: int  # perturbation raised while planning; the run will report it

    @property
    def total(self) -> int:
        return self.calibration + self.reference_scoring + self.variant_scoring


def plan_calls(
    references: Sequence[Answer],
    perturbations: Sequence,
    *,
    calibration_runs: int | None,
    seed: int,
) -> CallPlan:
    """Count calls exactly as the run will make them.

    Perturbations are local and deterministic for a seed, so the variants are built here
    the same way the run builds them and no-ops (which are never scored) are excluded.
    ``calibration_runs`` is K when a calibration will be computed, or None when reused.
    """
    scored = no_ops = unplannable = 0
    for answer in references:
        for pert in perturbations:
            try:
                variant = build_variant(answer, pert, seed)
                is_noop = noop_reason(answer, variant) is not None
            except Exception:
                unplannable += 1
                continue
            if is_noop:
                no_ops += 1
            else:
                scored += 1
    return CallPlan(
        calibration=0 if calibration_runs is None else len(references) * calibration_runs,
        reference_scoring=len(references),
        variant_scoring=scored,
        no_op_variants=no_ops,
        unplannable_variants=unplannable,
    )


def requires_approval(evaluator) -> bool:
    """True unless the evaluator states it never reaches an external service."""
    return getattr(evaluator, "makes_external_calls", True) is not False


def estimate_cost(evaluator, n_calls: int) -> CostEstimate | None:
    """The evaluator's own estimate for ``n_calls`` calls, or None if it gives none.

    A broken ``estimate_cost`` is a configuration error, reported by type only.
    """
    method = getattr(evaluator, "estimate_cost", None)
    if not callable(method):
        return None
    try:
        estimate = method(n_calls)
    except Exception as exc:
        raise ValueError(
            f"The evaluator's estimate_cost raised {type(exc).__name__}; nothing was run. "
            "Fix it, or remove the method to run with an unknown cost."
        ) from None
    if estimate is None:
        return None
    if not isinstance(estimate, CostEstimate):
        raise ValueError(
            "The evaluator's estimate_cost must return an evalharness.types.CostEstimate "
            "or None; nothing was run."
        )
    return estimate
