"""EvalHarness — measure AI answer-evaluator reliability.

Public API kept intentionally small; the CLI is the primary entry point.
"""

from evalharness.types import (
    Answer,
    CriterionKey,
    CriterionScore,
    EvalResult,
    ExpectedEffect,
    PerturbedAnswer,
    PerturbationResult,
)

__version__ = "0.1.0"

__all__ = [
    "Answer",
    "CriterionKey",
    "CriterionScore",
    "EvalResult",
    "ExpectedEffect",
    "PerturbedAnswer",
    "PerturbationResult",
    "__version__",
]
