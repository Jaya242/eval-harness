"""Build one perturbed variant of a dataset answer, keeping its grading context."""
from __future__ import annotations

from evalharness.experiment import derive_seed
from evalharness.protocols import Perturbation
from evalharness.types import Answer, PerturbedAnswer


def build_variant(answer: Answer, perturbation: Perturbation, seed: int) -> PerturbedAnswer:
    """Apply ``perturbation`` to ``answer``'s text, deterministically for ``seed``.

    Perturbations rewrite the answer text only. The question and the reference answer are
    the task, not the answer, so they are copied from the original unchanged: a variant is
    graded against exactly the context its original was.
    """
    perturbed = perturbation.apply(
        answer, seed=derive_seed(seed, "perturbation", answer.id, perturbation.name)
    )
    carried = perturbed.answer.model_copy(
        update={"question": answer.question, "reference_answer": answer.reference_answer}
    )
    return perturbed.model_copy(update={"answer": carried})
