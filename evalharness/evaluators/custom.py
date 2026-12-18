"""Load a developer-supplied evaluator (``--evaluator module:ClassName``) and isolate it.

Loading imports the module and builds the class IN THIS PROCESS. The code is trusted: it
runs with your permissions, your environment variables and your network. Nothing here is a
sandbox. What this module does provide is an input boundary: the evaluator is shown an
``EvalInput`` and nothing from the harness's own records (see ``IsolatedEvaluator``).
"""
from __future__ import annotations

import importlib
import itertools
import re
import sys
from pathlib import Path

from evalharness.experiment import evaluator_identity, evaluator_name
from evalharness.types import Answer, EvalInput, EvalResult

_SPEC = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*):([A-Za-z_][A-Za-z0-9_]*)$")
_DOTTED = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")


class EvaluatorLoadError(ValueError):
    """The ``module:Class`` could not be turned into a usable evaluator.

    Messages name the spec and the exception *type* only: an evaluator's import or
    constructor can raise text that contains credentials, so it is never repeated.
    """


# One counter for the whole process, so an id is never reused, not even by the separate
# evaluator instances the calibration and the run phases use.
_CALL_IDS = itertools.count(1)


class IsolatedEvaluator:
    """Presents every answer to a custom evaluator as an ``EvalInput``.

    For each call it builds a fresh ``EvalInput`` from the answer text and the dataset's
    own question and reference answer, with an opaque one-use id. It drops the dataset id,
    the variant id (which ends in the perturbation name) and all metadata. Originals,
    calibration repeats and variants all go through this one path, so they look the same.
    The result's ``answer_id`` is mapped back to the real id afterwards.
    """

    def __init__(self, inner) -> None:
        self._inner = inner

    @property
    def name(self) -> str:
        return self._inner.name

    def evaluate(self, answer: Answer) -> EvalResult:
        opaque = f"item-{next(_CALL_IDS):06d}"
        item = EvalInput(
            id=opaque,
            answer=answer.text,
            question=answer.question,
            reference_answer=answer.reference_answer,
        )
        result = self._inner.evaluate(item)
        if isinstance(result, EvalResult) and result.answer_id == opaque:
            return result.model_copy(update={"answer_id": answer.id})
        return result  # wrong type or wrong id: evaluate_checked rejects it

    def __getattr__(self, attr: str):
        # Reached only for attributes not defined above: identity, seedable,
        # makes_external_calls, estimate_cost, ...
        return getattr(self._inner, attr)


def load_evaluator(spec: str, seed: int | None = None) -> IsolatedEvaluator:
    """Import ``module:ClassName``, construct it, check its interface, and isolate it.

    The current directory is put on ``sys.path`` first, so ``my_evaluator:MyEvaluator``
    finds ``./my_evaluator.py``. The class is built with no arguments, or with ``seed=``
    when it declares ``seedable = True``.
    """
    match = _SPEC.fullmatch(spec)
    if match is None:
        raise EvaluatorLoadError(
            f"Invalid evaluator '{_shown(spec)}'. Use 'fixture' or 'module:ClassName', "
            "for example 'my_evaluator:MyEvaluator'."
        )
    module_name, class_name = match.groups()

    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        missing = exc.name if exc.name and _DOTTED.fullmatch(exc.name) else None
        if missing in (module_name, module_name.split(".")[0]):
            raise EvaluatorLoadError(
                f"Module '{module_name}' was not found. Run from the directory that contains "
                f"{module_name.replace('.', '/')}.py, or install the package."
            ) from None
        raise EvaluatorLoadError(
            f"Importing '{module_name}' failed: it needs the module '{missing or '?'}', "
            "which is not installed."
        ) from None
    except Exception as exc:
        raise EvaluatorLoadError(
            f"Importing '{module_name}' raised {type(exc).__name__}. Fix the module (its "
            "message is withheld because it may contain credentials)."
        ) from None

    cls = getattr(module, class_name, None)
    if cls is None:
        raise EvaluatorLoadError(f"Module '{module_name}' has no attribute '{class_name}'.")
    if not isinstance(cls, type):
        raise EvaluatorLoadError(f"'{module_name}:{class_name}' is not a class.")

    try:
        instance = cls(seed=seed) if getattr(cls, "seedable", False) is True else cls()
    except Exception as exc:
        raise EvaluatorLoadError(
            f"Constructing '{module_name}:{class_name}' raised {type(exc).__name__}. The "
            "class must be constructible with no arguments (or with seed= if it sets "
            "seedable = True); its message is withheld because it may contain credentials."
        ) from None

    if not callable(getattr(instance, "evaluate", None)):
        raise EvaluatorLoadError(
            f"'{module_name}:{class_name}' has no evaluate(self, item) method."
        )
    try:
        evaluator_name(instance)
        evaluator_identity(instance)
    except ValueError as exc:
        raise EvaluatorLoadError(f"'{module_name}:{class_name}': {exc}") from None
    return IsolatedEvaluator(instance)


def _shown(text: str) -> str:
    return "".join(ch if ch.isprintable() else "?" for ch in text)[:80]
