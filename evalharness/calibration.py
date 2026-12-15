"""Noise-floor calibration.

Any LLM-backed evaluator is stochastic. Before we can flag a perturbation as
causing "real drift," we need to know how much score variance the evaluator
already produces on IDENTICAL input. That's the noise floor.

Procedure: for each of N held-out reference answers, run the evaluator K times
with no perturbation. Compute the per-criterion standard deviation sigma across
those runs. The invariance tolerance epsilon is set to 3*sigma per criterion —
any within-epsilon drift under semantic-preserving perturbation is indistinguishable
from noise and does NOT count as a bug.

Default: K=5 runs, N=10 reference answers.

Persisted to a Calibration.json (or in-memory Calibration object) — downstream
metrics read epsilon from here, they never hardcode it.
"""
from __future__ import annotations
import contextlib
import errno
import math
import os
import statistics
import tempfile
import warnings
from pathlib import Path
from typing import Iterable

from pydantic import BaseModel, ConfigDict, Field, ValidationError, ValidationInfo, model_validator

from evalharness.experiment import (
    _STORED_LOAD,
    CalibrationIncompatible,
    ExperimentConfig,
    build_experiment_config,
    check_compatibility,
    check_evaluator_name,
    check_stored_name,
    validate_experiment_strict,
    evaluator_name as _evaluator_name,
)
from evalharness.protocols import Evaluator
from evalharness.types import ALL_CRITERIA, Answer, CriterionKey, EvalResult


class Calibration(BaseModel):
    """Per-criterion noise floor derived from repeated evaluations of identical inputs."""

    # Validation errors must not echo the offending input (a stored name or identity may
    # be a credential): they would otherwise quote the start and end of the file's data.
    model_config = ConfigDict(hide_input_in_errors=True)

    evaluator_name: str
    n_reference_answers: int = Field(ge=1)
    k_runs_per_answer: int = Field(ge=2)
    sigma_per_criterion: dict[str, float]
    epsilon_per_criterion: dict[str, float] = Field(
        description="3-sigma tolerance derived from sigma_per_criterion.",
    )
    # What this noise floor was measured on. None marks a legacy file (written before
    # experiment metadata existed); it loads, but can never be verified as compatible.
    experiment: ExperimentConfig | None = None

    @model_validator(mode="after")
    def _check_consistency(self, info: ValidationInfo) -> "Calibration":
        if info.context is _STORED_LOAD:
            check_stored_name(self.evaluator_name)  # an earlier file: structure only
        else:
            check_evaluator_name(self.evaluator_name)
        for label, values in (
            ("sigma_per_criterion", self.sigma_per_criterion),
            ("epsilon_per_criterion", self.epsilon_per_criterion),
        ):
            if set(values) != set(ALL_CRITERIA):
                raise ValueError(
                    f"{label} must have exactly the criteria {list(ALL_CRITERIA)}, "
                    f"got {sorted(values)}."
                )
            for c, v in values.items():
                if not math.isfinite(v) or v < 0:
                    raise ValueError(f"{label}['{c}'] must be finite and >= 0, got {v}.")
        for c in ALL_CRITERIA:
            if not math.isclose(
                self.epsilon_per_criterion[c],
                3.0 * self.sigma_per_criterion[c],
                rel_tol=1e-9,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    f"epsilon_per_criterion['{c}']={self.epsilon_per_criterion[c]} "
                    f"is not 3 x sigma ({3.0 * self.sigma_per_criterion[c]})."
                )
        exp = self.experiment
        if exp is not None:
            for field, outer, inner in (
                ("evaluator_name", self.evaluator_name, exp.evaluator_name),
                ("n_reference_answers", self.n_reference_answers, exp.n_reference_answers),
                ("k_runs_per_answer", self.k_runs_per_answer, exp.k_runs_per_answer),
            ):
                if outer != inner:
                    # Names are arbitrary text from the file: say which field, not what.
                    shown = f" ({outer!r} vs {inner!r})" if isinstance(outer, int) else ""
                    raise ValueError(f"{field} disagrees with experiment.{field}{shown}.")
        if all(e == 0 for e in self.epsilon_per_criterion.values()):
            warnings.warn(
                "All calibration epsilon values are 0: the evaluator returned identical "
                "scores on every repeated run (deterministic or cached?). Any score "
                "change under a meaning-preserving perturbation will count as a "
                "violation, so the invariance rate is not meaningful.",
                UserWarning,
                stacklevel=2,
            )
        return self

    def epsilon(self, criterion: CriterionKey) -> float:
        return self.epsilon_per_criterion[criterion]

    def ensure_compatible(
        self, requested: ExperimentConfig, *, compare_seed: bool = False
    ) -> None:
        """Raise CalibrationIncompatible listing every mismatch with ``requested``.

        Pure metadata comparison: no evaluator is called.
        """
        mismatches = check_compatibility(self.experiment, requested, compare_seed=compare_seed)
        if mismatches:
            raise CalibrationIncompatible(mismatches)

    def save(self, path: Path, *, overwrite: bool = False) -> None:
        """Write the calibration to ``path``. The destination is never half-written.

        The content is written and fsynced to a temp file in the same directory, then
        published:
          overwrite=False (default): with a hard link (os.link), which fails if anything
            exists at ``path`` - even a file another process created a moment ago. An
            existing file is therefore never replaced; FileExistsError is raised. There
            is no weaker alternative: on a filesystem without hard-link support this
            raises OSError and saves nothing.
          overwrite=True: os.replace, atomic, keeping an existing file's mode. This is
            the only path that replaces anything, and it does not need hard links.
        On any failure the temp file is removed and an existing ``path`` is unchanged.

        Saving is a write, so the evaluator name and identity must pass the strict rules
        (see ``evalharness.experiment``) even if this object was loaded from an earlier
        file that only met the structural ones; nothing is written otherwise.
        """
        check_evaluator_name(self.evaluator_name)
        if self.experiment is not None:
            validate_experiment_strict(self.experiment)
        path = Path(path)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp:
                tmp.write(self.model_dump_json(indent=2))
                tmp.flush()
                os.fsync(tmp.fileno())
            os.chmod(tmp_name, _destination_mode(path) if overwrite else 0o644)  # mkstemp makes 0600
            if overwrite:
                os.replace(tmp_name, path)
            else:
                _create_exclusive(tmp_name, path)
            _fsync_directory(path.parent)
        finally:
            with contextlib.suppress(OSError):  # gone after os.replace; leftover after link/failure
                os.unlink(tmp_name)

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        try:
            # Context: an earlier file only has to meet the structural rules (see
            # evalharness.experiment); anything newly built or written is strict.
            return cls.model_validate_json(
                path.read_text(encoding="utf-8"), context=_STORED_LOAD
            )
        except ValidationError as exc:
            raise ValueError(f"Invalid calibration file '{path}': {exc}") from exc


def _destination_mode(path: Path) -> int:
    """Mode for a replaced file: the existing file's, else a normal 0644."""
    try:
        return path.stat().st_mode & 0o777
    except FileNotFoundError:
        return 0o644


# os.link errors that mean "this filesystem cannot make hard links" (used only to
# word the error message; every failure is treated the same way: nothing is saved).
_HARD_LINKS_UNSUPPORTED = {
    code for code in (
        errno.EPERM, errno.ENOTSUP, getattr(errno, "EOPNOTSUPP", None), errno.ENOSYS
    ) if code is not None
}


def _create_exclusive(tmp_name: str, dest: Path, what: str = "calibration") -> None:
    """Publish a finished temp file at ``dest`` only if nothing exists there.

    os.link is atomic and fails if ``dest`` exists, so a file created concurrently by
    another process is never replaced and ``dest`` never appears half-written. There is
    deliberately no fallback: if hard-link publication fails for any other reason the
    error is raised and nothing is saved. ``what`` names the file in messages.
    """
    try:
        os.link(tmp_name, dest)
    except FileExistsError:
        raise FileExistsError(f"'{dest}' already exists and was not modified.") from None
    except (OSError, NotImplementedError) as exc:
        code = getattr(exc, "errno", None)
        detail = getattr(exc, "strerror", None) or str(exc) or type(exc).__name__
        message = f"Could not save the {what} to '{dest}': publishing it with a hard link failed ({detail}). Nothing was saved."
        if isinstance(exc, NotImplementedError) or code in _HARD_LINKS_UNSUPPORTED:
            message += (
                " This filesystem may not support hard links (some network shares and "
                f"FAT/exFAT volumes do not). {what.capitalize()} files are never saved without "
                "them, because a concurrent save could then overwrite another. "
                "Choose a location on a filesystem that supports hard links."
            )
        # OSError(errno, msg) keeps the specific subclass (PermissionError, ...).
        raise OSError(code if code is not None else errno.ENOTSUP, message) from exc


def _fsync_directory(directory: Path) -> None:
    """Best-effort: make the new directory entry durable. Unsupported on Windows and
    some filesystems; the file itself is already fsynced, so failure is ignored."""
    if os.name == "nt":
        return
    with contextlib.suppress(OSError):
        dir_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)


class EvaluatorFailed(RuntimeError):
    """The evaluator raised. The message embeds the evaluator's own exception text, which
    can hold model output or credentials: show the stage, category and type, not this."""


class InvalidEvaluatorOutput(ValueError):
    """The evaluator returned something that fails validation. The message can quote
    what it returned (model output): do not show it to users."""


def evaluate_checked(evaluator: Evaluator, answer: Answer, context: str = "") -> EvalResult:
    """Run the evaluator once and validate its output.

    The single boundary for evaluator output, used by calibrate() and cli.run().
    Raises ValueError for malformed output (wrong type, answer_id mismatch,
    unexpected/duplicate/missing criteria, non-finite or out-of-range scores) and
    RuntimeError if the evaluator itself raises. Every message names the evaluator,
    the answer id and `context` (e.g. "run 2 of 5") so a failure can be located.
    """
    name = _evaluator_name(evaluator)
    where = f"for answer '{answer.id}'" + (f", {context}" if context else "")

    def bad(label: str, detail: str) -> ValueError:
        return InvalidEvaluatorOutput(f"{label} from evaluator '{name}' {where}: {detail}")

    try:
        result = evaluator.evaluate(answer)
    except Exception as exc:
        raise EvaluatorFailed(
            f"Evaluator '{name}' failed {where}: {type(exc).__name__}: {exc}"
        ) from exc

    if not isinstance(result, EvalResult):
        raise bad("Invalid return type", f"expected EvalResult, got {type(result).__name__}")
    if result.answer_id != answer.id:
        raise bad("Mismatched answer_id", f"expected '{answer.id}', got '{result.answer_id}'")

    seen: set[str] = set()
    for cs in result.scores:
        criterion = cs.criterion
        if criterion not in ALL_CRITERIA:
            raise bad("Unexpected criterion", repr(criterion))
        if criterion in seen:
            raise bad("Duplicate criterion", repr(criterion))
        seen.add(criterion)
        score = cs.score
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise bad("Invalid score", f"{criterion}={score!r} is not a number")
        if not math.isfinite(score):
            raise bad("Non-finite score", f"{criterion}={score}")
        if not 0.0 <= score <= 10.0:
            raise bad("Out-of-range score", f"{criterion}={score} (must be within 0-10)")

    missing = [c for c in ALL_CRITERIA if c not in seen]
    if missing:
        raise bad("Missing criteria", str(missing))
    return result


def calibrate(
    evaluator: Evaluator,
    reference_answers: Iterable[Answer],
    k_runs: int = 5,
    seed: int | None = None,
) -> Calibration:
    """Measure evaluator noise using repeated evaluations of identical answers.

    ``seed`` is the base seed the caller used to seed the evaluator; it is only
    recorded in the calibration's experiment metadata (see ExperimentConfig.seed).
    """
    if isinstance(k_runs, bool) or not isinstance(k_runs, int) or k_runs < 2:
        raise ValueError("k_runs must be an integer greater than or equal to 2.")

    name = _evaluator_name(evaluator)

    reference_list = list(reference_answers)
    if not reference_list:
        raise ValueError("Need at least one reference answer to calibrate.")

    ids = [a.id for a in reference_list]
    duplicate_ids = sorted({i for i in ids if ids.count(i) > 1})
    if duplicate_ids:
        raise ValueError(f"Duplicate reference answer ids: {duplicate_ids}")

    # Built before any evaluator call so a bad identity fails fast.
    experiment = build_experiment_config(evaluator, reference_list, k_runs, seed)

    per_answer_sigmas: dict[CriterionKey, list[float]] = {c: [] for c in ALL_CRITERIA}

    for answer in reference_list:
        per_criterion_runs: dict[CriterionKey, list[float]] = {c: [] for c in ALL_CRITERIA}
        for run_number in range(k_runs):
            result = evaluate_checked(
                evaluator, answer, context=f"run {run_number + 1} of {k_runs}"
            )
            for cs in result.scores:
                per_criterion_runs[cs.criterion].append(cs.score)

        # Calculate standard deviation separately for each answer.
        for criterion in ALL_CRITERIA:
            runs = per_criterion_runs[criterion]
            per_answer_sigmas[criterion].append(statistics.stdev(runs))

    # Average the per-answer standard deviations.
    sigma_per_criterion = {
        c: statistics.mean(per_answer_sigmas[c])
        for c in ALL_CRITERIA
    }

    # Three-sigma tolerance.
    epsilon_per_criterion = {
        c: 3.0 * sigma_per_criterion[c]
        for c in ALL_CRITERIA
    }

    return Calibration(
        evaluator_name=name,
        n_reference_answers=len(reference_list),
        k_runs_per_answer=k_runs,
        sigma_per_criterion=sigma_per_criterion,
        epsilon_per_criterion=epsilon_per_criterion,
        experiment=experiment,
    )
