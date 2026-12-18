"""Structured results of one ``run``: the single source of truth for a run.

``RunResults`` is a versioned, machine-readable record of an experiment. Reports,
agent summaries and comparisons are meant to read it rather than recompute anything.
It is a different artifact from the calibration file: it holds what was *measured in
this run*, and only a reference to (plus the noise floor taken from) the calibration.

This module only builds and validates the record in memory (``build_results``). It
does not touch the filesystem; ``evalharness.results_io`` writes it, and ``cli.run`` is
the only caller.

Conventions
-----------
* **One authority per fact.** ``experiment`` is the run's ``ExperimentConfig`` (evaluator
  identity, K, N, dataset fingerprint, criteria). ``calibration`` carries only a
  reference to the calibration, its seed and the sigma/epsilon actually applied.
* **No free text.** Answer and variant texts are never stored, nor per-answer text
  hashes, file paths or environment values. Every string in the file is either an
  identifier the user chose (reference ids), a name the code defines (perturbations,
  criteria, error types), a value from a fixed vocabulary (statuses, error categories
  and their descriptions, skip reasons), or a hash. In particular **exception messages
  are never stored**: an evaluator's message can echo answer text, model output,
  credentials or paths, and no filter can promise to catch all of that. A failure is
  recorded as its stage, its category, the exception *type*, the ids involved and a
  fixed description of the category.

  Two limits remain by design: reference ids come from the dataset (file stems, for
  ``--answers``) and appear in the file; and a perturbation's metadata is copied only
  through an allowlist (``allowlisted_details``), validated again on load.
* **Valid JSON only.** NaN and infinity are rejected by the models and by the writer.
  A value that is undefined is ``null``:

  - ``invariance.rate``: null when there are no scored PRESERVE variants.
  - ``regression.defined``: false when there are no scored MUTATE variants; its
    ``achieved_*``, ``precision`` and ``threshold`` are then null.
  - ``regression.threshold``: null when nothing could be flagged.
  - ``items[].outcome.flagged``: null when ``regression.defined`` is false.
  - per-perturbation ``invariance``/``flag_rate``/``drift``: null when it has no scored
    variants (and always on a failed run, where ``metrics`` is null too).
* **Numbers.** Deltas, drift and regression signals are rounded to 9 decimals (the same
  precision the metrics compare at), so float noise such as ``-1.5999999999999996``
  never reaches the file. Rates are plain ``count / total``.
* **Seeds.** Derived 64-bit perturbation seeds (``items[].details.seed``) are written as
  decimal *strings*: a JSON number above 2**53 is silently rounded by JavaScript, which
  the HTML report will use. The base seed (``experiment.seed``, ``run.seed.value``) stays
  a JSON number; ``new_seed()`` draws below 2**32, but an explicit ``--seed`` above 2**53
  would be written as a number and is not protected.
* **Ordering.** ``references`` follow dataset order, ``perturbations`` registry order,
  ``items`` reference order x registry order, criteria ``ALL_CRITERIA`` order.

Determinism
-----------
Everything except ``execution`` (and ``content_sha256``, which is derived) is a pure
function of the inputs, the seed, and the harness and Python versions recorded in
``experiment``. ``execution`` holds the volatile facts: the timestamp, the duration,
whether the calibration was computed or loaded, and evaluator call counts.

``content_sha256``
------------------
SHA-256 (hex) of the UTF-8 bytes of ``json.dumps(payload, sort_keys=True,
ensure_ascii=True, separators=(",", ":"), allow_nan=False)``, where ``payload`` is the
JSON form of the record minus: the ``execution`` and ``content_sha256`` keys, and
``experiment.harness_version`` and ``experiment.python_version``. The hash identifies
the *experiment and its results*, not the environment that produced them, so the same
experiment gives the same hash under another Python or harness patch version (the two
versions stay in the file as provenance). ``calibration.sha256`` follows the same rule.

It is a checksum against accidental change, not protection against tampering (anyone
can recompute it). ``verify_content_sha256`` recomputes it over the fields this version
knows, so it is meaningful for files written under the same ``schema_version`` and
canonicalization rules. A file from a newer writer that added fields still loads, but
its checksum covers those fields, so verification reports False. Loading never verifies.

Versioning
----------
``schema_version`` is bumped only for breaking changes. Additive changes keep it, and
unknown fields are ignored on load; a new value for an enumerated field (a status, an
error category) is not additive. A newer ``schema_version`` is refused, and ``kind`` must
be present and equal to ``RESULTS_KIND``.

Failed runs
-----------
``status == "failed"``: ``errors`` is non-empty, ``metrics`` is null, and ``references``
and ``items`` hold what completed (plus the failing record). Work that was never
attempted is counted in ``summary.not_attempted`` rather than listed. Each ``errors``
entry corresponds to exactly one failed reference or item, and vice versa.

Mutability
----------
The models are frozen, which stops attribute assignment but is *shallow*: the dicts and
lists inside a record can still be changed in place, and ``model_copy(update=...)``
skips validation. Treat a record as read-only. Two things catch such edits:

* ``verify_content_sha256`` reports a stale checksum (loading never verifies).
* ``to_json`` - the one way to produce the file text - validates the *current* object
  strictly again and checks that ``content_sha256`` still matches its content. An
  object that is invalid, or whose checksum is stale, raises ``ValueError`` and
  produces no output. Pydantic's own ``model_dump`` / ``model_dump_json`` do not do
  this; write results only through ``to_json``.

That check has one deliberate consequence: a file written by a newer harness, whose
unknown fields were dropped on load, can be loaded and inspected but never
re-serialised, because its checksum covers fields this version does not know. It must
be rewritten by the version that produced it, or rebuilt with ``build_results``.

Strings are labels, not a secrets store
---------------------------------------
Nothing in a results file is meant to hold a secret, a path, an endpoint or personal
data. Free-form text is limited to caller-chosen ids (reference ids, the rubric name
and descriptions) and to the evaluator name and identity, which follow the label rules
in ``evalharness.experiment``; those rules are shape checks and heuristics, not a
guarantee (see there for what they cannot catch). ``harness_version`` and
``python_version`` must be version labels, ``execution.evaluator_calls`` keys come from
the fixed set ``EVALUATOR_CALL_KINDS``, and exception text is never stored. Validation
errors do not quote the rejected input.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime
from typing import Annotated, Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evalharness.calibration import Calibration
from evalharness.experiment import ExperimentConfig, sha256_json, validate_experiment_strict
from evalharness.metrics import (
    TARGET_RECALL,
    InvarianceOutcome,
    RegressionOutcome,
    SkippedVariant,
    invariance_rate,
    per_criterion_drift,
    regression_signal,
)
from evalharness.protocols import Perturbation
from evalharness.rubrics import FOUR_CRITERIA_RUBRIC
from evalharness.types import (
    ALL_CRITERIA,
    Answer,
    EvalResult,
    ExpectedEffect,
    PerturbationResult,
)

RESULTS_KIND = "evalharness.run_results"
RESULTS_SCHEMA_VERSION = 1

_DECIMALS = 9  # matches metrics._SIGNAL_DECIMALS
_SHA256 = r"^[0-9a-f]{64}$"
_TOLERANCE = 1e-8  # for cross-field comparisons of rounded floats
_PROVENANCE_FIELDS = ("harness_version", "python_version")  # in experiment; not hashed

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
Score = Annotated[float, Field(ge=0.0, le=10.0, allow_inf_nan=False)]
NonNegInt = Annotated[int, Field(ge=0)]
Effect = Literal["preserve", "mutate"]
Direction = Literal["down", "up"]
ItemStatus = Literal["scored", "skipped", "error"]
WarningCode = Literal[
    "target_recall_unachieved",
    "no_preserving_variants",
    "no_mutating_variants",
    "all_epsilon_zero",
]


class _Model(BaseModel):
    # strict: no silent coercion ("7" or true must not load as a number).
    # extra="ignore": additive schema evolution; unknown fields are dropped on load.
    # frozen is shallow (see "Mutability" in the module docstring).
    # hide_input_in_errors: a validation error must not quote the start and end of the
    # record it rejected (identity text, ids, ...).
    model_config = ConfigDict(strict=True, extra="ignore", frozen=True, hide_input_in_errors=True)


# --- Privacy: the only free-form inputs, and how they are bounded -------------

# Perturbation metadata that is safe to keep: numbers describing *how* a variant was
# made. Everything else (e.g. dropped_sentence, mutation) quotes or hints at answer
# text and is only reported by key name.
_KEY_NAME = re.compile(r"^[A-Za-z0-9_]{1,64}$")
_INVALID_KEY = "<invalid_key>"
_SEED_STRING = re.compile(r"^[0-9]{1,20}$")
_MAX_SEED = 2**64 - 1


def allowlisted_details(metadata: Mapping[str, Any]) -> tuple[dict[str, int | float | str], list[str]]:
    """(kept details, names of omitted keys) for one variant's metadata.

    ``seed`` is kept as a decimal string (see "Seeds" in the module docstring).
    """
    kept: dict[str, int | float | str] = {}
    omitted: list[str] = []
    for key in sorted(metadata, key=str):
        value = metadata[key]
        is_int = isinstance(value, int) and not isinstance(value, bool)
        if key == "seed" and is_int and 0 <= value <= _MAX_SEED:
            kept[key] = str(value)
        elif key == "dropped_sentence_index" and is_int and value >= 0:
            kept[key] = value
        elif (
            key == "typo_rate"
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        ):
            kept[key] = value
        else:
            name = str(key)
            omitted.append(name if _KEY_NAME.match(name) else _INVALID_KEY)
    return kept, omitted


_SKIP_REASON = re.compile(r"^[a-z0-9_]{1,64}(: [a-z0-9_]{1,64})?$")
_UNRECOGNISED_SKIP_REASON = "unrecognised_skip_reason"


def safe_skip_reason(reason: object) -> str:
    """``reason`` if it has the shape of the harness's own codes, else a fixed marker.

    The harness's codes are ``text_unchanged`` and ``identity_fallback: <code>``.
    """
    return reason if isinstance(reason, str) and _SKIP_REASON.match(reason) else _UNRECOGNISED_SKIP_REASON


ErrorStage = Literal["reference_scoring", "perturbation_apply", "variant_scoring"]
ErrorCategory = Literal[
    "evaluator_raised", "invalid_evaluator_output", "perturbation_failed", "unexpected_error"
]
# What an error record says about *why*. Fixed text: never derived from an exception.
ERROR_DESCRIPTIONS: dict[str, str] = {
    "evaluator_raised": "The evaluator raised an exception while scoring.",
    "invalid_evaluator_output": "The evaluator returned output that failed validation.",
    "perturbation_failed": "The perturbation raised an exception while being applied.",
    "unexpected_error": "An unexpected error occurred.",
}
# Which categories each stage can produce. "unexpected_error" is the catch-all and is
# allowed everywhere; the specific categories belong to the stage that can cause them.
ALLOWED_CATEGORIES: dict[str, frozenset[str]] = {
    "reference_scoring": frozenset({"evaluator_raised", "invalid_evaluator_output", "unexpected_error"}),
    "variant_scoring": frozenset({"evaluator_raised", "invalid_evaluator_output", "unexpected_error"}),
    "perturbation_apply": frozenset({"perturbation_failed", "unexpected_error"}),
}
_TYPE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]{0,99}$")
# How many ``__cause__`` links are followed to find the root exception's type.
MAX_CAUSE_HOPS = 20


# --- Schema -------------------------------------------------------------------

class SeedInfo(_Model):
    value: int = Field(ge=0)
    # "explicit": the user passed --seed. "generated": random, printed and recorded.
    source: Literal["explicit", "generated"]


class RunInfo(_Model):
    seed: SeedInfo  # the run's base seed (perturbations and the fixture evaluator derive from it)
    target_recall: float = Field(gt=0.0, le=1.0)
    dataset_source: Literal["demo", "directory"]  # never a path


class RubricInfo(_Model):
    name: str
    scale_min: int
    scale_max: int
    sha256: str = Field(pattern=_SHA256)  # sha256_json(criteria); same as evaluator identity
    criteria: dict[str, str]  # criterion -> description


class NoiseFloor(_Model):
    sigma: FiniteFloat = Field(ge=0.0)
    epsilon: FiniteFloat = Field(ge=0.0)  # 3 * sigma, the invariance tolerance applied


class CalibrationRef(_Model):
    """A pointer to the calibration this run was judged against, not a copy of it.

    K, N, fingerprint and evaluator identity live in ``experiment``; a compatible
    calibration agrees with them by construction.
    """

    # sha256_json of the calibration's canonical JSON form (not of the file's bytes), minus
    # the experiment's harness_version and python_version provenance fields.
    sha256: str = Field(pattern=_SHA256)
    seed: int | None = Field(default=None, ge=0)  # seed the noise floor was measured under
    noise_floor: dict[str, NoiseFloor]


class ReferenceRecord(_Model):
    id: str
    n_chars: NonNegInt
    n_words: NonNegInt
    status: Literal["scored", "error", "not_attempted"]
    scores: dict[str, Score] | None = None  # criterion -> 0..10, iff status == "scored"


class ItemOutcome(_Model):
    within_tolerance: bool | None  # PRESERVE only: every |delta| <= epsilon
    regression_signal: FiniteFloat = Field(ge=0.0)
    flagged: bool | None  # signal >= regression.threshold; null if regression undefined


class ItemRecord(_Model):
    """One (reference, perturbation) variant, whatever happened to it."""

    reference_id: str
    perturbation: str
    variant_id: str  # f"{reference_id}::{perturbation}"
    expected_effect: Effect
    target_criterion: str | None = None
    expected_direction: Direction | None = None
    status: ItemStatus
    skip_reason: str | None = None  # iff skipped; a fixed code, see ``safe_skip_reason``
    scores: dict[str, Score] | None = None  # iff scored
    deltas: dict[str, FiniteFloat] | None = None  # perturbed - reference, iff scored
    # Allowlisted numbers describing how the variant was made. ``seed`` is the one string:
    # the derived 64-bit perturbation seed as a decimal string (JSON numbers lose
    # precision above 2**53 in JavaScript).
    details: dict[str, bool | int | FiniteFloat | str] = Field(default_factory=dict)
    omitted_detail_keys: list[str] = Field(default_factory=list)  # key names only
    outcome: ItemOutcome | None = None  # iff scored and the run completed

    @model_validator(mode="after")
    def _check_no_free_text(self) -> "ItemRecord":
        if self.skip_reason is not None and not _SKIP_REASON.match(self.skip_reason):
            raise ValueError(f"item '{self.variant_id}': skip_reason is not a recognised code.")
        for key, value in self.details.items():
            if not _KEY_NAME.match(key):
                raise ValueError(f"item '{self.variant_id}': details key {key!r} is not a plain name.")
            if key == "seed":
                if not isinstance(value, str) or not _SEED_STRING.match(value):
                    raise ValueError(f"item '{self.variant_id}': details.seed must be a decimal string.")
            elif isinstance(value, str):
                raise ValueError(f"item '{self.variant_id}': details.{key} must not be a string.")
        for key in self.omitted_detail_keys:
            if key != _INVALID_KEY and not _KEY_NAME.match(key):
                raise ValueError(f"item '{self.variant_id}': omitted key {key!r} is not a plain name.")
        return self


class ItemCounts(_Model):
    scored: NonNegInt
    skipped: NonNegInt
    errors: NonNegInt
    not_attempted: NonNegInt


class RateOf(_Model):
    """``hits`` of ``total`` and their ratio (``within``/``flagged`` use their own names below)."""

    hits: NonNegInt
    total: NonNegInt
    rate: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)


class PerturbationSummary(_Model):
    name: str
    expected_effect: Effect
    target_criterion: str | None = None
    expected_direction: Direction | None = None
    counts: ItemCounts
    # PRESERVE perturbations: hits = variants within tolerance.
    invariance: RateOf | None = None
    # MUTATE perturbations: hits = variants flagged at the operating point.
    flag_rate: RateOf | None = None
    # Mean |delta| per criterion over this perturbation's scored variants.
    drift: dict[str, FiniteFloat] | None = None


class InvarianceMetrics(_Model):
    total: NonNegInt  # scored PRESERVE variants
    within_tolerance: NonNegInt
    rate: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)  # null iff total == 0


class RegressionMetrics(_Model):
    """Regression detection at the operating point; see ``metrics`` for the method."""

    defined: bool  # false when there are no scored MUTATE variants
    target_recall: float = Field(gt=0.0, le=1.0)
    achieved_target: bool | None = None
    achieved_recall: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    precision: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    threshold: FiniteFloat | None = Field(default=None, ge=0.0)  # null: nothing flagged
    true_positives: NonNegInt
    false_positives: NonNegInt
    false_negatives: NonNegInt


class Metrics(_Model):
    invariance: InvarianceMetrics
    regression: RegressionMetrics


class Summary(_Model):
    n_references: NonNegInt
    n_perturbations: NonNegInt
    n_variants: NonNegInt  # n_references * n_perturbations: every variant the run owed
    scored: NonNegInt
    skipped: NonNegInt
    errors: NonNegInt
    not_attempted: NonNegInt  # scored + skipped + errors + not_attempted == n_variants
    preserving_scored: NonNegInt
    mutating_scored: NonNegInt


class ErrorRecord(_Model):
    """One failure. Never contains an exception message (see the module docstring)."""

    stage: ErrorStage
    category: ErrorCategory
    type: str = Field(pattern=_TYPE_NAME.pattern)  # exception class name (innermost cause)
    description: str  # always ERROR_DESCRIPTIONS[category]
    reference_id: str | None = None
    perturbation: str | None = None  # variant stages only
    variant_id: str | None = None  # variant stages only: f"{reference_id}::{perturbation}"

    @model_validator(mode="after")
    def _check(self) -> "ErrorRecord":
        if self.category not in ALLOWED_CATEGORIES[self.stage]:
            raise ValueError(
                f"a {self.stage} error cannot have category '{self.category}' "
                f"(allowed: {sorted(ALLOWED_CATEGORIES[self.stage])})."
            )
        if self.description != ERROR_DESCRIPTIONS[self.category]:
            raise ValueError(f"error description must be the fixed text for '{self.category}'.")
        if self.reference_id is None:
            raise ValueError("an error needs the reference_id it concerns.")
        if self.stage == "reference_scoring":
            if self.perturbation is not None or self.variant_id is not None:
                raise ValueError("a reference_scoring error must not name a perturbation or variant.")
        else:
            if self.perturbation is None or self.variant_id != f"{self.reference_id}::{self.perturbation}":
                raise ValueError(f"a {self.stage} error needs perturbation and a matching variant_id.")
        return self


# The only kinds of evaluator call that ``execution.evaluator_calls`` can count.
EVALUATOR_CALL_KINDS = ("calibration", "reference_scoring", "variant_scoring")


CostApproval = Literal["not_required", "confirmed", "confirmed_by_flag"]


class CostRecord(_Model):
    """The call count and cost estimate shown before the run, and how the run was approved.

    ``estimated_amount``, ``currency`` and ``basis`` come from the evaluator's own
    ``estimate_cost`` and are all present or all absent: absent means the evaluator gave
    no estimate (the cost is unknown, not zero). They are an estimate made before the
    run, not a bill. ``approval`` is ``not_required`` for an evaluator that declares it
    makes no external calls, ``confirmed`` for an interactive yes, ``confirmed_by_flag``
    for ``--yes``.
    """

    planned_calls: NonNegInt
    makes_external_calls: bool
    estimated_amount: FiniteFloat | None = Field(default=None, ge=0.0)
    currency: str | None = Field(default=None, pattern=r"^[A-Za-z]{3,8}$")
    basis: str | None = Field(default=None, min_length=1, max_length=300)
    approval: CostApproval
    # True only when a billable evaluator gave no estimate and the user passed
    # --accept-unknown-cost. Absent in earlier files.
    unknown_cost_accepted: bool = False

    @model_validator(mode="after")
    def _check(self) -> "CostRecord":
        given = [self.estimated_amount is not None, self.currency is not None, self.basis is not None]
        if any(given) and not all(given):
            raise ValueError("estimated_amount, currency and basis must be given together.")
        if self.basis is not None and any(ord(c) < 32 or ord(c) == 127 for c in self.basis):
            raise ValueError("basis must be one line of printable text.")
        return self


class ExecutionInfo(_Model):
    """Volatile facts about this execution. Excluded from ``content_sha256``."""

    generated_at: str  # ISO-8601 with UTC offset
    duration_seconds: FiniteFloat = Field(ge=0.0)
    calibration_source: Literal["computed", "loaded"]
    # Counts per kind of call; the keys are a fixed set (EVALUATOR_CALL_KINDS), never free text.
    evaluator_calls: dict[str, NonNegInt]
    # Absent in files written before cost approval existed.
    cost: CostRecord | None = None

    @model_validator(mode="after")
    def _check_timestamp(self) -> "ExecutionInfo":
        unknown = set(self.evaluator_calls) - set(EVALUATOR_CALL_KINDS)
        if unknown:
            raise ValueError(
                f"evaluator_calls keys must be among {list(EVALUATOR_CALL_KINDS)}; "
                f"{len(unknown)} other key(s) given."
            )
        try:
            when = datetime.fromisoformat(self.generated_at)
        except ValueError:
            raise ValueError("generated_at is not ISO-8601.") from None
        if when.tzinfo is None:
            raise ValueError("generated_at must include a UTC offset.")
        return self


def _cause_of(exc: object) -> BaseException | None:
    """``exc.__cause__`` if it can be read and is an exception, else None.

    Reading it runs arbitrary code for a hostile exception class (a property that
    raises, a ``__class__`` that lies); any failure just means "no cause".
    """
    try:
        cause = exc.__cause__  # type: ignore[attr-defined]
        return cause if isinstance(cause, BaseException) else None
    except Exception:
        return None


def _type_name_of(exc: object) -> str:
    """The class name of ``exc`` if it is a well-formed identifier, else ``"Exception"``."""
    try:
        name = type(exc).__name__
    except Exception:  # a metaclass can make __name__ raise
        return "Exception"
    if type(name) is not str or not _TYPE_NAME.fullmatch(name):
        return "Exception"
    return name


def root_cause_type(exc: object) -> str:
    """The class name of ``exc``'s innermost cause (``exc`` itself if it has none).

    The message is never read. Follows ``__cause__`` at most ``MAX_CAUSE_HOPS`` times
    (a chain can be cyclic) and falls back to ``"Exception"`` for a malformed name.
    """
    root: object = exc
    for _ in range(MAX_CAUSE_HOPS):
        cause = _cause_of(root)
        if cause is None:
            break
        root = cause
    return _type_name_of(root)


def error_record_from_exception(
    exc: BaseException,
    *,
    stage: ErrorStage,
    reference_id: str,
    perturbation: str | None = None,
) -> ErrorRecord:
    """An ``ErrorRecord`` for ``exc``. The exception's message is never read.

    The category is chosen from the stage and the exception's *shape*, which is how
    ``evaluate_checked`` reports things: an evaluator that raised arrives as a
    ``RuntimeError`` with a cause; invalid output as a ``ValueError``; anything else
    is ``unexpected_error``. The recorded type is that of the root cause, found by
    following ``__cause__`` at most ``MAX_CAUSE_HOPS`` (20) times: a longer or cyclic
    chain records the type reached after 20 links, not the true root.

    It does not raise because of ``exc``: a hostile class (raising ``__cause__`` or
    ``__name__``, non-string or malformed names, a non-exception argument) falls back
    to ``unexpected_error`` / ``"Exception"``. It still raises ``ValueError`` for bad
    *caller* arguments (an invalid ``reference_id`` or ``perturbation``).
    """
    try:
        is_runtime = isinstance(exc, RuntimeError)
        is_value = isinstance(exc, ValueError)
    except Exception:
        is_runtime = is_value = False
    if stage == "perturbation_apply":
        category = "perturbation_failed"
    elif is_runtime and _cause_of(exc) is not None:
        category = "evaluator_raised"
    elif is_value:
        category = "invalid_evaluator_output"
    else:
        category = "unexpected_error"
    return ErrorRecord(
        stage=stage,
        category=category,
        type=root_cause_type(exc),
        description=ERROR_DESCRIPTIONS[category],
        reference_id=reference_id,
        perturbation=perturbation,
        variant_id=f"{reference_id}::{perturbation}" if perturbation is not None else None,
    )


def strip_provenance(experiment: Mapping[str, Any]) -> dict[str, Any]:
    """An experiment's JSON form without the environment-provenance fields."""
    return {k: v for k, v in experiment.items() if k not in _PROVENANCE_FIELDS}


def content_payload(record: Mapping[str, Any]) -> dict[str, Any]:
    """The part of a record's JSON form that ``content_sha256`` covers."""
    payload = {k: v for k, v in record.items() if k not in ("execution", "content_sha256")}
    if isinstance(payload.get("experiment"), Mapping):
        payload["experiment"] = strip_provenance(payload["experiment"])
    return payload


def hash_payload(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class RunResults(_Model):
    kind: Literal["evalharness.run_results"]  # required: a file must say what it is
    schema_version: int = Field(ge=1)
    status: Literal["completed", "failed"]
    experiment: ExperimentConfig
    run: RunInfo
    rubric: RubricInfo
    calibration: CalibrationRef
    references: list[ReferenceRecord]
    perturbations: list[PerturbationSummary]
    items: list[ItemRecord]
    metrics: Metrics | None = None  # null iff status == "failed"
    summary: Summary
    warnings: list[WarningCode] = Field(default_factory=list)
    errors: list[ErrorRecord] = Field(default_factory=list)
    execution: ExecutionInfo
    content_sha256: str = Field(pattern=_SHA256)

    @model_validator(mode="before")
    @classmethod
    def _check_version(cls, data: Any) -> Any:
        # First, so a newer file gets this message rather than a field error from a
        # schema this harness does not know.
        if isinstance(data, dict):
            version = data.get("schema_version")
            if isinstance(version, int) and not isinstance(version, bool):
                if version > RESULTS_SCHEMA_VERSION:
                    raise ValueError(
                        f"results schema_version {version} was written by a newer harness "
                        f"(this one supports up to {RESULTS_SCHEMA_VERSION})."
                    )
            if data.get("kind") != RESULTS_KIND:
                raise ValueError(
                    f"not a run-results file: kind is {data.get('kind')!r}, "
                    f"expected {RESULTS_KIND!r}."
                )
        return data

    @model_validator(mode="after")
    def _check_consistency(self) -> "RunResults":
        _check_record(self)
        return self

    # --- serialisation -----------------------------------------------------

    def to_json(self) -> str:
        """Canonical text form: declaration key order, 2-space indent, trailing newline.

        The object is validated strictly again first, because ``model_copy(update=...)``
        and in-place edits of nested lists, dicts and models skip validation. An object
        that is no longer valid, or whose ``content_sha256`` no longer matches its
        content, raises instead of producing output (so nothing invalid reaches a
        file). A file loaded from a newer writer, whose unknown fields were dropped,
        therefore cannot be re-serialised either.
        """
        data = self.model_dump(mode="json")
        type(self).model_validate_json(json.dumps(data, allow_nan=False))
        if self.content_sha256 != hash_payload(content_payload(data)):
            raise ValueError(
                "content_sha256 does not match the content: rebuild the results with "
                "build_results instead of editing them."
            )
        return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "RunResults":
        return cls.model_validate_json(text)

    def compute_content_sha256(self) -> str:
        return hash_payload(content_payload(self.model_dump(mode="json")))

    def verify_content_sha256(self) -> bool:
        """True if ``content_sha256`` matches the content (see the module docstring)."""
        return self.content_sha256 == self.compute_content_sha256()


def _check_record(r: RunResults) -> None:
    """Cross-field invariants. Every count and metric must follow from the items."""

    def fail(message: str) -> None:
        raise ValueError(message)

    if r.schema_version > RESULTS_SCHEMA_VERSION:
        fail(f"schema_version {r.schema_version} is newer than {RESULTS_SCHEMA_VERSION}.")
    # An ExperimentConfig object is not re-validated when embedded, and one loaded from
    # an earlier calibration file only met the structural rules: check it here.
    validate_experiment_strict(r.experiment)
    criteria = set(r.experiment.criteria)
    if set(r.rubric.criteria) != criteria or set(r.calibration.noise_floor) != criteria:
        fail("rubric and calibration criteria must match experiment.criteria.")
    if r.experiment.n_reference_answers != len(r.references):
        fail("experiment.n_reference_answers does not match the number of references.")

    ref_ids = [ref.id for ref in r.references]
    if len(set(ref_ids)) != len(ref_ids):
        fail("duplicate reference ids.")
    scored_refs: dict[str, dict[str, float]] = {}
    for ref in r.references:
        if (ref.status == "scored") != (ref.scores is not None):
            fail(f"reference '{ref.id}': scores must be present exactly when status is 'scored'.")
        if ref.scores is not None:
            if set(ref.scores) != criteria:
                fail(f"reference '{ref.id}': scores must cover exactly {sorted(criteria)}.")
            scored_refs[ref.id] = ref.scores

    names = [p.name for p in r.perturbations]
    if len(set(names)) != len(names):
        fail("duplicate perturbation names.")
    by_name = {p.name: p for p in r.perturbations}
    _check_effect_tags(r.perturbations, fail)

    seen: set[tuple[str, str]] = set()
    for item in r.items:
        key = (item.reference_id, item.perturbation)
        if key in seen:
            fail(f"duplicate item for {key}.")
        seen.add(key)
        _check_item(item, by_name, r.references, scored_refs, criteria, fail)

    _check_failure_records(r, fail)

    _check_counts(r, by_name, fail)

    if r.status == "completed":
        if r.errors:
            fail("a completed run cannot have errors.")
        if r.metrics is None:
            fail("a completed run requires metrics.")
        if any(ref.status != "scored" for ref in r.references):
            fail("a completed run must have every reference scored.")
        if r.summary.errors or r.summary.not_attempted:
            fail("a completed run cannot have errored or not-attempted variants.")
        _check_metrics(r, by_name, fail)
    else:
        if not r.errors:
            fail("a failed run requires at least one error.")
        if r.metrics is not None:
            fail("a failed run must not have metrics.")
        if any(i.outcome is not None for i in r.items):
            fail("a failed run's items must not carry outcomes.")
        if any(p.invariance or p.flag_rate or p.drift for p in r.perturbations):
            fail("a failed run's perturbations must not carry metrics.")
        if r.warnings:
            fail("a failed run must not carry metric warnings.")


def _check_failure_records(r: RunResults, fail) -> None:
    """errors[] and the failed references/items they describe correspond one to one."""
    ref_status = {ref.id: ref.status for ref in r.references}
    ref_errors: dict[str, int] = {}
    item_errors: dict[tuple[str, str], int] = {}
    for e in r.errors:
        if e.reference_id not in ref_status:
            fail(f"error refers to unknown reference '{e.reference_id}'.")
        if e.stage == "reference_scoring":
            ref_errors[e.reference_id] = ref_errors.get(e.reference_id, 0) + 1
        else:
            key = (e.reference_id, e.perturbation)
            item_errors[key] = item_errors.get(key, 0) + 1
    for rid, n in ref_errors.items():
        if n > 1:
            fail(f"reference '{rid}' has {n} reference_scoring errors; expected one.")
        if ref_status[rid] != "error":
            fail(f"reference '{rid}' has a reference_scoring error but its status is "
                 f"'{ref_status[rid]}'.")
    for ref in r.references:
        if ref.status == "error" and ref.id not in ref_errors:
            fail(f"reference '{ref.id}' has status 'error' but no matching errors[] entry.")
    failed_items = {(i.reference_id, i.perturbation) for i in r.items if i.status == "error"}
    for key, n in item_errors.items():
        if n > 1:
            fail(f"variant '{key[0]}::{key[1]}' has {n} errors; expected one.")
        if key not in failed_items:
            fail(f"errors[] names variant '{key[0]}::{key[1]}' but no such item has status 'error'.")
    for key in failed_items:
        if key not in item_errors:
            fail(f"item '{key[0]}::{key[1]}' has status 'error' but no matching errors[] entry.")
    # Variants exist only for references that were scored.
    for i in r.items:
        if ref_status.get(i.reference_id) != "scored":
            fail(f"item '{i.variant_id}' exists but reference '{i.reference_id}' is "
                 f"'{ref_status.get(i.reference_id)}', not scored.")


def _check_effect_tags(perturbations: Sequence[PerturbationSummary], fail) -> None:
    for p in perturbations:
        if p.expected_effect == "mutate":
            if p.target_criterion is None or p.expected_direction is None:
                fail(f"perturbation '{p.name}': mutate requires target_criterion and direction.")
        elif p.target_criterion is not None or p.expected_direction is not None:
            fail(f"perturbation '{p.name}': preserve must not set target_criterion or direction.")


def _check_item(item, by_name, references, scored_refs, criteria, fail) -> None:
    if item.perturbation not in by_name:
        fail(f"item '{item.variant_id}': unknown perturbation '{item.perturbation}'.")
    if item.reference_id not in {ref.id for ref in references}:
        fail(f"item '{item.variant_id}': unknown reference '{item.reference_id}'.")
    if item.variant_id != f"{item.reference_id}::{item.perturbation}":
        fail(f"item variant_id '{item.variant_id}' does not match its reference and perturbation.")
    p = by_name[item.perturbation]
    if (item.expected_effect, item.target_criterion, item.expected_direction) != (
        p.expected_effect, p.target_criterion, p.expected_direction,
    ):
        fail(f"item '{item.variant_id}' disagrees with its perturbation's expected effect.")
    if (item.status == "skipped") != (item.skip_reason is not None):
        fail(f"item '{item.variant_id}': skip_reason must be present exactly when skipped.")
    scored = item.status == "scored"
    if scored != (item.scores is not None) or scored != (item.deltas is not None):
        fail(f"item '{item.variant_id}': scores and deltas must be present exactly when scored.")
    if scored:
        if set(item.scores) != criteria or set(item.deltas) != criteria:
            fail(f"item '{item.variant_id}': scores and deltas must cover exactly {sorted(criteria)}.")
        ref_scores = scored_refs.get(item.reference_id)
        if ref_scores is None:
            fail(f"item '{item.variant_id}' is scored but its reference is not.")
        for c in criteria:
            expected = round(item.scores[c] - ref_scores[c], _DECIMALS)
            if abs(item.deltas[c] - expected) > _TOLERANCE:
                fail(f"item '{item.variant_id}': delta for '{c}' is not perturbed - reference.")
        if item.outcome is not None:
            if (item.expected_effect == "preserve") != (item.outcome.within_tolerance is not None):
                fail(f"item '{item.variant_id}': within_tolerance applies to preserve variants only.")
    elif item.outcome is not None:
        fail(f"item '{item.variant_id}': only scored items have an outcome.")


def _check_counts(r: RunResults, by_name, fail) -> None:
    per_name = {n: {"scored": 0, "skipped": 0, "error": 0} for n in by_name}
    for item in r.items:
        per_name[item.perturbation][item.status] += 1
    n_ref, n_pert = len(r.references), len(r.perturbations)
    for p in r.perturbations:
        c = per_name[p.name]
        attempted = c["scored"] + c["skipped"] + c["error"]
        expected = ItemCounts(
            scored=c["scored"], skipped=c["skipped"], errors=c["error"],
            not_attempted=n_ref - attempted,
        )
        if p.counts != expected:
            fail(f"perturbation '{p.name}': counts {p.counts} do not match its items {expected}.")
    s = r.summary
    totals = {
        "scored": sum(c["scored"] for c in per_name.values()),
        "skipped": sum(c["skipped"] for c in per_name.values()),
        "errors": sum(c["error"] for c in per_name.values()),
    }
    totals["not_attempted"] = n_ref * n_pert - sum(totals.values())
    expected_summary = {
        "n_references": n_ref,
        "n_perturbations": n_pert,
        "n_variants": n_ref * n_pert,
        **totals,
        "preserving_scored": sum(
            1 for i in r.items if i.status == "scored" and i.expected_effect == "preserve"
        ),
        "mutating_scored": sum(
            1 for i in r.items if i.status == "scored" and i.expected_effect == "mutate"
        ),
    }
    for field, value in expected_summary.items():
        if getattr(s, field) != value:
            fail(f"summary.{field} is {getattr(s, field)} but the items give {value}.")


def _rate_matches(rate: float | None, hits: int, total: int) -> bool:
    if total == 0:
        return rate is None
    return rate is not None and abs(rate - hits / total) <= _TOLERANCE


def _check_metrics(r: RunResults, by_name, fail) -> None:
    m = r.metrics
    scored = [i for i in r.items if i.status == "scored"]
    if any(i.outcome is None for i in scored):
        fail("a completed run's scored items must carry outcomes.")
    pre = [i for i in scored if i.expected_effect == "preserve"]
    mut = [i for i in scored if i.expected_effect == "mutate"]

    within = sum(1 for i in pre if i.outcome.within_tolerance)
    inv = m.invariance
    if (inv.total, inv.within_tolerance) != (len(pre), within):
        fail(f"metrics.invariance {inv.within_tolerance}/{inv.total} disagrees with items {within}/{len(pre)}.")
    if not _rate_matches(inv.rate, within, len(pre)):
        fail("metrics.invariance.rate is not within_tolerance / total (or null when total is 0).")

    reg = m.regression
    if reg.target_recall != r.run.target_recall:
        fail("metrics.regression.target_recall disagrees with run.target_recall.")
    if reg.defined != bool(mut):
        fail("metrics.regression.defined must be true exactly when there are scored mutate variants.")
    if reg.defined:
        if any(i.outcome.flagged is None for i in scored):
            fail("flagged must be set on every scored item when regression is defined.")
        tp = sum(1 for i in mut if i.outcome.flagged)
        fp = sum(1 for i in pre if i.outcome.flagged)
        if (reg.true_positives, reg.false_positives, reg.false_negatives) != (tp, fp, len(mut) - tp):
            fail("metrics.regression TP/FP/FN disagree with the flagged items.")
        if None in (reg.achieved_target, reg.achieved_recall, reg.precision):
            fail("a defined regression needs achieved_target, achieved_recall and precision.")
        if reg.achieved_target != (reg.achieved_recall >= reg.target_recall):
            fail("metrics.regression.achieved_target must equal "
                 "(achieved_recall >= target_recall).")
        if abs(reg.achieved_recall - tp / len(mut)) > _TOLERANCE:
            fail("metrics.regression.achieved_recall is not TP / (TP + FN).")
        if tp + fp and abs(reg.precision - tp / (tp + fp)) > _TOLERANCE:
            fail("metrics.regression.precision is not TP / (TP + FP).")
        if reg.threshold is not None:
            expected = {i.variant_id for i in scored if i.outcome.regression_signal >= reg.threshold}
        else:
            expected = set()
        if expected != {i.variant_id for i in scored if i.outcome.flagged}:
            fail("flagged items do not match metrics.regression.threshold.")
    else:
        if (reg.true_positives, reg.false_positives, reg.false_negatives) != (0, 0, 0):
            fail("an undefined regression must have zero TP/FP/FN.")
        if any(v is not None for v in (reg.achieved_target, reg.achieved_recall, reg.precision, reg.threshold)):
            fail("an undefined regression must have null achieved_*, precision and threshold.")
        if any(i.outcome.flagged is not None for i in scored):
            fail("flagged must be null on every item when regression is undefined.")

    for p in r.perturbations:
        mine = [i for i in scored if i.perturbation == p.name]
        if not mine:
            if p.invariance or p.flag_rate or p.drift:
                fail(f"perturbation '{p.name}' has no scored items but carries metrics.")
            continue
        if p.drift is None or set(p.drift) != set(r.experiment.criteria):
            fail(f"perturbation '{p.name}' needs drift over every criterion.")
        if p.expected_effect == "preserve":
            if p.flag_rate is not None or p.invariance is None:
                fail(f"perturbation '{p.name}': preserve perturbations carry invariance only.")
            hits = sum(1 for i in mine if i.outcome.within_tolerance)
            rate_of = p.invariance
        else:
            if p.invariance is not None or p.flag_rate is None:
                fail(f"perturbation '{p.name}': mutate perturbations carry flag_rate only.")
            hits = sum(1 for i in mine if i.outcome.flagged)
            rate_of = p.flag_rate
        if (rate_of.hits, rate_of.total) != (hits, len(mine)) or not _rate_matches(
            rate_of.rate, hits, len(mine)
        ):
            fail(f"perturbation '{p.name}': rate disagrees with its items.")
        for c in r.experiment.criteria:
            mean_abs = sum(abs(i.deltas[c]) for i in mine) / len(mine)
            if abs(p.drift[c] - mean_abs) > _TOLERANCE:
                fail(f"perturbation '{p.name}': drift for '{c}' is not the mean |delta|.")


# --- Builder ------------------------------------------------------------------

def describe_perturbation(p: Perturbation) -> tuple[Effect, str | None, Direction | None]:
    """(expected_effect, target_criterion, expected_direction) a perturbation declares.

    Reads the three class-level attributes (see ``protocols.Perturbation``). It never
    calls ``apply``, so describing a perturbation has no side effects, consumes no
    randomness, and still works for a perturbation whose ``apply`` is what failed.
    """
    name = getattr(p, "name", None)
    if not isinstance(name, str) or not name.strip():
        raise ValueError("A perturbation must have a non-empty string 'name'.")
    missing = [
        attr for attr in ("expected_effect", "target_criterion", "expected_direction")
        if not hasattr(p, attr)
    ]
    if missing:
        raise ValueError(
            f"Perturbation '{name}' must declare {', '.join(missing)} as class-level "
            "attributes (see evalharness.protocols.Perturbation)."
        )
    raw = p.expected_effect
    try:
        effect = ExpectedEffect(raw)
    except ValueError:
        raise ValueError(
            f"Perturbation '{name}': expected_effect must be 'preserve' or 'mutate', got {raw!r}."
        ) from None
    target, direction = p.target_criterion, p.expected_direction
    if effect == ExpectedEffect.MUTATE:
        if target not in ALL_CRITERIA or direction not in ("down", "up"):
            raise ValueError(
                f"Perturbation '{name}' is 'mutate', so target_criterion must be one of "
                f"{list(ALL_CRITERIA)} and expected_direction 'down' or 'up'; "
                f"got {target!r} and {direction!r}."
            )
    elif target is not None or direction is not None:
        raise ValueError(
            f"Perturbation '{name}' is 'preserve', so target_criterion and "
            f"expected_direction must be None; got {target!r} and {direction!r}."
        )
    return effect.value, target, direction


def _outcome_rate(rates: Mapping[str, float], name: str, which: str) -> float:
    if name not in rates:
        raise ValueError(
            f"The {which} outcome has no rate for perturbation '{name}', so it was not "
            "computed from these results."
        )
    return rates[name]


def _rounded(value: float) -> float:
    return round(value, _DECIMALS) + 0.0  # + 0.0 turns -0.0 into 0.0


def build_results(
    *,
    experiment: ExperimentConfig,
    seed: int,
    seed_explicit: bool,
    dataset_source: Literal["demo", "directory"],
    calibration: Calibration,
    references: Sequence[Answer],
    reference_evals: Mapping[str, EvalResult],
    results: Sequence[PerturbationResult],
    skipped: Sequence[SkippedVariant],
    errors: Sequence[ErrorRecord],
    invariance: InvarianceOutcome | None,
    regression: RegressionOutcome | None,
    execution: ExecutionInfo,
    perturbations: Sequence[Perturbation],
    rubric: Mapping[str, str] = FOUR_CRITERIA_RUBRIC,
    rubric_name: str = "four_criteria",
    target_recall: float = TARGET_RECALL,
) -> RunResults:
    """Assemble and validate the record of one run from the run's in-memory objects.

    Pure: no I/O and no evaluator calls. Metrics are taken from ``invariance`` and
    ``regression`` as the report receives them, never recomputed; item-level outcomes
    use the same metric functions, and the model's validators then require that the two
    agree. Pass ``errors`` for a failed run (then ``invariance`` and ``regression`` must
    be None) and none for a completed one (then both are required).

    ``results`` are the scored variants, ``skipped`` the no-ops, and ``errors`` the
    failures; together with ``reference_evals`` they say how far the run got.
    ``perturbations`` is the registry, in the order variants were produced.
    """
    if calibration.experiment is None:
        raise ValueError("Cannot record a run against a legacy calibration (no experiment metadata).")
    errors = list(errors)
    failed = bool(errors)
    if failed and (invariance is not None or regression is not None):
        raise ValueError("A failed run has no metrics: pass invariance=None and regression=None.")
    if not failed and (invariance is None or regression is None):
        raise ValueError("A completed run requires both invariance and regression outcomes.")

    ref_ids = [a.id for a in references]
    if len(set(ref_ids)) != len(ref_ids):
        raise ValueError("Duplicate reference answer ids.")
    ref_set = set(ref_ids)
    descriptors = {p.name: describe_perturbation(p) for p in perturbations}
    if len(descriptors) != len(perturbations):
        raise ValueError("Duplicate perturbation names.")

    # One entry per (reference, perturbation), whichever list it came in on.
    scored_by_key: dict[tuple[str, str], PerturbationResult] = {}
    skipped_by_key: dict[tuple[str, str], SkippedVariant] = {}
    error_by_key: dict[tuple[str, str], ErrorRecord] = {}
    claimed: set[tuple[str, str]] = set()

    def claim(key: tuple[str, str], where: str) -> None:
        if key[0] not in ref_set or key[1] not in descriptors:
            raise ValueError(f"{where} refers to unknown (reference, perturbation) {key}.")
        if key in claimed:
            raise ValueError(f"Variant {key} appears more than once across results, skipped and errors.")
        claimed.add(key)

    for res in results:
        key = (res.reference.id, res.perturbed.perturbation_name)
        claim(key, "results")
        declared = descriptors[key[1]]
        got = (res.perturbed.expected_effect.value, res.perturbed.target_criterion,
               res.perturbed.expected_direction)
        if got != declared:
            raise ValueError(f"Variant {key} disagrees with its perturbation's declared effect.")
        scored_by_key[key] = res
    for sk in skipped:
        key = (sk.reference_id, sk.perturbation_name)
        claim(key, "skipped")
        skipped_by_key[key] = sk
    reference_errors: dict[str, ErrorRecord] = {}
    for err in errors:
        if err.stage == "reference_scoring":
            if err.reference_id not in ref_set:
                raise ValueError(f"error refers to unknown reference {err.reference_id!r}.")
            reference_errors[err.reference_id] = err
        else:
            key = (err.reference_id, err.perturbation)
            claim(key, "errors")
            error_by_key[key] = err

    for res in results:
        ref_eval = reference_evals.get(res.reference.id)
        if ref_eval is None or ref_eval.by_criterion() != res.reference_eval.by_criterion():
            raise ValueError(
                f"Variant ({res.reference.id!r}, {res.perturbed.perturbation_name!r}) was scored "
                "against a different reference score than reference_evals holds."
            )

    reference_records = []
    for a in references:
        ev = reference_evals.get(a.id)
        if ev is not None:
            status, scores = "scored", {c: ev.by_criterion()[c] for c in ALL_CRITERIA}
        else:
            status, scores = ("error" if a.id in reference_errors else "not_attempted"), None
        reference_records.append(
            ReferenceRecord(
                id=a.id, n_chars=len(a.text), n_words=len(a.text.split()), status=status, scores=scores
            )
        )

    flag_threshold = None if regression is None else regression.threshold
    mutating_scored = any(
        r.perturbed.expected_effect == ExpectedEffect.MUTATE for r in results
    )
    reg_defined = (not failed) and mutating_scored

    items: list[ItemRecord] = []
    for a in references:
        for p in perturbations:
            key = (a.id, p.name)
            effect, target, direction = descriptors[p.name]
            common = dict(
                reference_id=a.id, perturbation=p.name, variant_id=f"{a.id}::{p.name}",
                expected_effect=effect, target_criterion=target, expected_direction=direction,
            )
            if key in scored_by_key:
                res = scored_by_key[key]
                details, omitted = allowlisted_details(res.perturbed.answer.metadata)
                outcome = None
                if not failed:
                    signal = regression_signal(res)
                    within = None
                    if effect == "preserve":
                        within = invariance_rate([res], calibration).within_tolerance == 1
                    flagged = None
                    if reg_defined:
                        flagged = signal >= (flag_threshold if flag_threshold is not None else math.inf)
                    outcome = ItemOutcome(
                        within_tolerance=within, regression_signal=_rounded(signal), flagged=flagged
                    )
                items.append(ItemRecord(
                    **common, status="scored",
                    scores={c: res.perturbed_eval.by_criterion()[c] for c in ALL_CRITERIA},
                    deltas={c: _rounded(d) for c, d in res.deltas().items()},
                    details=details, omitted_detail_keys=omitted, outcome=outcome,
                ))
            elif key in skipped_by_key:
                items.append(ItemRecord(
                    **common, status="skipped", skip_reason=safe_skip_reason(skipped_by_key[key].reason)
                ))
            elif key in error_by_key:
                items.append(ItemRecord(**common, status="error"))

    n_ref, n_pert = len(references), len(perturbations)
    drift_by_name = {} if failed else per_criterion_drift(results)
    perturbation_summaries = []
    for p in perturbations:
        effect, target, direction = descriptors[p.name]
        mine = [i for i in items if i.perturbation == p.name]
        n_scored = sum(1 for i in mine if i.status == "scored")
        counts = ItemCounts(
            scored=n_scored,
            skipped=sum(1 for i in mine if i.status == "skipped"),
            errors=sum(1 for i in mine if i.status == "error"),
            not_attempted=n_ref - len(mine),
        )
        invariance_rate_of = flag_rate_of = drift = None
        if not failed and n_scored:
            scored_mine = [i for i in mine if i.status == "scored"]
            drift = {c: _rounded(drift_by_name[p.name][c]) for c in ALL_CRITERIA}
            if effect == "preserve":
                hits = sum(1 for i in scored_mine if i.outcome.within_tolerance)
                invariance_rate_of = RateOf(
                    hits=hits, total=n_scored, rate=_outcome_rate(
                        invariance.per_perturbation_rate, p.name, "invariance")
                )
            else:
                hits = sum(1 for i in scored_mine if i.outcome.flagged)
                flag_rate_of = RateOf(
                    hits=hits, total=n_scored, rate=_outcome_rate(
                        regression.per_perturbation_flag_rate, p.name, "regression")
                )
        perturbation_summaries.append(PerturbationSummary(
            name=p.name, expected_effect=effect, target_criterion=target,
            expected_direction=direction, counts=counts,
            invariance=invariance_rate_of, flag_rate=flag_rate_of, drift=drift,
        ))

    metrics = None
    warnings: list[WarningCode] = []
    if not failed:
        metrics = Metrics(
            invariance=InvarianceMetrics(
                total=invariance.total,
                within_tolerance=invariance.within_tolerance,
                rate=None if invariance.total == 0 else invariance.rate,
            ),
            regression=RegressionMetrics(
                defined=reg_defined,
                target_recall=target_recall,
                achieved_target=regression.achieved_target if reg_defined else None,
                achieved_recall=regression.achieved_recall if reg_defined else None,
                precision=regression.precision_at_operating_point if reg_defined else None,
                threshold=(
                    None if not reg_defined or math.isinf(regression.threshold)
                    else regression.threshold
                ),
                true_positives=regression.true_positives,
                false_positives=regression.false_positives,
                false_negatives=regression.false_negatives,
            ),
        )
        if reg_defined and not regression.achieved_target:
            warnings.append("target_recall_unachieved")
        if invariance.total == 0:
            warnings.append("no_preserving_variants")
        if not reg_defined:
            warnings.append("no_mutating_variants")
        if all(calibration.epsilon(c) == 0 for c in ALL_CRITERIA):
            warnings.append("all_epsilon_zero")

    n_scored = sum(1 for i in items if i.status == "scored")
    n_skipped = sum(1 for i in items if i.status == "skipped")
    n_errors = sum(1 for i in items if i.status == "error")
    summary = Summary(
        n_references=n_ref, n_perturbations=n_pert, n_variants=n_ref * n_pert,
        scored=n_scored, skipped=n_skipped, errors=n_errors,
        not_attempted=n_ref * n_pert - len(items),
        preserving_scored=sum(1 for i in items if i.status == "scored" and i.expected_effect == "preserve"),
        mutating_scored=sum(1 for i in items if i.status == "scored" and i.expected_effect == "mutate"),
    )

    # The calibration reference identifies the noise floor and what it was measured on,
    # not the environment (harness/Python version) that measured it.
    cal_json = calibration.model_dump(mode="json")
    cal_json["experiment"] = strip_provenance(cal_json["experiment"])
    record = RunResults(
        kind=RESULTS_KIND,
        schema_version=RESULTS_SCHEMA_VERSION,
        status="failed" if failed else "completed",
        experiment=experiment,
        run=RunInfo(
            seed=SeedInfo(value=seed, source="explicit" if seed_explicit else "generated"),
            target_recall=target_recall,
            dataset_source=dataset_source,
        ),
        rubric=RubricInfo(
            name=rubric_name, scale_min=0, scale_max=10, sha256=sha256_json(dict(rubric)),
            criteria={c: rubric[c] for c in ALL_CRITERIA},
        ),
        calibration=CalibrationRef(
            sha256=sha256_json(cal_json),
            seed=calibration.experiment.seed,
            noise_floor={
                c: NoiseFloor(
                    sigma=calibration.sigma_per_criterion[c], epsilon=calibration.epsilon(c)
                )
                for c in ALL_CRITERIA
            },
        ),
        references=reference_records,
        perturbations=perturbation_summaries,
        items=items,
        metrics=metrics,
        summary=summary,
        warnings=warnings,
        errors=errors,
        execution=execution,
        content_sha256="0" * 64,
    )
    return record.model_copy(update={"content_sha256": record.compute_content_sha256()})
