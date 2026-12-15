"""ExperimentConfig, dataset fingerprint, evaluator identity and calibration compatibility."""
import json

import pytest
from pydantic import ValidationError

from evalharness.calibration import Calibration, calibrate
from evalharness.evaluators.fixture import FixtureEvaluator
from evalharness.evaluators.superkalam import SuperKalamEvaluator
from evalharness.experiment import (
    SCHEMA_VERSION,
    CalibrationIncompatible,
    ExperimentConfig,
    build_experiment_config,
    check_compatibility,
    dataset_fingerprint,
    evaluator_identity,
)
from evalharness.types import Answer, EvalResult

ANSWERS = [
    Answer(id="a1", text="First answer text."),
    Answer(id="a2", text="Second answer text."),
    Answer(id="a3", text="Third answer text."),
]


class _Plain:
    """A third-party evaluator with no identity or seedable attribute."""

    name = "plain"
    calls = 0

    def evaluate(self, answer):
        type(self).calls += 1
        raise AssertionError("compatibility checks must not call the evaluator")


def _config(**overrides):
    kwargs = dict(evaluator=FixtureEvaluator(seed=1), answers=ANSWERS, k_runs=5, seed=11)
    kwargs.update(overrides)
    return build_experiment_config(**kwargs)


# --- dataset fingerprint -----------------------------------------------------

def test_fingerprint_ignores_order():
    assert dataset_fingerprint(ANSWERS) == dataset_fingerprint(reversed(ANSWERS))


def test_fingerprint_changes_on_one_character_edit():
    edited = [ANSWERS[0], ANSWERS[1], Answer(id="a3", text="Third answer text!")]
    assert dataset_fingerprint(edited) != dataset_fingerprint(ANSWERS)


def test_fingerprint_changes_on_renamed_id_and_on_membership():
    renamed = [ANSWERS[0], ANSWERS[1], Answer(id="a9", text=ANSWERS[2].text)]
    assert dataset_fingerprint(renamed) != dataset_fingerprint(ANSWERS)
    assert dataset_fingerprint(ANSWERS[:2]) != dataset_fingerprint(ANSWERS)


def test_fingerprint_is_versioned_and_contains_no_text():
    fp = dataset_fingerprint(ANSWERS)
    assert fp.startswith("v1:") and len(fp) == 3 + 64
    assert "answer" not in fp.lower()


def test_fingerprint_rejects_duplicate_ids():
    with pytest.raises(ValueError, match="Duplicate reference answer ids"):
        dataset_fingerprint([ANSWERS[0], ANSWERS[0]])


# --- evaluator identity ------------------------------------------------------

def test_fixture_identity_names_scorer_noise_and_rubric():
    identity = FixtureEvaluator(seed=1).identity
    assert set(identity) == {"scorer_version", "noise_sigma", "rubric_sha256"}
    assert identity == FixtureEvaluator(seed=99).identity  # the seed is not identity


def test_live_identity_covers_model_prompt_rubric_and_settings():
    ev = SuperKalamEvaluator.__new__(SuperKalamEvaluator)  # no API key needed
    identity = ev.identity
    assert set(identity) == {"model", "prompt_sha256", "rubric_sha256", "max_tokens", "temperature"}
    assert identity["model"] == "claude-sonnet-4-6"
    assert "UPSC" not in "".join(identity.values())  # hashes, never prompt text
    assert SuperKalamEvaluator.seedable is False


def test_evaluator_without_identity_has_empty_identity():
    assert evaluator_identity(_Plain()) == {}


def test_malformed_identity_rejected():
    class Bad(_Plain):
        identity = {"model": 3}

    with pytest.raises(ValueError, match="identity must be a dict of str to str"):
        evaluator_identity(Bad())


# --- building the config -----------------------------------------------------

def test_build_records_the_experiment_without_calling_the_evaluator():
    _Plain.calls = 0
    cfg = build_experiment_config(_Plain(), ANSWERS, k_runs=4)
    assert (cfg.evaluator_name, cfg.k_runs_per_answer, cfg.n_reference_answers) == ("plain", 4, 3)
    assert cfg.dataset_fingerprint == dataset_fingerprint(ANSWERS)
    assert cfg.criteria == ["understanding", "structure", "facts", "depth"]
    assert cfg.harness_version and cfg.python_version and cfg.schema_version == SCHEMA_VERSION
    assert _Plain.calls == 0


def test_seed_recorded_only_for_seedable_evaluators():
    assert _config().seed == 11
    assert build_experiment_config(_Plain(), ANSWERS, 5, seed=11).seed is None
    live = SuperKalamEvaluator.__new__(SuperKalamEvaluator)
    assert build_experiment_config(live, ANSWERS, 5, seed=11).seed is None
    assert _config(seed=None).seed is None


def test_build_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="non-negative integer"):
        _config(seed=-1)
    with pytest.raises(ValidationError):
        _config(k_runs=1)
    with pytest.raises(ValidationError):
        _config(answers=[])


# --- compatibility matrix ----------------------------------------------------

def test_identical_configs_are_compatible():
    assert check_compatibility(_config(), _config()) == []


@pytest.mark.parametrize(
    "overrides, field",
    [
        (dict(k_runs=6), "k_runs_per_answer"),
        (dict(answers=ANSWERS[:2]), "n_reference_answers"),
        (dict(answers=[*ANSWERS[:2], Answer(id="a3", text="edited")]), "dataset_fingerprint"),
        (dict(answers=[*ANSWERS[:2], Answer(id="a9", text=ANSWERS[2].text)]), "dataset_fingerprint"),
    ],
)
def test_single_mismatch_names_the_field(overrides, field):
    mismatches = check_compatibility(_config(), _config(**overrides))
    assert any(m.startswith(field + ":") for m in mismatches), mismatches


def test_evaluator_name_mismatch():
    mismatches = check_compatibility(_config(), build_experiment_config(_Plain(), ANSWERS, 5))
    assert any(m.startswith("evaluator_name:") for m in mismatches)


def test_identity_value_change_is_a_mismatch():
    stored = _config()
    requested = _config().model_copy(
        update={"evaluator_identity": {**stored.evaluator_identity, "scorer_version": "2"}}
    )
    assert check_compatibility(stored, requested) == [
        "evaluator_identity.scorer_version: calibration has <withheld>, this run has '2'"
    ]


def test_identity_key_added_or_removed_is_a_mismatch():
    stored = _config()
    extra = stored.model_copy(update={"evaluator_identity": {**stored.evaluator_identity, "model": "m"}})
    assert "evaluator_identity.model: calibration has <absent>, this run has 'm'" in check_compatibility(stored, extra)
    assert "evaluator_identity.<stored key #1 withheld>: calibration has <withheld>, this run has <absent>" in check_compatibility(extra, stored)


def test_criteria_mismatch():
    requested = _config().model_copy(update={"criteria": ["understanding", "structure", "facts"]})
    assert any(m.startswith("criteria:") for m in check_compatibility(_config(), requested))


def test_all_mismatches_are_reported_together():
    requested = _config(k_runs=9, answers=ANSWERS[:2])
    fields = {m.split(":")[0] for m in check_compatibility(_config(), requested)}
    assert fields == {"k_runs_per_answer", "n_reference_answers", "dataset_fingerprint"}


def test_versions_and_provenance_are_never_compared():
    other = _config().model_copy(update={"harness_version": "9.9.9", "python_version": "2.7.18"})
    assert check_compatibility(_config(), other) == []


def test_seed_ignored_unless_exact_reproduction_requested():
    assert check_compatibility(_config(seed=1), _config(seed=2)) == []
    assert check_compatibility(_config(seed=1), _config(seed=2), compare_seed=False) == []


def test_seed_compared_on_request():
    assert check_compatibility(_config(seed=1), _config(seed=1), compare_seed=True) == []
    assert check_compatibility(_config(seed=1), _config(seed=2), compare_seed=True) == [
        "seed: calibration has 1, this run has 2"
    ]


def test_seed_compare_when_calibration_recorded_no_seed():
    assert check_compatibility(_config(seed=None), _config(seed=2), compare_seed=True) == [
        "seed: calibration has <absent>, this run has 2"
    ]


def test_seed_skipped_for_unseedable_evaluators():
    live = SuperKalamEvaluator.__new__(SuperKalamEvaluator)
    stored = build_experiment_config(live, ANSWERS, 5, seed=1)
    requested = build_experiment_config(live, ANSWERS, 5, seed=2)
    assert check_compatibility(stored, requested, compare_seed=True) == []


def test_legacy_calibration_is_always_incompatible():
    mismatches = check_compatibility(None, _config())
    assert len(mismatches) == 1 and "no experiment metadata" in mismatches[0]


def test_unsupported_newer_schema_version_rejected():
    data = _config().model_dump()
    data["schema_version"] = SCHEMA_VERSION + 1
    with pytest.raises(ValidationError, match="newer harness"):
        ExperimentConfig(**data)


# --- Calibration: recording, persistence, legacy files -----------------------

def _calibrated(**kwargs):
    kwargs.setdefault("seed", 11)
    return calibrate(FixtureEvaluator(seed=1), ANSWERS, k_runs=3, **kwargs)


def test_calibrate_records_experiment_metadata():
    cal = _calibrated()
    exp = cal.experiment
    assert exp is not None
    assert (exp.k_runs_per_answer, exp.n_reference_answers, exp.seed) == (3, 3, 11)
    assert exp.dataset_fingerprint == dataset_fingerprint(ANSWERS)
    assert exp.evaluator_identity == FixtureEvaluator().identity


def test_calibrate_without_seed_records_none():
    assert _calibrated(seed=None).experiment.seed is None


def test_metadata_round_trips_through_the_file(tmp_path):
    cal = _calibrated()
    path = tmp_path / "cal.json"
    cal.save(path)
    assert Calibration.load(path) == cal


def test_saved_file_contains_no_answer_text_or_paths(tmp_path):
    path = tmp_path / "cal.json"
    _calibrated().save(path)
    raw = path.read_text(encoding="utf-8")
    assert "answer text" not in raw and str(tmp_path) not in raw
    assert "a1" not in json.loads(raw)["experiment"]["dataset_fingerprint"]


def test_saved_file_is_reproducible_bytes(tmp_path):
    first, second = tmp_path / "1.json", tmp_path / "2.json"
    _calibrated().save(first)
    _calibrated().save(second)
    assert first.read_bytes() == second.read_bytes()  # no timestamp


def test_legacy_file_loads_with_no_experiment(tmp_path):
    legacy = _calibrated().model_dump()
    del legacy["experiment"]
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(legacy), encoding="utf-8")
    cal = Calibration.load(path)
    assert cal.experiment is None
    with pytest.raises(CalibrationIncompatible, match="no experiment metadata"):
        cal.ensure_compatible(_config())


def test_ensure_compatible_passes_for_matching_run():
    cal = _calibrated()
    cal.ensure_compatible(build_experiment_config(FixtureEvaluator(seed=99), ANSWERS, 3))


def test_ensure_compatible_lists_every_mismatch():
    cal = _calibrated()
    requested = build_experiment_config(FixtureEvaluator(), ANSWERS[:2], 7)
    with pytest.raises(CalibrationIncompatible) as exc:
        cal.ensure_compatible(requested)
    assert len(exc.value.mismatches) == 3
    for field in ("k_runs_per_answer", "n_reference_answers", "dataset_fingerprint"):
        assert field in str(exc.value)


def test_ensure_compatible_makes_no_evaluator_calls():
    class Counting(FixtureEvaluator):
        calls = 0

        def evaluate(self, answer):
            type(self).calls += 1
            return super().evaluate(answer)

    cal = calibrate(Counting(seed=1), ANSWERS, k_runs=3)
    assert Counting.calls == 9  # calibration itself: N x K, nothing extra for metadata
    cal.ensure_compatible(build_experiment_config(Counting(seed=1), ANSWERS, 3))
    with pytest.raises(CalibrationIncompatible):
        cal.ensure_compatible(build_experiment_config(Counting(seed=1), ANSWERS, 4))
    assert Counting.calls == 9


def test_experiment_must_agree_with_top_level_fields():
    data = _calibrated().model_dump()
    for field, value in (("k_runs_per_answer", 4), ("n_reference_answers", 2), ("evaluator_name", "other")):
        bad = {**data, field: value}
        with pytest.raises(ValidationError, match=f"disagrees with experiment.{field}"):
            Calibration(**bad)


def test_unknown_extra_fields_in_experiment_are_ignored(tmp_path):
    data = json.loads(_calibrated().model_dump_json())
    data["experiment"]["added_by_a_future_version"] = True
    path = tmp_path / "cal.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert Calibration.load(path).experiment is not None


def test_corrupt_experiment_block_is_a_clear_load_error(tmp_path):
    data = json.loads(_calibrated().model_dump_json())
    data["experiment"]["dataset_fingerprint"] = ""
    path = tmp_path / "cal.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid calibration file"):
        Calibration.load(path)


# --- Step 4: load hardening --------------------------------------------------

def _load_with(tmp_path, mutate):
    data = json.loads(_calibrated().model_dump_json())
    mutate(data["experiment"])
    path = tmp_path / "cal.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return Calibration.load(path)


@pytest.mark.parametrize("field, value", [
    ("seed", True),                  # must not load as seed 1
    ("seed", 1.0),
    ("seed", "5"),
    ("k_runs_per_answer", True),
    ("n_reference_answers", 3.0),
    ("schema_version", True),
    ("schema_version", "1"),
])
def test_experiment_integers_are_strict(tmp_path, field, value):
    with pytest.raises(ValueError, match="Invalid calibration file"):
        _load_with(tmp_path, lambda e: e.__setitem__(field, value))


def test_schema_version_is_required(tmp_path):
    with pytest.raises(ValueError, match="schema_version"):
        _load_with(tmp_path, lambda e: e.pop("schema_version"))


@pytest.mark.parametrize("bad", [
    "", "zzz", "v1:", "v1:abc", "1:" + "a" * 64, "v:" + "a" * 64,
    "v1:" + "A" * 64,            # uppercase hex
    "v1:" + "a" * 63, "v1:" + "a" * 65, "v1:" + "g" * 64,
    "v1:" + "a" * 64 + "\n",     # trailing newline must not slip through
])
def test_fingerprint_format_is_validated(tmp_path, bad):
    with pytest.raises(ValueError, match="Invalid calibration file"):
        _load_with(tmp_path, lambda e: e.__setitem__("dataset_fingerprint", bad))


def test_future_fingerprint_version_with_valid_digest_still_loads(tmp_path):
    cal = _load_with(tmp_path, lambda e: e.__setitem__("dataset_fingerprint", "v2:" + "a" * 64))
    assert cal.experiment.dataset_fingerprint.startswith("v2:")


def test_newer_schema_version_rejected_through_calibration_load(tmp_path):
    with pytest.raises(ValueError, match="newer harness"):
        _load_with(tmp_path, lambda e: e.__setitem__("schema_version", SCHEMA_VERSION + 1))


def test_valid_file_still_loads(tmp_path):
    assert _load_with(tmp_path, lambda e: None).experiment.seed == 11


# --- Step 4: identity sensitivity ---------------------------------------------

def _live():
    return SuperKalamEvaluator.__new__(SuperKalamEvaluator)  # no API key needed


@pytest.mark.parametrize("attr, value, key", [
    ("_MODEL", "claude-other-model", "model"),
    ("_PROMPT_TEMPLATE", "a different prompt {answer}", "prompt_sha256"),
    ("SUPERKALAM_4CRIT", {"understanding": "changed"}, "rubric_sha256"),
    ("_MAX_TOKENS", 999, "max_tokens"),
])
def test_live_identity_changes_with_each_input(monkeypatch, attr, value, key):
    from evalharness.evaluators import superkalam

    before = _live().identity
    monkeypatch.setattr(superkalam, attr, value)
    after = _live().identity
    assert {k for k in before if before[k] != after[k]} == {key}


@pytest.mark.parametrize("attr, value, key", [
    ("SCORER_VERSION", "2", "scorer_version"),
    ("_NOISE_SIGMA", 0.5, "noise_sigma"),
    ("SUPERKALAM_4CRIT", {"understanding": "changed"}, "rubric_sha256"),
])
def test_fixture_identity_changes_with_each_input(monkeypatch, attr, value, key):
    from evalharness.evaluators import fixture

    before = FixtureEvaluator(seed=1).identity
    monkeypatch.setattr(fixture, attr, value)
    after = FixtureEvaluator(seed=1).identity
    assert {k for k in before if before[k] != after[k]} == {key}


def test_identity_change_makes_a_stored_calibration_incompatible(monkeypatch):
    from evalharness.evaluators import fixture

    cal = _calibrated()
    monkeypatch.setattr(fixture, "_NOISE_SIGMA", 0.5)
    with pytest.raises(CalibrationIncompatible, match=r"evaluator_identity\.noise_sigma"):
        cal.ensure_compatible(build_experiment_config(FixtureEvaluator(), ANSWERS, 3))


def test_live_identity_is_stable_and_seed_independent():
    assert _live().identity == _live().identity
