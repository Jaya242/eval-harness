"""Pre-approval audit fixes: evaluator provenance validation, error stage/category rules,
a hardened exception helper, and registry metadata checks."""
import json
import re

import pytest
from pydantic import ValidationError

from tests.results_helpers import run_pipeline, write_legacy_calibration
from evalharness.calibration import Calibration
from evalharness.evaluators import get_evaluator
from evalharness.experiment import (
    MAX_IDENTITY_ENTRIES,
    build_experiment_config,
    check_evaluator_identity,
    check_evaluator_name,
    evaluator_identity,
)
from evalharness.perturbations.registry import ALL_PERTURBATIONS, validate_perturbations
from evalharness.results import (
    ALLOWED_CATEGORIES,
    ERROR_DESCRIPTIONS,
    MAX_CAUSE_HOPS,
    ErrorRecord,
    RunResults,
    build_results,
    error_record_from_exception,
)
from evalharness.types import ExpectedEffect


# --- 1. evaluator name and identity ------------------------------------------

REPORTED = [
    {"endpoint": "https://user:SECRETPASS@host/v1?api_key=ZZZ"},
    {"note": "/Users/jane/models/x"},
]
SECRETS = [
    {"api_key": "abc123"}, {"client_secret": "x"}, {"token": "x"}, {"password": "hunter2"},
    {"authorization": "x"}, {"model": "sk-ant-api03-AbCdEf"}, {"model": "ghp_abcdefghijklmnop"},
    {"model": "eyJhbGciOiJIUzI1NiJ9"}, {"model": "AKIAFAKETESTONLY"},
    {"model": "Abcdefghij1234567890Zz"},  # long opaque token
]
MALFORMED = [
    {"model": "-leading"}, {"model": "a" * 129}, {"model": "two  spaces"},
    {"model": "x=y"}, {"model": "a//b"}, {"model": "C:\\models\\x"}, {"model": "file://x"},
    {"model": "line\nbreak"}, {"model": "tab\t"}, {"model": "caf\u00e9"}, {"model": "1\n"},
    {"model": "../x"}, {"model": "/etc/passwd"}, {"model": "~/x"}, {"model": "host:8000"},
    {"Model": "x"},
    {"1model": "x"}, {"": "x"}, {"a" * 65: "x"}, {"model-name": "x"},
]


@pytest.mark.parametrize("identity", REPORTED + SECRETS + MALFORMED)
def test_bad_identity_is_rejected_and_never_echoed(identity):
    with pytest.raises(ValueError) as err:
        check_evaluator_identity(identity)
    for value in identity.values():
        if len(value) > 3:
            assert value not in str(err.value)


def test_too_many_entries_rejected():
    ok = {f"k{i}": "v" for i in range(MAX_IDENTITY_ENTRIES)}
    assert check_evaluator_identity(ok) == ok
    with pytest.raises(ValueError, match="more than"):
        check_evaluator_identity({**ok, "extra": "v"})


def test_non_dict_or_non_str_identity_rejected():
    for bad in ("x", ["a"], {"a": 1}, {1: "a"}, None):
        with pytest.raises(ValueError):
            check_evaluator_identity(bad)


def test_builtin_identities_are_valid():
    assert evaluator_identity(get_evaluator("fixture", seed=1))
    remote = type("Remote", (), {"name": "remote-style", "identity": {
        "model": "model-a", "prompt_sha256": "a" * 64, "rubric_sha256": "b" * 64,
        "max_tokens": "200", "temperature": "api-default",
    }})()
    assert evaluator_identity(remote) == remote.identity
    for name in ("fixture", "remote-style", "my-eval_2.1"):
        assert check_evaluator_name(name) == name


@pytest.mark.parametrize("name", [
    "", " ", "trailing ", "two  spaces", "https://x", "a/b", "C:\\x", "sk-abc123", "x" * 65, "-x", "a\nb",
    "Abcdefghij1234567890Zz",
])
def test_bad_evaluator_name_rejected(name):
    with pytest.raises(ValueError):
        check_evaluator_name(name)


def test_evaluator_with_reported_identity_cannot_build_a_config():
    class Custom:
        name = "custom"
        seedable = False
        identity = REPORTED[0]
    with pytest.raises(ValueError, match="Evaluator 'custom'.*endpoint") as err:
        build_experiment_config(Custom(), [], 3)
    assert "SECRETPASS" not in str(err.value)


def test_config_validation_does_not_echo_the_input():
    cfg = build_experiment_config(get_evaluator("fixture", seed=1), run_pipeline()["references"], 3)
    with pytest.raises(ValidationError) as err:
        type(cfg)(**{**cfg.model_dump(), "evaluator_identity": {"endpoint": "https://u:SECRETPASS@h"}})
    assert "SECRETPASS" not in str(err.value)


def test_structurally_invalid_stored_file_is_rejected_without_echo(tmp_path):
    # Style rules apply to new writes only (see test_identity_compat); a stored file
    # must still be well formed, and its text is not echoed when it is not.
    kwargs = run_pipeline()
    data = json.loads(kwargs["calibration"].model_dump_json())
    data["experiment"]["evaluator_identity"]["endpoint"] = "https://user:SECRETPASS@host\x1b[31m"
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Invalid calibration file") as err:
        Calibration.load(path)
    assert "SECRETPASS" not in str(err.value)


def test_results_file_with_bad_identity_is_rejected_without_echo():
    res = build_results(**run_pipeline())
    data = json.loads(res.to_json())
    data["experiment"]["evaluator_identity"]["note"] = "/Users/jane/models/x"
    with pytest.raises(ValidationError) as err:
        RunResults.from_json(json.dumps(data))
    assert "/Users/jane" not in str(err.value)


def test_existing_valid_calibration_files_still_load(tmp_path):
    kwargs = run_pipeline()
    path = tmp_path / "calibration.json"
    path.write_text(kwargs["calibration"].model_dump_json())
    assert Calibration.load(path).experiment == kwargs["calibration"].experiment
    # A legacy file (no experiment metadata) is unaffected.
    legacy = json.loads(kwargs["calibration"].model_dump_json())
    del legacy["experiment"]
    path.write_text(json.dumps(legacy))
    assert Calibration.load(path).experiment is None


def test_legacy_format_calibration_file_still_loads_unchanged(tmp_path):
    """The same guarantee as in test_identity_compat, from this module's angle: loading a legacy-format
    file neither raises nor invents experiment metadata. Built in ``tmp_path``, never read from the repository
    root (git-ignored, so absent from a fresh clone; the old version passed vacuously there)."""
    path = write_legacy_calibration(tmp_path / "calibration.json")
    before = path.read_bytes()
    cal = Calibration.load(path)
    assert cal.experiment is None and cal.k_runs_per_answer >= 2
    assert path.read_bytes() == before  # loading never rewrites the file


# --- 2. stage / category -------------------------------------------------------

def _record(stage, category):
    variant = stage != "reference_scoring"
    return ErrorRecord(
        stage=stage, category=category, type="X", description=ERROR_DESCRIPTIONS[category],
        reference_id="r1", perturbation="p" if variant else None,
        variant_id="r1::p" if variant else None,
    )


ALL_STAGES = ("reference_scoring", "variant_scoring", "perturbation_apply")
ALL_CATEGORIES = tuple(ERROR_DESCRIPTIONS)


@pytest.mark.parametrize("stage", ALL_STAGES)
@pytest.mark.parametrize("category", ALL_CATEGORIES)
def test_stage_category_matrix(stage, category):
    if category in ALLOWED_CATEGORIES[stage]:
        assert _record(stage, category).category == category
    else:
        with pytest.raises(ValidationError, match="cannot have category"):
            _record(stage, category)


def test_unexpected_error_is_allowed_at_every_stage():
    for stage in ALL_STAGES:
        assert _record(stage, "unexpected_error")


def test_perturbation_failed_only_at_perturbation_apply():
    assert _record("perturbation_apply", "perturbation_failed")
    for stage in ("reference_scoring", "variant_scoring"):
        with pytest.raises(ValidationError):
            _record(stage, "perturbation_failed")


def test_evaluator_categories_never_at_perturbation_apply():
    for category in ("evaluator_raised", "invalid_evaluator_output"):
        with pytest.raises(ValidationError):
            _record("perturbation_apply", category)


def test_incoherent_pair_in_a_results_file_is_rejected():
    kwargs = run_pipeline(fail_variant=(run_pipeline()["references"][0].id, "paraphrase"))
    res = build_results(**kwargs)
    data = json.loads(res.to_json())
    data["errors"][0]["category"] = "perturbation_failed"
    data["errors"][0]["description"] = ERROR_DESCRIPTIONS["perturbation_failed"]
    with pytest.raises(ValidationError, match="cannot have category"):
        RunResults.from_json(json.dumps(data))


def test_helper_always_produces_an_allowed_pair():
    excs = [RuntimeError("x"), ValueError("x"), KeyError("x"), OSError("x"), SystemExit(1)]
    try:
        raise RuntimeError("w") from ConnectionError("c")
    except RuntimeError as wrapped:
        excs.append(wrapped)
    for stage in ALL_STAGES:
        for exc in excs:
            rec = error_record_from_exception(exc, stage=stage, reference_id="r1",
                                              perturbation=None if stage == "reference_scoring" else "p")
            assert rec.category in ALLOWED_CATEGORIES[stage]


# --- 3. hostile exceptions -----------------------------------------------------

def _make(name):
    return type(name, (Exception,), {})


class _RaisingCause(Exception):
    @property
    def __cause__(self):
        raise RuntimeError("CANARY cause access")

    @__cause__.setter
    def __cause__(self, value):
        pass


class _BadNameMeta(type):
    @property
    def __name__(cls):
        raise RuntimeError("CANARY name access")


class _NonStrNameMeta(type):
    @property
    def __name__(cls):
        return 42


class _LyingClass(Exception):
    @property
    def __class__(self):
        raise RuntimeError("CANARY class access")


class _BadStr(Exception):
    def __str__(self):
        raise AssertionError("message must never be read")

    __repr__ = __str__


def _rec(exc, **kw):
    return error_record_from_exception(exc, stage="variant_scoring", reference_id="r1",
                                       perturbation="p", **kw)


HOSTILE = {
    "raising_cause": lambda: _RaisingCause("CANARY"),
    "raising_name": lambda: _BadNameMeta("M", (Exception,), {})("CANARY"),
    "non_str_name": lambda: _NonStrNameMeta("N", (Exception,), {})("CANARY"),
    "raising_str_repr": lambda: _BadStr("CANARY"),
    "spaces_in_name": lambda: _make("Name With Spaces")("CANARY"),
    "newline_in_name": lambda: _make("bad\nname")("CANARY"),
    "trailing_newline": lambda: _make("trailing\n")("CANARY"),
    "non_ascii_name": lambda: _make("\u00e9rror")("CANARY"),
    "long_name": lambda: _make("X" * 101)("CANARY"),
    "keyboard_interrupt": lambda: KeyboardInterrupt("CANARY"),
    "system_exit": lambda: SystemExit("CANARY"),
    "none": lambda: None,
    "string": lambda: "CANARY",
    "int": lambda: 42,
}


@pytest.mark.parametrize("make", HOSTILE.values(), ids=HOSTILE.keys())
def test_helper_survives_hostile_input(make):
    rec = _rec(make())
    assert re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]{0,99}", rec.type)
    assert "CANARY" not in rec.model_dump_json()
    assert rec.category in ALLOWED_CATEGORIES["variant_scoring"]


def test_malformed_class_names_fall_back_to_exception():
    for name in ("Name With Spaces", "bad\nname", "trailing\n", "\u00e9rror", "X" * 101):
        assert _rec(_make(name)("m")).type == "Exception"
    assert _rec(_NonStrNameMeta("N", (Exception,), {})("m")).type == "Exception"
    assert _rec(_BadNameMeta("M", (Exception,), {})("m")).type == "Exception"


def test_ordinary_class_names_are_kept():
    assert _rec(ConnectionError("m")).type == "ConnectionError"
    assert _rec(_make("Mod.Inner_1")("m")).type == "Mod.Inner_1"


def test_raising_cause_access_is_treated_as_no_cause():
    rec = _rec(_RaisingCause("m"))
    assert rec.type == "_RaisingCause" and rec.category == "unexpected_error"


def test_cause_that_raises_partway_stops_there():
    outer = RuntimeError("outer")
    outer.__cause__ = _RaisingCause("mid")
    rec = _rec(outer)
    assert rec.type == "_RaisingCause" and rec.category == "evaluator_raised"


def test_cause_chain_is_bounded_and_documented():
    head = prev = ValueError("0")
    for i in range(1, 100):
        nxt = _make(f"E{i}")("x")
        prev.__cause__ = nxt
        prev = nxt
    assert _rec(head).type == f"E{MAX_CAUSE_HOPS}"
    assert "20" in error_record_from_exception.__doc__
    assert MAX_CAUSE_HOPS == 20


def test_cause_cycles_terminate():
    a, b = _make("A")("a"), _make("B")("b")
    a.__cause__, b.__cause__ = b, a
    assert _rec(a).type in ("A", "B")
    selfish = _make("S")("s")
    selfish.__cause__ = selfish
    assert _rec(selfish).type == "S"


def test_non_exception_cause_is_ignored():
    class Weird(RuntimeError):
        @property
        def __cause__(self):
            return "not an exception"
        @__cause__.setter
        def __cause__(self, v):
            pass
    rec = _rec(Weird("m"))
    assert rec.type == "Weird" and rec.category == "unexpected_error"


def test_bad_caller_arguments_still_raise():
    with pytest.raises(ValueError):
        error_record_from_exception(ValueError("x"), stage="variant_scoring", reference_id="r1")
    with pytest.raises(ValueError):
        error_record_from_exception(ValueError("x"), stage="nonsense", reference_id="r1")


# --- 4. registry metadata --------------------------------------------------------

class _Ok:
    name = "ok"
    expected_effect = ExpectedEffect.PRESERVE
    target_criterion = None
    expected_direction = None

    def apply(self, answer, seed=0):
        raise AssertionError("must not be called")


def test_registered_perturbations_validate():
    validate_perturbations(ALL_PERTURBATIONS)
    validate_perturbations([_Ok()])


def test_missing_attributes_are_named_with_the_perturbation():
    class NoMeta:
        name = "no_meta"
        def apply(self, answer, seed=0): ...

    with pytest.raises(ValueError) as err:
        validate_perturbations([_Ok(), NoMeta()])
    msg = str(err.value)
    assert "'no_meta'" in msg and "NoMeta" in msg
    for attr in ("expected_effect", "target_criterion", "expected_direction"):
        assert attr in msg
    assert "class-level" in msg and "'ok'" not in msg


def test_only_the_missing_attributes_are_listed():
    class Partial:
        name = "partial"
        expected_effect = ExpectedEffect.MUTATE
        target_criterion = "facts"
        def apply(self, answer, seed=0): ...

    with pytest.raises(ValueError) as err:
        validate_perturbations([Partial()])
    msg = str(err.value)
    assert "missing expected_direction" in msg and "missing expected_effect" not in msg


def test_every_offender_is_reported():
    class A:
        name = "a"
    class B:
        name = "b"
    with pytest.raises(ValueError) as err:
        validate_perturbations([A(), B()])
    assert "'a'" in str(err.value) and "'b'" in str(err.value)


def test_nameless_perturbation_is_identified_by_class():
    class Anonymous:
        pass
    with pytest.raises(ValueError, match="Anonymous"):
        validate_perturbations([Anonymous()])


def test_invalid_expected_effect_is_rejected_not_silently_dropped():
    class Wrong(_Ok):
        name = "wrong"
        expected_effect = "preserve"  # a string, not an ExpectedEffect
    with pytest.raises(ValueError, match="'wrong'.*not an ExpectedEffect"):
        validate_perturbations([Wrong()])


def test_import_time_registry_check_names_the_plugin(monkeypatch):
    """The module-level check runs on import: simulate a broken registration by reload."""
    import importlib
    import evalharness.perturbations.registry as registry

    class Broken:
        name = "broken_plugin"
        def apply(self, answer, seed=0): ...

    monkeypatch.setattr(registry, "ALL_PERTURBATIONS", [*ALL_PERTURBATIONS, Broken()])
    try:
        with pytest.raises(ValueError, match="broken_plugin"):
            registry.validate_perturbations(registry.ALL_PERTURBATIONS)
    finally:
        monkeypatch.undo()
        importlib.reload(registry)


def test_field_type_errors_do_not_echo_evaluator_text():
    cfg = build_experiment_config(get_evaluator("fixture", seed=1), run_pipeline()["references"], 3)
    for field, bad in (("evaluator_identity", ["https://u:SECRETPASS@h"]),
                       ("evaluator_name", ["SECRETPASS"])):
        with pytest.raises(ValidationError) as err:
            type(cfg)(**{**cfg.model_dump(), field: bad})
        assert "SECRETPASS" not in str(err.value)
