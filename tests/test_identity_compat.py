"""Evaluator provenance policy: strict for anything newly written, structural-only for
calibration files loaded from earlier runs, and no stored text echoed in messages."""
import io
import json
import os

import pytest
from pydantic import ValidationError
from rich.console import Console

import evalharness.cli as cli
from tests.results_helpers import run_pipeline, write_legacy_calibration
from evalharness.calibration import Calibration, CalibrationIncompatible
from evalharness.experiment import (
    ExperimentConfig,
    check_compatibility,
    check_evaluator_identity,
    check_evaluator_name,
    validate_experiment_strict,
)
from evalharness.results import RunResults, build_results

# --- what the strict rules accept ---------------------------------------------

LEGITIMATE = {
    "openai": {"model": "gpt-4o-2024-08-06", "temperature": "0.0"},
    "bedrock": {"model": "anthropic.claude-3-5-sonnet-20241022-v2:0"},
    "bedrock inference profile": {"model": "us.anthropic.claude-3-haiku-20240307-v1:0"},
    "ollama tag": {"model": "llama3.1:8b-instruct-q4_K_M"},
    "hugging face repo": {"model": "meta-llama/Llama-3.1-8B-Instruct"},
    "router path": {"model": "openrouter/anthropic/claude-3.5-sonnet"},
    "git sha": {"git_commit": "a1b2c3d"},
    "git describe": {"version": "v1.2.3-4-gabcdef0"},
    "semver build": {"version": "1.2.3+build.5"},
    "relative prompt file": {"prompt_template": "prompts/judge_v3.txt"},
    "bare prompt file": {"prompt_template": "judge_prompt_v3.txt"},
    "sha1 upper": {"commit": "A" * 40},
    "sha1 lower": {"commit": "a" * 40},
    "sha256 upper": {"digest": "AB12" * 16},
    "sha256 prefixed": {"prompt_digest": "sha256:" + "a" * 64},
    "negative int": {"logit_bias": "-1"},
    "negative float": {"offset": "-0.25"},
    "exponent": {"temperature": "1e-05"},
    "iso timestamp": {"snapshot": "2024-10-22T00:00:00Z"},
    "descriptive label": {"mode": "api default", "note": "greedy decoding"},
    "empty value": {"system_prompt": ""},
    "long lowercase slug": {"model": "claudesonnet4620250929claude"},
    "token_budget": {"token_budget": "200"},
    "rubric_key": {"rubric_key": "v2"},
    "cache_key": {"cache_key": "v1"},
    "max_tokens": {"max_tokens": "200"},
    "tokenizer": {"tokenizer": "cl100k_base"},
    "author": {"author": "team-a"},
    "private_set": {"private_set": "v1"},
    "key_version": {"key_version": "3"},
}


@pytest.mark.parametrize("identity", LEGITIMATE.values(), ids=LEGITIMATE.keys())
def test_legitimate_metadata_is_accepted(identity):
    assert check_evaluator_identity(identity) == identity


def test_builtin_identities_are_valid():
    from evalharness.evaluators import get_evaluator
    from evalharness.experiment import evaluator_identity
    assert evaluator_identity(get_evaluator("fixture", seed=1))
    for name in ("fixture", "remote-style", "σ-judge", "My Judge v2", "my-eval_2.1"):
        assert check_evaluator_name(name) == name


UNSAFE = {
    "url with userinfo": {"endpoint": "https://user:SECRETPASS@host/v1?api_key=ZZZ"},
    "plain url": {"endpoint": "https://api.example.com/v1"},
    "scheme-less double slash": {"endpoint": "//host/path"},
    "absolute path": {"note": "/Users/jane/models/x"},
    "home path": {"note": "~/models/x"},
    "parent path": {"note": "../../etc/passwd"},
    "embedded parent": {"note": "a/../b"},
    "windows path": {"note": "C:\\Users\\jane"},
    "host and port": {"endpoint": "localhost:8000"},
    "key=value": {"note": "api_key=ZZZ"},
    "query string": {"note": "x?y=1"},
    "bearer": {"note": "Bearer abc"},
    "basic": {"note": "Basic abc"},
    "sk prefix": {"model": "sk-ant-api03-AbCdEf"},
    "github token": {"model": "ghp_abcdefghijklmnop"},
    "jwt": {"model": "eyJhbGciOiJIUzI1NiJ9"},
    "aws id": {"model": "AKIAFAKETESTONLY"},
    "opaque mixed": {"model": "Abcdefghij1234567890Zz"},
    "base64url token": {"prompt_digest": "n4bQgYhMfWWaL-qgxVrQFaO_TxsrC4Is0V1sFbDwCgg"},
    "api_key": {"api_key": "x"}, "secret_key": {"secret_key": "x"},
    "access_token": {"access_token": "x"}, "token": {"token": "x"}, "key": {"key": "x"},
    "client_secret": {"client_secret": "x"}, "password": {"password": "x"},
    "authorization": {"authorization": "x"}, "auth": {"auth": "x"},
    "private_key": {"private_key": "x"}, "cookie": {"session_cookie": "x"},
    "negative with text": {"model": "-leading"},
    "control char": {"model": "a\nb"}, "trailing newline": {"model": "1\n"},
    "too long": {"model": "a" * 129},
    "too many words": {"note": " ".join(["w"] * 9)},
    "double space": {"note": "a  b"},
    "non-ascii value": {"note": "caf\u00e9"},
    "uppercase key": {"Model": "x"}, "camel key": {"maxTokens": "1"}, "dotted key": {"a.b": "1"},
}


@pytest.mark.parametrize("identity", UNSAFE.values(), ids=UNSAFE.keys())
def test_unsafe_metadata_is_rejected_without_echo(identity):
    with pytest.raises(ValueError) as err:
        check_evaluator_identity(identity)
    for value in identity.values():
        if len(value) > 3:
            assert value not in str(err.value)


# --- stored calibration files load leniently ------------------------------------

def _kwargs():
    return run_pipeline()


def _stored_file(tmp_path, name, identity, **experiment_changes):
    """A calibration file as an earlier run could have written it."""
    cal = _kwargs()["calibration"]
    data = json.loads(cal.model_dump_json())
    data["evaluator_name"] = name
    data["experiment"]["evaluator_name"] = name
    data["experiment"]["evaluator_identity"] = identity
    data["experiment"].update(experiment_changes)
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


LEGACY = {
    **{k: ("judge", v) for k, v in LEGITIMATE.items()},
    "url endpoint": ("judge", {"endpoint": "https://api.example.com/v1"}),
    "absolute path": ("judge", {"note": "/Users/jane/models/x"}),
    "camelCase key": ("judge", {"maxTokens": "200"}),
    "credential key": ("judge", {"api_key": "x"}),
    "spaced name": ("My Judge / v2 (prod)", {"model": "gpt-4o"}),
    "unicode value": ("judge", {"note": "caf\u00e9"}),
    "33 entries": ("judge", {f"k{i}": "v" for i in range(33)}),
    "128 entries": ("judge", {f"k{i}": "v" for i in range(128)}),
    "long value": ("judge", {"prompt": "x" * 512}),
}


@pytest.mark.parametrize("name,identity", LEGACY.values(), ids=LEGACY.keys())
def test_realistic_stored_identities_still_load(tmp_path, name, identity):
    cal = Calibration.load(_stored_file(tmp_path, name, identity))
    assert cal.experiment.evaluator_identity == identity
    assert cal.evaluator_name == name


STRUCTURALLY_BAD = {
    "non-dict identity": {"evaluator_identity": ["a"]},
    "non-str value": {"evaluator_identity": {"a": 1}},
    "129 entries": {"evaluator_identity": {f"k{i}": "v" for i in range(129)}},
    "value over 512": {"evaluator_identity": {"a": "x" * 513}},
    "key over 128": {"evaluator_identity": {"k" * 129: "v"}},
    "empty key": {"evaluator_identity": {"": "v"}},
    "control char in value": {"evaluator_identity": {"a": "x\x1b[31m"}},
    "control char in key": {"evaluator_identity": {"a\n": "x"}},
}


@pytest.mark.parametrize("changes", STRUCTURALLY_BAD.values(), ids=STRUCTURALLY_BAD.keys())
def test_stored_files_keep_structural_validation(tmp_path, changes):
    with pytest.raises(ValueError, match="Invalid calibration file"):
        Calibration.load(_stored_file(tmp_path, "judge", {}, **changes))


@pytest.mark.parametrize("name", ["", "   ", "x" * 257, "a\nb", "a\x1b[31m"])
def test_stored_name_is_structurally_bounded(tmp_path, name):
    with pytest.raises(ValueError, match="Invalid calibration file"):
        Calibration.load(_stored_file(tmp_path, name, {}))


@pytest.mark.parametrize("name", ["x" * 256, "[bold]x[/bold]", "https://not.a.name/x", "a  b "])
def test_legacy_name_loads_if_bounded(tmp_path, name):
    assert Calibration.load(_stored_file(tmp_path, name, {})).evaluator_name == name


def test_file_without_experiment_and_odd_name_loads(tmp_path):
    data = json.loads(_kwargs()["calibration"].model_dump_json())
    del data["experiment"]
    data["evaluator_name"] = "https://u:SECRETPASS@h/x  (old)"
    path = tmp_path / "c.json"
    path.write_text(json.dumps(data))
    cal = Calibration.load(path)
    assert cal.experiment is None


def test_loading_does_not_loosen_direct_construction():
    cal = _kwargs()["calibration"]
    data = json.loads(cal.model_dump_json())
    data["experiment"]["evaluator_identity"] = {"endpoint": "https://api.example.com"}
    with pytest.raises(ValidationError):
        Calibration.model_validate(data)  # no stored-file context: strict
    with pytest.raises(ValidationError):
        ExperimentConfig(**data["experiment"])


def test_legacy_format_calibration_file_still_loads(tmp_path):
    """A calibration file in the original format (no experiment metadata, like an early local
    ``calibration.json``) still loads. Built in ``tmp_path``: the repository's own file is git-ignored."""
    path = write_legacy_calibration(tmp_path / "calibration.json")
    assert Calibration.load(path).experiment is None


# --- comparison is exact and leaks nothing ----------------------------------------

def test_stored_identity_equal_to_new_strict_config_is_compatible(tmp_path):
    kwargs = _kwargs()
    requested = kwargs["experiment"]
    stored = Calibration.load(_stored_file(
        tmp_path, requested.evaluator_name, requested.evaluator_identity,
        seed=requested.seed,
    ))
    assert check_compatibility(stored.experiment, requested) == []
    stored.ensure_compatible(requested)  # does not raise


def test_any_identity_difference_is_a_mismatch(tmp_path):
    requested = _kwargs()["experiment"]
    changed = {**requested.evaluator_identity, "scorer_version": "0"}
    stored = Calibration.load(_stored_file(tmp_path, requested.evaluator_name, changed))
    mismatches = check_compatibility(stored.experiment, requested)
    assert len(mismatches) == 1 and "scorer_version" in mismatches[0]
    extra = {**requested.evaluator_identity, "extra": "1"}
    stored = Calibration.load(_stored_file(tmp_path, requested.evaluator_name, extra))
    extra_mismatch = check_compatibility(stored.experiment, requested)
    assert any("withheld" in m for m in extra_mismatch) and not any("extra" in m for m in extra_mismatch)
    with pytest.raises(CalibrationIncompatible):
        stored.ensure_compatible(requested)


def test_legacy_identity_never_matches_by_loosening(tmp_path):
    """A stored identity that only the lenient loader accepts can never equal a strict one."""
    requested = _kwargs()["experiment"]
    stored = Calibration.load(_stored_file(
        tmp_path, requested.evaluator_name, {"endpoint": "https://api.example.com/v1"}))
    assert check_compatibility(stored.experiment, requested)


LEAKY = {
    "url": {"endpoint": "https://user:SECRETPASS@host/v1?api_key=ZZZ"},
    "path": {"note": "/Users/jane/models/x"},
    "secret value under a good key": {"model": "sk-ant-api03-SECRETPASS"},
    "secret key name": {"SECRETPASS_key": "v"},
}


@pytest.mark.parametrize("identity", LEAKY.values(), ids=LEAKY.keys())
def test_incompatibility_message_never_echoes_stored_values(tmp_path, identity):
    requested = _kwargs()["experiment"]
    stored = Calibration.load(_stored_file(tmp_path, "SECRETPASS-judge/x", identity,
                                           criteria=["SECRETPASS"]))
    with pytest.raises(CalibrationIncompatible) as err:
        stored.ensure_compatible(requested)
    text = str(err.value) + " ".join(err.value.mismatches)
    for needle in ("SECRETPASS", "/Users/jane", "api_key=ZZZ", "https://"):
        assert needle not in text
    assert "withheld" in text


def test_stored_values_are_never_shown_even_if_they_would_pass_validation(tmp_path):
    requested = _kwargs()["experiment"]
    stored = Calibration.load(_stored_file(
        tmp_path, "Jane Doe", {"model": "gpt-4o-2024-08-06", "owner": "jane doe"}))
    text = " ".join(check_compatibility(stored.experiment, requested))
    assert "gpt-4o-2024-08-06" not in text and "Jane Doe" not in text and "jane doe" not in text
    assert "owner" not in text and "withheld" in text


def test_cli_reports_incompatibility_without_stored_text(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    cal_path = _stored_file(tmp_path, "judge", {"endpoint": "https://user:SECRETPASS@host/v1"})
    result = CliRunner().invoke(cli.app, [
        "run", "--demo", "--calibration-path", str(cal_path), "--report", str(tmp_path / "out"),
        "--seed", "1",
    ])
    assert result.exit_code == 1
    assert "incompatible" in result.output and "withheld" in result.output
    assert "SECRETPASS" not in result.output and "user:" not in result.output


def test_terminal_display_escapes_stored_names(tmp_path, monkeypatch):
    buffer = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=buffer, force_terminal=True, width=200))
    cal = Calibration.load(_stored_file(tmp_path, "[bold red]boom[/bold red]", {}))
    cli._echo_calibration(cal)
    out = buffer.getvalue()
    assert "[bold red]boom[/bold red]" in out.replace("\x1b[1m", "").replace("\x1b[0m", "")
    assert "\x1b[1;31m" not in out  # the name did not switch the style on


# --- saving is a write: strict --------------------------------------------------------

def test_save_rejects_a_loaded_nonconforming_calibration(tmp_path):
    cal = Calibration.load(_stored_file(tmp_path, "judge", {"endpoint": "https://api.example.com"}))
    target = tmp_path / "copy.json"
    with pytest.raises(ValueError, match="identity"):
        cal.save(target)
    with pytest.raises(ValueError):
        cal.save(target, overwrite=True)
    assert os.listdir(tmp_path) == ["calibration.json"]  # nothing written, no temp file left


def test_save_rejects_a_nonconforming_name_even_without_experiment(tmp_path):
    data = json.loads(_kwargs()["calibration"].model_dump_json())
    del data["experiment"]
    data["evaluator_name"] = "https://u:SECRETPASS@h/x"
    path = tmp_path / "c.json"
    path.write_text(json.dumps(data))
    cal = Calibration.load(path)
    with pytest.raises(ValueError) as err:
        cal.save(tmp_path / "out.json")
    assert "SECRETPASS" not in str(err.value) and not (tmp_path / "out.json").exists()


def test_save_cannot_be_bypassed_by_copy_or_mutation(tmp_path):
    cal = _kwargs()["calibration"]
    bad_experiment = cal.experiment.model_copy(update={"evaluator_identity": {"note": "/Users/jane"}})
    with pytest.raises(ValueError):
        cal.model_copy(update={"experiment": bad_experiment}).save(tmp_path / "a.json")
    cal.experiment.evaluator_identity["api_key"] = "x"  # mutate in place
    with pytest.raises(ValueError):
        cal.save(tmp_path / "b.json")
    assert os.listdir(tmp_path) == []


def test_save_still_works_for_valid_calibrations(tmp_path):
    cal = _kwargs()["calibration"]
    cal.save(tmp_path / "ok.json")
    assert Calibration.load(tmp_path / "ok.json") == cal


# --- results stay strict -----------------------------------------------------------------

def test_results_cannot_embed_a_nonconforming_loaded_experiment(tmp_path):
    kwargs = _kwargs()
    loaded = Calibration.load(_stored_file(tmp_path, "judge", {"endpoint": "https://api.example.com"}))
    with pytest.raises(ValueError, match="identity"):
        build_results(**{**kwargs, "experiment": loaded.experiment})


def test_results_load_is_strict(tmp_path):
    res = build_results(**_kwargs())
    data = json.loads(res.to_json())
    data["experiment"]["evaluator_identity"]["endpoint"] = "https://user:SECRETPASS@h"
    with pytest.raises(ValidationError) as err:
        RunResults.from_json(json.dumps(data))
    assert "SECRETPASS" not in str(err.value)


def test_validate_experiment_strict_accepts_built_configs():
    validate_experiment_strict(_kwargs()["experiment"])


def test_results_model_rejects_an_embedded_lenient_experiment_instance(tmp_path):
    """Pydantic does not re-validate an ExperimentConfig instance passed in; RunResults must."""
    good = build_results(**_kwargs())
    loaded = Calibration.load(_stored_file(tmp_path, "judge", {"note": "/Users/jane/models/x"}))
    fields = {name: getattr(good, name) for name in type(good).model_fields}
    fields["experiment"] = loaded.experiment
    with pytest.raises(ValidationError, match="identity"):
        RunResults(**fields)
