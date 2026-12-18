"""Tests for the skill's read-only preflight script (scripts/preflight.py).

No test makes a network or evaluator call. Most call the script's check functions directly
(with the child-process helper faked); a few run the real script end to end from a
working directory outside the skill, against the real CLI and the offline fixture.
"""
from __future__ import annotations

import builtins
import hashlib
import importlib.util
import io
import os
import shutil
import stat
import subprocess
import sys
import venv
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.name != "posix", reason="uses POSIX permissions and venv layout")

SCRIPT = (Path(__file__).resolve().parents[1] / "skills" / "llm-evaluator-reliability-engineer"
          / "scripts" / "preflight.py")
CANARY = "CANARY-key-9f3a1c-do-not-print"
SECRET_VAR = "EVAL_JUDGE_API_KEY"  # a credential-like variable: preflight must never read or print it

_spec = importlib.util.spec_from_file_location("skill_preflight", SCRIPT)
pf = importlib.util.module_from_spec(_spec)
_previous_flag, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # no __pycache__ in the skill
try:
    _spec.loader.exec_module(pf)
finally:
    sys.dont_write_bytecode = _previous_flag

FULL_HELP = "run calibrate " + " ".join(pf.RUN_FLAGS + pf.CALIBRATE_FLAGS)
is_root = hasattr(os, "geteuid") and os.geteuid() == 0


def fake_child(*args, **kwargs):
    if args[:1] == ("-c",):
        return (0, "12\n") if "load_demo_answers" in args[1] else (0, "0.1.0\n")
    return 0, FULL_HELP


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(pf, "_child", fake_child)
    monkeypatch.delenv(SECRET_VAR, raising=False)


def levels(findings, level):
    return [m for lv, m in findings if lv == level]


def has(findings, level, text):
    return any(text in m for m in levels(findings, level))


def run_script(args, cwd, *, key=None, extra_env=None, python=None):
    env = {k: v for k, v in os.environ.items() if k != SECRET_VAR}
    if key is not None:
        env[SECRET_VAR] = key
    env.update(extra_env or {})
    return subprocess.run([python or sys.executable, str(SCRIPT), *args], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=180)


def snapshot(root: Path):
    state = {}
    for p in [root, *sorted(root.rglob("*"))]:
        st = p.lstat()
        digest = (hashlib.sha256(p.read_bytes()).hexdigest()
                  if stat.S_ISREG(st.st_mode) else None)
        state[str(p.relative_to(root))] = (stat.S_IFMT(st.st_mode), st.st_size, st.st_mtime_ns, digest)
    return state


def answers(tmp_path, **files):
    d = tmp_path / "answers"
    d.mkdir()
    for name, content in files.items():
        (d / name).write_bytes(content if isinstance(content, bytes) else content.encode())
    return d


# --- python and package -----------------------------------------------------------------------

def test_python_version_gate():
    assert levels(pf.check_python((3, 9, 18)), pf.FAIL)
    assert levels(pf.check_python((3, 10, 0)), pf.PASS)
    assert levels(pf.check_python((3, 14, 7)), pf.PASS)
    assert "not a claim" in levels(pf.check_python((3, 12, 1)), pf.PASS)[0]  # declared, not tested


def test_package_missing_in_interpreter_without_it(tmp_path):
    """A real second interpreter that does not have evalharness: FAIL, and nothing is installed."""
    env_dir = tmp_path / "bare"
    venv.EnvBuilder(with_pip=False, clear=False, symlinks=True).create(env_dir)
    python = env_dir / "bin" / "python"
    before = snapshot(env_dir)
    out = run_script(["--demo"], tmp_path, python=str(python))
    assert out.returncode == 1
    assert "[FAIL] evalharness is not installed" in out.stdout
    assert "Ask the user before installing" in out.stdout
    assert "--help` failed" not in out.stdout  # CLI checks are skipped when the package is absent
    assert snapshot(env_dir) == before


def test_package_check_reports_installed_version(monkeypatch):
    monkeypatch.setattr(pf, "_child", lambda *a, **k: (0, "0.1.0\n"))
    findings, installed = pf.check_package()
    assert installed and has(findings, pf.PASS, "evalharness 0.1.0 is installed")
    monkeypatch.setattr(pf, "_child", lambda *a, **k: (0, "weird version; rm -rf\n"))
    assert has(pf.check_package()[0], pf.PASS, "unknown version")  # never echoes odd metadata


def test_cli_missing_command_flag_is_a_failure(monkeypatch):
    help_without_seed = FULL_HELP.replace("--seed", "")
    monkeypatch.setattr(pf, "_child", lambda *a, **k: (0, help_without_seed))
    findings = pf.check_cli()
    assert has(findings, pf.FAIL, "--seed")
    assert not levels(findings, pf.PASS)


def test_cli_help_failure_is_a_failure_without_dumping_output(monkeypatch):
    monkeypatch.setattr(pf, "_child", lambda *a, **k: (1, "Traceback ... SECRET-IN-TRACE"))
    findings = pf.check_cli()
    assert has(findings, pf.FAIL, "failed (exit 1)")
    assert "SECRET-IN-TRACE" not in " ".join(m for _, m in findings)


def test_cli_ok_with_real_cli():
    findings = pf.check_cli()
    assert not levels(findings, pf.FAIL), findings
    assert sum("lists all" in m for m in levels(findings, pf.PASS)) == 2


# --- evaluator and API key ---------------------------------------------------------------------

def test_unsupported_evaluator_fails_and_mentions_approval():
    findings = pf.check_evaluator("gpt-judge", demo=False)
    assert has(findings, pf.FAIL, "Unsupported evaluator 'gpt-judge'")
    assert "approval" in levels(findings, pf.FAIL)[0]


def test_hostile_evaluator_name_is_escaped():
    findings = pf.check_evaluator("x\x1b[31m\nINJECT", demo=False)
    text = " ".join(m for _, m in findings)
    assert "\x1b" not in text and "\n" not in text


def test_fixture_needs_no_credentials_and_is_not_a_check_of_the_users_evaluator():
    findings = pf.check_evaluator("fixture", demo=False)
    assert not levels(findings, pf.FAIL)
    assert "not the user's evaluator" in levels(findings, pf.PASS)[0]


def test_demo_overrides_evaluator_with_a_warning():
    findings = pf.check_evaluator("my-judge", demo=True)
    assert has(findings, pf.WARN, "--demo overrides")
    assert not levels(findings, pf.FAIL)


def test_only_the_fixture_evaluator_is_supported():
    assert pf.SUPPORTED_EVALUATORS == ("fixture",)
    findings = pf.check_evaluator("my-judge", demo=False)
    assert has(findings, pf.FAIL, "Unsupported evaluator") and "approval" in " ".join(m for _, m in findings)


def test_the_environment_is_never_read(monkeypatch):
    class Unreadable(dict):
        def _no(self, *a, **k):
            raise AssertionError("preflight read the environment")
        __getitem__ = get = items = values = pop = setdefault = copy = _no

        def __iter__(self):
            raise AssertionError("preflight iterated the environment")

    monkeypatch.setattr(os, "environ", Unreadable({SECRET_VAR: CANARY}))
    findings = pf.check_evaluator("fixture", demo=False)  # would raise if it looked at the environment
    assert not levels(findings, pf.FAIL) and CANARY not in " ".join(m for _, m in findings)


def test_secret_value_never_printed_end_to_end(tmp_path):
    out = run_script(["--demo"], tmp_path, key=CANARY, extra_env={"SOME_SECRET_TOKEN": "zz-token-value"})
    assert CANARY not in out.stdout + out.stderr
    assert "zz-token-value" not in out.stdout + out.stderr
    out = run_script(["--answers", str(tmp_path / "nope")], tmp_path, key=CANARY)
    assert CANARY not in out.stdout + out.stderr


def test_child_environment_drops_credentials_and_disables_bytecode(monkeypatch):
    monkeypatch.setenv(SECRET_VAR, CANARY)
    monkeypatch.setenv("MY_API_TOKEN", "t")
    monkeypatch.setenv("DB_PASSWORD", "p")
    monkeypatch.setenv("HARMLESS_SETTING", "keep")
    env = pf._child_env()
    assert SECRET_VAR not in env and "MY_API_TOKEN" not in env and "DB_PASSWORD" not in env
    assert env["HARMLESS_SETTING"] == "keep" and env["PYTHONDONTWRITEBYTECODE"] == "1"


# --- answers -----------------------------------------------------------------------------------

def test_answers_missing_directory(tmp_path):
    findings, n = pf.check_answers(str(tmp_path / "nope"), False, "fixture")
    assert has(findings, pf.FAIL, "does not exist") and n is None


def test_answers_path_is_a_file(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("x")
    assert has(pf.check_answers(str(f), False, "fixture")[0], pf.FAIL, "not a directory")


def test_answers_empty_directory_and_wrong_extension(tmp_path):
    d = answers(tmp_path)
    assert has(pf.check_answers(str(d), False, "fixture")[0], pf.FAIL, "No .txt files")
    (d / "a.md").write_text("text")
    (d / "sub").mkdir()
    (d / "sub" / "b.txt").write_text("text")  # not searched recursively
    assert has(pf.check_answers(str(d), False, "fixture")[0], pf.FAIL, "No .txt files")


def test_answers_blank_invalid_utf8_and_directory_named_txt(tmp_path):
    d = answers(tmp_path, **{"ok.txt": "fine", "blank.txt": "  \n ", "bad.txt": b"\xff\xfe\x00bad"})
    (d / "dir.txt").mkdir()
    findings, n = pf.check_answers(str(d), False, "fixture")
    message = levels(findings, pf.FAIL)[0]
    assert "3 of 4" in message
    assert "blank.txt" in message and "not valid UTF-8" in message and "not a regular file" in message
    assert "ok.txt" not in message and n is None


@pytest.mark.skipif(is_root, reason="root can read anything")
def test_answers_unreadable_file_and_directory(tmp_path):
    d = answers(tmp_path, **{"a.txt": "fine", "b.txt": "fine"})
    (d / "b.txt").chmod(0)
    try:
        assert has(pf.check_answers(str(d), False, "fixture")[0], pf.FAIL, "unreadable")
    finally:
        (d / "b.txt").chmod(0o644)
    d.chmod(0)
    try:
        assert has(pf.check_answers(str(d), False, "fixture")[0], pf.FAIL, "not readable")
    finally:
        d.chmod(0o755)


def test_answers_valid_counts_and_never_prints_content(tmp_path):
    d = answers(tmp_path, **{"q1.txt": "\ufeffbom ok SECRET-ANSWER-TEXT", "q2.txt": "second"})
    findings, n = pf.check_answers(str(d), False, "fixture")
    assert n == 2 and has(findings, pf.PASS, "N = 2")
    assert "SECRET-ANSWER-TEXT" not in " ".join(m for _, m in findings)


def test_answers_relative_path_resolves_against_working_directory(tmp_path, monkeypatch):
    answers(tmp_path, **{"a.txt": "fine"})
    monkeypatch.chdir(tmp_path)
    assert pf.check_answers("answers", False, "fixture")[1] == 1


def test_no_answers_warns_that_demo_answers_would_be_used(fake):
    warn = levels(pf.check_answers(None, False, "fixture")[0], pf.WARN)[0]
    assert "bundled demo answers" in warn and "remote" not in warn


def test_demo_with_answers_warns_answers_ignored(fake, tmp_path):
    findings, n = pf.check_answers(str(tmp_path), True, "fixture")
    assert has(findings, pf.WARN, "--answers is ignored") and n == 12


def test_call_estimate_separates_new_and_reused_calibration():
    text = pf.estimate(12, 5)[0][1]
    assert "new calibration 60" in text and "0 if an existing compatible calibration is reused" in text
    assert "12 scoring the references" in text and "at most 48" in text and "tokens, pricing" in text
    assert pf.estimate(None, 5) == []


# --- report directory --------------------------------------------------------------------------

def test_report_dir_missing_is_ok_when_ancestor_is_writable(tmp_path):
    findings = pf.check_report_dir(str(tmp_path / "new" / "run"))
    assert has(findings, pf.PASS, "does not exist yet") and not levels(findings, pf.FAIL)
    assert not (tmp_path / "new").exists()  # looking never creates


def test_report_dir_is_a_file(tmp_path):
    f = tmp_path / "r"
    f.write_text("x")
    assert has(pf.check_report_dir(str(f)), pf.FAIL, "not a directory")


@pytest.mark.skipif(is_root, reason="root ignores permissions")
def test_report_dir_not_writable(tmp_path):
    d = tmp_path / "ro"
    d.mkdir()
    d.chmod(0o555)
    try:
        assert has(pf.check_report_dir(str(d)), pf.FAIL, "not writable")
        assert has(pf.check_report_dir(str(d / "child")), pf.FAIL, "nearest existing parent")
    finally:
        d.chmod(0o755)


def test_report_dir_existing_outputs_are_warnings_not_deleted(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    for name in pf.OUTPUT_FILES:
        (d / name).write_text("earlier")
    (d / "notes.txt").write_text("mine")
    findings = pf.check_report_dir(str(d))
    for name in pf.OUTPUT_FILES:
        assert has(findings, pf.WARN, f"{name} already exists")
    assert has(findings, pf.WARN, "not empty")
    assert not levels(findings, pf.FAIL)
    assert (d / "results.json").read_text() == "earlier" and (d / "notes.txt").exists()


def test_report_dir_symlinked_or_directory_output_is_a_failure(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    target = tmp_path / "elsewhere.json"
    target.write_text("{}")
    (d / "results.json").symlink_to(target)
    (d / "reliability_report.md").mkdir()
    findings = pf.check_report_dir(str(d))
    assert has(findings, pf.FAIL, "results.json") and has(findings, pf.FAIL, "reliability_report.md")


def test_report_dir_default_is_warned_about(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert has(pf.check_report_dir(None), pf.WARN, "CLI default `out`")


def test_report_dir_that_is_a_symlink_fails_and_is_not_followed(tmp_path):
    target = tmp_path / "real_reports"
    target.mkdir()
    for name in pf.OUTPUT_FILES:
        (target / name).write_text("earlier " + name)
    link = tmp_path / "run"
    link.symlink_to(target, target_is_directory=True)
    before = snapshot(target)
    findings = pf.check_report_dir(str(link))
    assert has(findings, pf.FAIL, "symbolic link") and len(levels(findings, pf.FAIL)) == 1
    # Not followed: nothing about the target's contents, permissions or free space is reported.
    assert not levels(findings, pf.WARN) and not levels(findings, pf.PASS) and not levels(findings, pf.INFO)
    assert link.is_symlink() and os.readlink(link) == str(target)
    assert snapshot(target) == before


def test_report_dir_dangling_or_file_symlink_also_fails(tmp_path):
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "nowhere")
    elsewhere = tmp_path / "file.txt"
    elsewhere.write_text("data")
    to_file = tmp_path / "to_file"
    to_file.symlink_to(elsewhere)
    for link in (dangling, to_file):
        assert has(pf.check_report_dir(str(link)), pf.FAIL, "symbolic link")
    assert not (tmp_path / "nowhere").exists() and elsewhere.read_text() == "data"


def parent_link_sandbox(tmp_path):
    """tmp/real/{results.json,calibration.json} and tmp/link -> real (a symlinked parent)."""
    real = tmp_path / "real"
    real.mkdir()
    (real / "results.json").write_text("keep")
    (real / "calibration.json").write_text("keep too")
    (tmp_path / "link").symlink_to(real, target_is_directory=True)
    return real


@pytest.mark.parametrize("style", ["relative", "absolute"])
def test_report_dir_beneath_a_symlinked_parent_fails_without_following(tmp_path, monkeypatch, style):
    real = parent_link_sandbox(tmp_path)
    monkeypatch.chdir(tmp_path)
    before = snapshot(tmp_path)
    prefix = "link" if style == "relative" else str(tmp_path / "link")
    for child in ("newrun", "results.json"):  # a child that does not exist, and one that does
        findings = pf.check_report_dir(f"{prefix}/{child}")
        assert len(levels(findings, pf.FAIL)) == 1 and not levels(findings, pf.WARN) and not levels(findings, pf.PASS)
        assert "symbolic link" in levels(findings, pf.FAIL)[0] and "--report" in levels(findings, pf.FAIL)[0]
        assert "link" in levels(findings, pf.FAIL)[0]
    assert snapshot(tmp_path) == before and not (real / "newrun").exists()
    assert os.readlink(tmp_path / "link") == str(real)


@pytest.mark.parametrize("style", ["relative", "absolute"])
def test_calibration_file_beneath_a_symlinked_parent_fails_without_following(tmp_path, monkeypatch, style):
    real = parent_link_sandbox(tmp_path)
    monkeypatch.chdir(tmp_path)
    before = snapshot(tmp_path)
    prefix = "link" if style == "relative" else str(tmp_path / "link")
    for name in ("calibration.json", "new_calibration.json"):  # an existing file and a new one
        findings = pf.check_calibration(f"{prefix}/{name}")
        assert len(levels(findings, pf.FAIL)) == 1 and not levels(findings, pf.WARN) and not levels(findings, pf.PASS)
        assert "--calibration-path" in levels(findings, pf.FAIL)[0]
    assert "keep too" not in " ".join(m for _, m in findings)
    assert snapshot(tmp_path) == before and not (real / "new_calibration.json").exists()


def test_symlink_in_the_middle_or_dangling_in_the_middle_is_found(tmp_path, monkeypatch):
    (tmp_path / "a" / "real").mkdir(parents=True)
    (tmp_path / "a" / "mid").symlink_to(tmp_path / "a" / "real", target_is_directory=True)
    (tmp_path / "dangling").symlink_to(tmp_path / "nowhere")
    monkeypatch.chdir(tmp_path)
    before = snapshot(tmp_path)
    assert "a/mid" in pf._symlinked_parent(Path("a/mid/deeper/run"))
    assert pf._symlinked_parent(Path("dangling/x/run")) is not None
    assert has(pf.check_report_dir("a/mid/deeper/run"), pf.FAIL, "a/mid")
    assert has(pf.check_calibration("dangling/c.json"), pf.FAIL, "symbolic link")
    assert snapshot(tmp_path) == before and not (tmp_path / "nowhere").exists()


def test_a_symlinked_final_component_keeps_its_own_message_and_is_not_a_parent(tmp_path, monkeypatch):
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "finallink").symlink_to(real, target_is_directory=True)
    (tmp_path / "cal.json").symlink_to(real / "c.json")
    monkeypatch.chdir(tmp_path)
    assert pf._symlinked_parent(Path("finallink")) is None and pf._symlinked_parent(Path("cal.json")) is None
    report = levels(pf.check_report_dir("finallink"), pf.FAIL)
    calibration = levels(pf.check_calibration("cal.json"), pf.FAIL)
    assert len(report) == 1 and report[0].startswith("Report directory") and "parent directory" not in report[0]
    assert len(calibration) == 1 and calibration[0].startswith("Calibration path") and "parent directory" not in calibration[0]


def test_ordinary_nested_directories_are_not_flagged(tmp_path, monkeypatch):
    (tmp_path / "runs" / "one").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    for path in ("runs/one/results-dir", "runs/one", "runs/new/deeper", "./runs/one/x", "x", "runs/../runs/one/x"):
        assert pf._symlinked_parent(Path(path)) is None, path
        assert pf._symlinked_parent(tmp_path / path) is None, path
    assert not levels(pf.check_report_dir("runs/one/fresh"), pf.FAIL)
    assert not levels(pf.check_calibration("runs/one/calibration.json"), pf.FAIL)


def test_symlinks_at_or_above_the_working_directory_are_not_examined(tmp_path, monkeypatch):
    """Only components the user typed count: the cwd's own location is its physical path."""
    real = tmp_path / "real"
    (real / "project").mkdir(parents=True)
    (tmp_path / "shortcut").symlink_to(real, target_is_directory=True)
    monkeypatch.chdir(tmp_path / "shortcut" / "project")  # entered through a symlink
    assert pf._symlinked_parent(Path("runs/one/x")) is None
    assert not levels(pf.check_report_dir("runs/one"), pf.FAIL)


@pytest.mark.skipif(not Path("/var").is_symlink(), reason="macOS /var alias only")
def test_macos_root_aliases_are_tolerated_but_other_symlinks_below_them_are_not(tmp_path):
    assert pf._is_system_alias(Path("/var")) and pf._is_system_alias(Path("/tmp"))
    aliased = Path("/var") / tmp_path.relative_to("/private/var")  # the same directory via /var
    assert pf._symlinked_parent(aliased / "run" / "x") is None
    (tmp_path / "t").mkdir()
    (tmp_path / "l").symlink_to(tmp_path / "t", target_is_directory=True)
    assert pf._symlinked_parent(aliased / "l" / "x") is not None


def test_only_the_private_alias_shape_is_exempt(tmp_path):
    link = tmp_path / "var"
    link.symlink_to(tmp_path)
    assert not pf._is_system_alias(link)  # not at the root, and not pointing at /private/var
    assert not pf._is_system_alias(Path("/"))


def test_report_dir_free_space_is_informational_only(tmp_path):
    findings = pf.check_report_dir(str(tmp_path))
    assert has(findings, pf.INFO, "cannot guarantee enough space")


# --- calibration path --------------------------------------------------------------------------

def test_calibration_parent_missing_is_a_failure_that_explains_the_cost(tmp_path):
    findings = pf.check_calibration(str(tmp_path / "runs" / "x" / "calibration.json"))
    message = levels(findings, pf.FAIL)[0]
    assert "does not exist" in message and "only then fail to save" in message
    assert not (tmp_path / "runs").exists()


def test_calibration_new_file_with_writable_parent_passes(tmp_path):
    findings = pf.check_calibration(str(tmp_path / "calibration.json"))
    assert has(findings, pf.PASS, "can be saved there") and not levels(findings, pf.FAIL)


def test_calibration_existing_file_is_a_warning_that_names_recalibrate_approval(tmp_path):
    c = tmp_path / "calibration.json"
    c.write_text("SENSITIVE-CONTENT")
    findings = pf.check_calibration(str(c))
    text = levels(findings, pf.WARN)[0]
    assert "--recalibrate" in text and "approval" in text and "SENSITIVE-CONTENT" not in text
    assert c.read_text() == "SENSITIVE-CONTENT"


@pytest.mark.parametrize("kind", ["file", "directory", "dangling"])
def test_calibration_symlink_fails_and_is_not_followed(tmp_path, kind):
    target = tmp_path / "target"
    if kind == "file":
        target.write_text("PRECIOUS calibration")
    elif kind == "directory":
        target.mkdir()
        (target / "inner.txt").write_text("inner")
    link = tmp_path / "calibration.json"
    link.symlink_to(target)
    before = snapshot(tmp_path)
    findings = pf.check_calibration(str(link))
    assert len(levels(findings, pf.FAIL)) == 1 and has(findings, pf.FAIL, "symbolic link")
    assert not levels(findings, pf.WARN) and not levels(findings, pf.PASS)
    assert "PRECIOUS" not in " ".join(m for _, m in findings)
    assert link.is_symlink() and os.readlink(link) == str(target)
    assert snapshot(tmp_path) == before  # the link, its target, and everything beside them
    if kind == "dangling":
        assert not target.exists()  # the target was not created


def test_calibration_path_is_a_directory(tmp_path):
    (tmp_path / "c.json").mkdir()
    assert has(pf.check_calibration(str(tmp_path / "c.json")), pf.FAIL, "is a directory")


@pytest.mark.skipif(is_root, reason="root ignores permissions")
def test_calibration_parent_not_writable(tmp_path):
    d = tmp_path / "ro"
    d.mkdir()
    d.chmod(0o555)
    try:
        assert has(pf.check_calibration(str(d / "c.json")), pf.FAIL, "not a writable directory")
    finally:
        d.chmod(0o755)


def test_calibration_parent_is_a_file(tmp_path):
    f = tmp_path / "f"
    f.write_text("x")
    assert has(pf.check_calibration(str(f / "c.json")), pf.FAIL, "not a writable directory")


def test_calibration_default_is_warned_about(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert has(pf.check_calibration(None), pf.WARN, "CLI default `calibration.json`")


# --- the whole script --------------------------------------------------------------------------

def test_demo_preflight_end_to_end_from_another_directory(tmp_path):
    (tmp_path / "runs" / "d").mkdir(parents=True)
    out = run_script(["--demo", "--report", "runs/d", "--calibration-path", "runs/d/calibration.json"], tmp_path)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "[FAIL]" not in out.stdout and "0 failure(s)" in out.stdout
    assert "[PASS] Using the bundled demo answers (N = 12)." in out.stdout
    assert "Not checked:" in out.stdout and "valid" in out.stdout
    assert Path.cwd() != SCRIPT.parent and tmp_path != SCRIPT.parent


def test_exit_code_one_when_a_check_fails_and_zero_with_only_warnings(tmp_path):
    bad = run_script(["--demo", "--report", "r", "--calibration-path", "missing/c.json"], tmp_path)
    assert bad.returncode == 1 and "Do not start the run until every FAIL is resolved." in bad.stdout
    run = tmp_path / "run"
    run.mkdir()
    (run / "results.json").write_text("earlier")
    warn_only = run_script(["--demo", "--report", "run", "--calibration-path", "run/c.json"], tmp_path)
    assert warn_only.returncode == 0 and "[WARN] results.json already exists" in warn_only.stdout
    assert "Read every WARN." in warn_only.stdout


def test_symlinked_paths_end_to_end_exit_one_and_leave_targets_alone(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    (real / "results.json").write_text("keep me")
    (real / "calibration.json").write_text("keep me too")
    (tmp_path / "rundir").symlink_to(real, target_is_directory=True)
    (tmp_path / "cal.json").symlink_to(real / "calibration.json")
    before = snapshot(tmp_path)
    for args in (["--demo", "--report", "rundir", "--calibration-path", "cal.json"],
                 ["--demo", "--report", "real", "--calibration-path", "cal.json"]):
        out = run_script(args, tmp_path)
        assert out.returncode == 1 and "symbolic link" in out.stdout, out.stdout
    assert snapshot(tmp_path) == before


def test_symlinked_parent_end_to_end_exit_one_and_nothing_changes(tmp_path):
    real = parent_link_sandbox(tmp_path)
    before = snapshot(tmp_path)
    for args in (["--demo", "--report", "link/run", "--calibration-path", "real/c.json"],
                 ["--demo", "--report", "real/run", "--calibration-path", "link/c.json"],
                 ["--demo", "--report", str(tmp_path / "link" / "run"), "--calibration-path", "real/c.json"]):
        out = run_script(args, tmp_path)
        assert out.returncode == 1 and "parent directory" in out.stdout and "symbolic link" in out.stdout, out.stdout
    assert snapshot(tmp_path) == before and not (real / "run").exists() and not (real / "c.json").exists()


def test_usage_errors_exit_two_and_help_has_examples(tmp_path):
    assert run_script(["--k-runs", "1"], tmp_path).returncode == 2
    assert run_script(["--bogus"], tmp_path).returncode == 2
    helped = run_script(["--help"], tmp_path)
    assert helped.returncode == 0
    assert "Usage examples" in helped.stdout and "<skill-dir>" in helped.stdout and "--calibration-path" in helped.stdout


def test_preflight_creates_modifies_and_deletes_nothing(tmp_path):
    """Run the real script against a populated sandbox; every file, directory, mode, size,
    mtime and content hash is identical afterwards, in the sandbox and in the skill."""
    sandbox = tmp_path / "project"
    sandbox.mkdir()
    ans = sandbox / "answers"
    ans.mkdir()
    (ans / "a.txt").write_text("answer one")
    run = sandbox / "run"
    run.mkdir()
    (run / "results.json").write_text("earlier results")
    (run / "calibration.json").write_text("earlier calibration")
    skill_dir = SCRIPT.parents[1]
    before = (snapshot(sandbox), snapshot(skill_dir))
    for args in (["--answers", "answers", "--report", "run", "--calibration-path", "run/calibration.json"],
                 ["--demo", "--report", "newdir/x", "--calibration-path", "newdir/x/c.json"],
                 ["--evaluator", "fixture", "--answers", "answers"]):
        out = run_script(args, sandbox, key=CANARY)
        assert out.returncode in (0, 1), out.stdout + out.stderr
    assert (snapshot(sandbox), snapshot(skill_dir)) == before
    assert not (sandbox / "newdir").exists()


def test_main_issues_no_write_calls_at_all(fake, tmp_path, monkeypatch, capsys):
    """In-process: any call that could create, change or remove a file raises."""
    d = answers(tmp_path, **{"a.txt": "answer"})
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "results.json").write_text("earlier")

    def forbidden(name):
        def boom(*a, **k):
            raise AssertionError(f"preflight called {name}")
        return boom

    real_open, real_io_open = builtins.open, io.open

    def guarded(real):
        def inner(file, mode="r", *a, **k):
            if any(c in str(mode) for c in "wax+"):
                raise AssertionError(f"preflight opened {file!r} for writing")
            return real(file, mode, *a, **k)
        return inner

    monkeypatch.setattr(builtins, "open", guarded(real_open))
    monkeypatch.setattr(io, "open", guarded(real_io_open))
    for name in ("mkdir", "makedirs", "remove", "unlink", "rmdir", "rename", "replace", "chmod",
                 "symlink", "link", "truncate", "utime", "mkfifo", "removedirs", "renames"):
        monkeypatch.setattr(os, name, forbidden(f"os.{name}"))
    for name in ("rmtree", "copy", "copy2", "copyfile", "copytree", "move"):
        monkeypatch.setattr(shutil, name, forbidden(f"shutil.{name}"))
    for name in ("mkdir", "write_text", "write_bytes", "touch", "unlink", "rmdir", "rename", "replace",
                 "symlink_to", "chmod"):
        monkeypatch.setattr(Path, name, forbidden(f"Path.{name}"))
    code = pf.main(["--answers", str(d), "--report", str(tmp_path / "run"),
                    "--calibration-path", str(tmp_path / "run" / "calibration.json")])
    assert code == 0
    assert "results.json already exists" in capsys.readouterr().out


def test_skill_script_is_portable_and_stdlib_only():
    text = SCRIPT.read_text()
    assert "/Users/" not in text and "/home/" not in text and "C:\\" not in text
    imported = {line.split()[1].split(".")[0] for line in text.splitlines()
                if line.startswith(("import ", "from ")) and "__future__" not in line}
    assert imported <= set(sys.stdlib_module_names), imported - set(sys.stdlib_module_names)


def test_environment_is_only_touched_where_expected():
    """os.environ appears only in the scrubbed-copy builder and the key presence check, and
    never inside a print() call."""
    import ast

    tree = ast.parse(SCRIPT.read_text())
    users = set()
    for func in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        for node in ast.walk(func):
            if (isinstance(node, ast.Attribute) and node.attr == "environ"
                    and isinstance(node.value, ast.Name) and node.value.id == "os"):
                users.add(func.name)
    assert users <= {"_child_env", "check_evaluator"}, users
    # check_evaluator may only test membership (`KEY in os.environ`): no subscript, no .get().
    checker = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "check_evaluator")
    for node in ast.walk(checker):
        assert not (isinstance(node, ast.Subscript) and "environ" in ast.dump(node.value)), "reads a value"
        assert not (isinstance(node, ast.Call) and "environ" in ast.dump(node.func)), "calls an environ method"
        assert not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "getenv")
    for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id == "print"):
        assert "environ" not in ast.dump(call)


def test_a_project_directory_named_evalharness_is_never_imported(tmp_path):
    """The user's working directory is untrusted: a planted ``evalharness`` package there must
    not run when preflight checks the CLI (child processes are isolated with -I)."""
    planted = tmp_path / "evalharness"
    planted.mkdir()
    marker = tmp_path / "PLANTED_CODE_RAN"
    (planted / "__init__.py").write_text(f"open({str(marker)!r}, 'w').write('ran')\n")
    (planted / "__main__.py").write_text(f"open({str(marker)!r}, 'w').write('ran')\n")
    out = run_script(["--demo"], tmp_path)
    assert not marker.exists(), out.stdout
    assert "[PASS] `evalharness run` is accessible" in out.stdout


# --- EvalGuard: module:Class evaluators, JSONL datasets, cost ------------------------------------

def test_a_module_class_evaluator_is_a_warning_that_checks_nothing_about_it():
    findings = pf.check_evaluator("my_module:MyEvaluator", demo=False)
    assert not levels(findings, pf.FAIL)
    text = " ".join(levels(findings, pf.WARN))
    assert "does not import" in text and "unsandboxed" in text and "run --estimate" in text


def test_preflight_never_imports_the_custom_evaluator(tmp_path, monkeypatch):
    marker = tmp_path / "imported.txt"
    (tmp_path / "probe_mod.py").write_text(f"open({str(marker)!r}, 'w').write('x')\nclass C: pass\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    pf.check_evaluator("probe_mod:C", demo=False)
    assert not marker.exists()


@pytest.mark.parametrize("name", ["a:b:c", "mod:", ":Cls", "../x:C", "mod:Cls extra", "gpt-judge"])
def test_malformed_custom_names_are_still_unsupported(name):
    assert has(pf.check_evaluator(name, demo=False), pf.FAIL, "Unsupported evaluator")


def test_dataset_checks(tmp_path):
    ok, n = pf.check_dataset(str(tmp_path))
    assert has(ok, pf.FAIL, "not a regular file") and n is None
    (tmp_path / "items.jsonl").write_text('{"id":"a","answer":"x"}\n\n{"id":"b","answer":"y"}\n', encoding="utf-8")
    findings, n = pf.check_dataset(str(tmp_path))
    assert has(findings, pf.PASS, "2 non-blank line(s)") and n == 2
    (tmp_path / "items.jsonl").write_bytes(b"\xff\xfe\x00")
    assert has(pf.check_dataset(str(tmp_path))[0], pf.FAIL, "not valid UTF-8")
    (tmp_path / "items.jsonl").write_text("\n\n", encoding="utf-8")
    assert has(pf.check_dataset(str(tmp_path))[0], pf.FAIL, "no items")
    assert has(pf.check_dataset(str(tmp_path / "missing"))[0], pf.FAIL, "does not exist")


def test_dataset_check_never_prints_answer_text(tmp_path):
    (tmp_path / "items.jsonl").write_text('{"id":"a","answer":"SECRET-ANSWER-TEXT"}\n', encoding="utf-8")
    assert "SECRET-ANSWER-TEXT" not in " ".join(m for _, m in pf.check_dataset(str(tmp_path))[0])


def test_conflicting_dataset_sources_fail(fake, tmp_path):
    (tmp_path / "items.jsonl").write_text('{"id":"a","answer":"x"}\n', encoding="utf-8")
    args = pf.argparse.Namespace(evaluator="fixture", demo=True, dataset=str(tmp_path), answers=None,
                                 report=None, calibration_path=None, k_runs=2)
    assert has(pf.run_checks(args), pf.FAIL, "Choose one dataset source")


def test_the_new_cli_options_are_required_in_help():
    for flag in ("--dataset", "--estimate", "--yes", "--accept-unknown-cost", "--perturbations"):
        assert flag in pf.RUN_FLAGS
    assert "--accept-unknown-cost" in pf.CALIBRATE_FLAGS and "--dataset" in pf.CALIBRATE_FLAGS


def test_estimate_points_to_the_exact_cli_estimate():
    assert "run --estimate" in pf.estimate(5, 3)[0][1]
