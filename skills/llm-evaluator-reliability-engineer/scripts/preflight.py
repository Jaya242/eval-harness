#!/usr/bin/env python3
"""Read-only preflight for an EvalGuard (evalharness) reliability run.

Checks, before any evaluator call is made, that the environment and the planned paths
look safe for ``evalharness run``. It reports PASS, WARN or FAIL lines and exits 1 if any
check FAILED (0 otherwise; usage errors exit 2). Exit 0 means "no blocking problem found",
not "ready to run" and not "the run will succeed": read every WARN.

Read-only by construction: it never creates, modifies, deletes or overwrites a file or
directory, installs nothing, makes no network or evaluator call, and never reads, prints,
logs or transmits the value of any environment variable. Standard library only. Child Python processes it starts (to read package metadata and
``--help`` output) run isolated (``-I``, so the current directory is never imported and
``PYTHONPATH`` is ignored) with bytecode writing off and credential-like environment
variables removed.

Paths: project paths (``--dataset``, ``--answers``, ``--report``, ``--calibration-path``) are resolved
against the current working directory, exactly as ``evalharness run`` would resolve them.
This script reads no other file of this skill, so it works from any working directory:
call it by its full path, with the Python interpreter of the environment where
``evalharness`` is installed.

Usage examples (``<skill-dir>`` is the directory that contains SKILL.md):

  python <skill-dir>/scripts/preflight.py --demo --report runs/demo-seed7 \\
      --calibration-path runs/demo-seed7/calibration.json

  python <skill-dir>/scripts/preflight.py --dataset path/to/dataset --evaluator my_module:MyEvaluator \\
      --k-runs 5 --report runs/audit-seed7 --calibration-path runs/audit-seed7/calibration.json
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

MIN_PYTHON = (3, 10)  # the declared minimum (requires-python); not a statement of what was tested
SUPPORTED_EVALUATORS = ("fixture",)
DEFAULT_K = 5  # the CLI default for --k-runs
DEFAULT_REPORT = "out"  # CLI defaults, used only to warn about them
DEFAULT_CALIBRATION = "calibration.json"
OUTPUT_FILES = ("results.json", "reliability_report.md", "reliability_report.html")
RUN_FLAGS = ("--evaluator", "--demo", "--dataset", "--answers", "--perturbations", "--estimate",
             "--yes", "--accept-unknown-cost", "--report", "--calibration-path",
             "--k-runs", "--seed", "--recalibrate")
CALIBRATE_FLAGS = ("--evaluator", "--demo", "--dataset", "--yes", "--accept-unknown-cost", "--out",
                   "--k-runs", "--n-answers", "--seed", "--recalibrate")
DATASET_FILE = "items.jsonl"
MAX_DATASET_BYTES = 32 * 1024 * 1024  # the CLI's own limit
CUSTOM_EVALUATOR = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$")
MAX_CHECKED_BYTES = 8 * 1024 * 1024  # an answer file larger than this is not decoded
_SENSITIVE = re.compile(r"KEY|TOKEN|SECRET|PASSW|CREDENTIAL|AUTH", re.IGNORECASE)

PASS, WARN, FAIL, INFO = "PASS", "WARN", "FAIL", "INFO"
Finding = tuple  # (level, message)


def _show(value: object, limit: int = 60) -> str:
    """A user-supplied name as safe, short, ASCII-only text."""
    text = ascii(str(value))
    return text if len(text) <= limit else text[: limit - 3] + "..."


# --- child processes -----------------------------------------------------------------------

def _child_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not _SENSITIVE.search(k)}
    env.update(COLUMNS="200", NO_COLOR="1", TERM="dumb", PYTHONDONTWRITEBYTECODE="1")
    return env


def _child(*args: str, timeout: int = 60):
    """Run this interpreter, isolated; return (returncode, output) or (None, error type)."""
    try:
        done = subprocess.run([sys.executable, "-I", "-B", *args], capture_output=True, text=True,
                              timeout=timeout, env=_child_env(), stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, type(exc).__name__
    return done.returncode, done.stdout + done.stderr


# --- checks --------------------------------------------------------------------------------

def check_python(version=None) -> list[Finding]:
    v = tuple(version if version is not None else sys.version_info)[:3]
    text = ".".join(str(p) for p in v)
    need = ".".join(str(p) for p in MIN_PYTHON)
    if v[:2] >= MIN_PYTHON:
        return [(PASS, f"Python {text} meets the declared minimum {need} (declared, not a claim "
                       f"that this version was tested). Interpreter: {sys.executable}")]
    return [(FAIL, f"Python {text} is below the declared minimum {need}. Use a newer interpreter.")]


def check_package() -> tuple[list[Finding], bool]:
    rc, out = _child("-c", "import importlib.metadata as m; print(m.version('evalharness'))")
    if rc != 0:
        reason = f" ({out})" if rc is None else ""
        return [(FAIL, "evalharness is not installed for this interpreter" + reason + ". Ask the user "
                       "before installing anything; propose a named environment and the exact command. "
                       "(PYTHONPATH and the current directory are deliberately ignored.)")], False
    version = out.strip().splitlines()[-1] if out.strip() else ""
    if not re.fullmatch(r"[0-9A-Za-z.+!_-]{1,40}", version):
        version = "unknown version"
    return [(PASS, f"evalharness {version} is installed for this interpreter.")], True


def check_cli() -> list[Finding]:
    findings: list[Finding] = []
    which = shutil.which("evalharness")
    if which is None:
        findings.append((WARN, "The `evalharness` command is not on PATH; use `python -m evalharness` "
                               "with this interpreter instead."))
    elif Path(which).parent.resolve() != Path(sys.executable).parent.resolve():
        findings.append((WARN, "The `evalharness` on PATH is outside this interpreter's environment "
                               "and may be a different install; prefer `python -m evalharness`."))
    for label, args, flags in (("run", ("run", "--help"), RUN_FLAGS),
                               ("calibrate", ("calibrate", "--help"), CALIBRATE_FLAGS)):
        rc, out = _child("-m", "evalharness", *args)
        if rc != 0:
            findings.append((FAIL, f"`python -m evalharness {label} --help` failed (exit {rc}). Run it "
                                   "yourself to see why; the CLI cannot be used until it works."))
            continue
        present = set(re.findall(r"--[a-z][a-z-]*", out))
        missing = [f for f in flags if f not in present]
        if missing:
            findings.append((FAIL, f"`evalharness {label}` help lacks expected option(s): "
                                   f"{', '.join(missing)}. The skill's commands may not match this "
                                   "version; read the real --help before running anything."))
        else:
            findings.append((PASS, f"`evalharness {label}` is accessible and lists all {len(flags)} "
                                   "options this skill uses."))
    return findings


def check_evaluator(name: str, demo: bool) -> list[Finding]:
    findings: list[Finding] = []
    if demo:
        if name != "fixture":
            findings.append((WARN, f"--demo overrides --evaluator {_show(name)}: the fixture evaluator "
                                   "runs on the bundled demo answers."))
        name = "fixture"
    if CUSTOM_EVALUATOR.fullmatch(name):
        # Syntax only. Importing the module would run the user's code, which preflight never does.
        return [(WARN, f"Custom evaluator {_show(name)}: the form is valid, but preflight does not import "
                       "or run it, so it checks nothing about the evaluator itself. At run time it executes "
                       "in-process and unsandboxed with the user's environment and network, and counts as "
                       "billable unless it sets makes_external_calls = False. Ask the user to confirm they "
                       "wrote or reviewed it, then use `run --estimate` for the exact call count and cost.")]
    if name not in SUPPORTED_EVALUATORS:
        return [(FAIL, f"Unsupported evaluator {_show(name)}; use `fixture` or `module:ClassName` "
                       "(a class with name and evaluate(item), see references/configuration-guide.md). "
                       "Custom evaluator code runs in-process and needs the user's explicit approval.")]
    findings.append((PASS, "Evaluator `fixture`: offline, no credentials, no remote calls. A fixture run "
                           "checks the harness only, not the user's evaluator or rubric."))
    return findings


def _is_system_alias(component: Path) -> bool:
    """macOS's root-level aliases (/tmp, /var, /etc -> /private/<name>): ordinary system layout."""
    return component.parent == Path(component.anchor) and os.path.realpath(component) == "/private/" + component.name


def _symlinked_parent(path: Path) -> str | None:
    """The first existing intermediate directory component of ``path`` that is a symlink, as safe
    text, or None. Intermediate means after the starting point and before the final component
    (the final component has its own check). A relative path starts at the working directory,
    which is already a physical path, so nothing at or above it is examined; an absolute path
    starts at the root, where only macOS's own root-level /tmp, /var and /etc aliases are tolerated. ``..``
    is walked literally (the OS resolves it physically). Nothing is followed or read."""
    absolute = path.is_absolute()
    current = Path(path.anchor) if absolute else Path(os.getcwd())
    parts = path.parts[1:] if absolute else path.parts
    walked: list[str] = []
    for part in parts[:-1]:
        current = current / part
        walked.append(part)
        # A component that does not exist is not a symlink (and neither is anything below it).
        if part != ".." and current.is_symlink() and not (absolute and _is_system_alias(current)):
            return _show(("/" if absolute else "") + "/".join(walked))
    return None


def _symlinked_parent_failure(option: str, path: Path) -> list[Finding]:
    component = _symlinked_parent(path)
    if component is None:
        return []
    return [(FAIL, f"A parent directory in the {option} path, {component}, is a symbolic link. Preflight does "
                   "not follow it, and a run would read or write through it into its target. Use a path "
                   "with no symlinked directories.")]


def _nearest_existing(path: Path) -> Path:
    path = Path(os.path.abspath(path))
    while not os.path.lexists(path) and path != path.parent:
        path = path.parent
    return path


def check_dataset(dataset: str) -> tuple[list[Finding], int | None]:
    """Light, read-only checks of ``DIR/items.jsonl``. The CLI validates every line and field;
    this only catches a missing, oversized or non-UTF-8 file and counts non-blank lines."""
    d = Path(dataset)
    if not d.is_dir():
        return [(FAIL, f"Dataset directory {_show(dataset)} does not exist or is not a directory.")], None
    f = d / DATASET_FILE
    if f.is_symlink() or not f.is_file():
        return [(FAIL, f"{DATASET_FILE} is not a regular file inside {_show(dataset)}.")], None
    try:
        size = f.stat().st_size
        if size > MAX_DATASET_BYTES:
            return [(FAIL, f"{DATASET_FILE} is larger than the CLI's {MAX_DATASET_BYTES // (1024 * 1024)} MiB limit.")], None
        lines = [ln for ln in f.read_bytes().decode("utf-8-sig").split("\n") if ln.strip()]
    except UnicodeDecodeError:
        return [(FAIL, f"{DATASET_FILE} is not valid UTF-8.")], None
    except OSError as exc:
        return [(FAIL, f"{DATASET_FILE} is unreadable ({type(exc).__name__}).")], None
    if not lines:
        return [(FAIL, f"{DATASET_FILE} contains no items.")], None
    return [(PASS, f"{DATASET_FILE} is readable UTF-8 with {len(lines)} non-blank line(s) (N = {len(lines)} if "
                   "all are valid). The CLI checks every line and field and names the line of any error; "
                   "answer text is not shown.")], len(lines)


def check_answers(answers: str | None, demo: bool, evaluator: str) -> tuple[list[Finding], int | None]:
    """Findings and the number of answers (None when unknown)."""
    if demo:
        findings = []
        if answers is not None:
            findings.append((WARN, "--answers is ignored when --demo is set; the bundled demo answers are used."))
        rc, out = _child("-c", "from evalharness.fixtures.loader import load_demo_answers as f; print(len(f()))")
        n = int(out.strip()) if rc == 0 and out.strip().isdigit() else None
        findings.append((PASS, "Using the bundled demo answers" + (f" (N = {n})." if n else ".")))
        return findings, n
    if answers is None:
        level = WARN
        return [(level, "No --dataset or --answers given: the CLI will use the bundled demo answers, "
                        "not the user's data.")], None
    d = Path(answers)
    if not d.exists():
        return [(FAIL, f"Answers directory {_show(answers)} does not exist.")], None
    if not d.is_dir():
        return [(FAIL, f"{_show(answers)} is not a directory.")], None
    if not os.access(d, os.R_OK | os.X_OK):
        return [(FAIL, f"Answers directory {_show(answers)} is not readable.")], None
    try:
        files = sorted(d.glob("*.txt"))
    except OSError as exc:
        return [(FAIL, f"Cannot list {_show(answers)} ({type(exc).__name__}).")], None
    if not files:
        return [(FAIL, f"No .txt files directly inside {_show(answers)} (subdirectories and other "
                       "extensions are not used).")], None
    problems: list[str] = []
    unchecked = 0
    for f in files:
        try:
            if not f.is_file():
                problems.append(f"{_show(f.name)}: not a regular file")
            elif f.stat().st_size > MAX_CHECKED_BYTES:
                unchecked += 1
            else:
                text = f.read_bytes().decode("utf-8-sig")  # the loader's encoding
                if not text.strip():
                    problems.append(f"{_show(f.name)}: empty or blank")
        except UnicodeDecodeError:
            problems.append(f"{_show(f.name)}: not valid UTF-8")
        except OSError as exc:
            problems.append(f"{_show(f.name)}: unreadable ({type(exc).__name__})")
    if problems:
        shown = "; ".join(problems[:5]) + (f"; and {len(problems) - 5} more" if len(problems) > 5 else "")
        return [(FAIL, f"{len(problems)} of {len(files)} answer file(s) would stop the run: {shown}.")], None
    findings = [(PASS, f"{len(files)} readable, non-empty UTF-8 .txt answer file(s) (N = {len(files)}); "
                       "the file name without .txt is each answer's id.")]
    if unchecked:
        findings.append((WARN, f"{unchecked} file(s) over {MAX_CHECKED_BYTES // (1024 * 1024)} MiB were not decoded."))
    return findings, len(files)


def check_report_dir(report: str | None) -> list[Finding]:
    findings: list[Finding] = []
    supplied = report is not None
    d = Path(report if supplied else DEFAULT_REPORT)
    label = _show(d)
    if not supplied:
        findings.append((WARN, f"No --report given: the CLI default `{DEFAULT_REPORT}` in the current "
                               "directory would be used. Choose a new, dedicated directory instead."))
    parent_link = _symlinked_parent_failure("--report", d)
    if parent_link:  # nothing below a symlinked parent is inspected
        return findings + parent_link
    if d.is_symlink():  # not followed: its target is never inspected, listed or written
        return findings + [(FAIL, f"Report directory {label} is a symbolic link. Preflight does not follow "
                                  "it, and a run would write through it into its target. Use a real "
                                  "directory path.")]
    if not os.path.lexists(d):
        base = _nearest_existing(d)
        ok = base.is_dir() and os.access(base, os.W_OK | os.X_OK)
        findings.append((PASS if ok else FAIL,
                         f"Report directory {label} does not exist yet; the CLI would create it"
                         + ("." if ok else f", but the nearest existing parent is not a writable directory.")))
        _add_space(findings, base)
        return findings
    if not d.is_dir():
        return findings + [(FAIL, f"Report path {label} exists but is not a directory.")]
    if not os.access(d, os.W_OK | os.X_OK):
        findings.append((FAIL, f"Report directory {label} is not writable."))
    else:
        findings.append((PASS, f"Report directory {label} exists and its permissions allow writing."))
    try:
        entries = sorted(os.listdir(d))
    except OSError as exc:
        return findings + [(FAIL, f"Cannot list {label} ({type(exc).__name__}).")]
    for name in OUTPUT_FILES:
        p = d / name
        if os.path.lexists(p):
            if p.is_symlink() or not p.is_file():
                findings.append((FAIL, f"{name} in {label} is a symlink or not a regular file; a run would "
                                       "refuse to replace it."))
            else:
                findings.append((WARN, f"{name} already exists in {label}; a completed run would replace it "
                                       "(contents not read). Use a new directory unless the user approves."))
    others = [e for e in entries if e not in OUTPUT_FILES]
    if others:
        findings.append((WARN, f"{label} is not empty ({len(others)} other entr{'y' if len(others) == 1 else 'ies'}). "
                               "Prefer a new, empty directory."))
    _add_space(findings, d)
    return findings


def _add_space(findings: list[Finding], where: Path) -> None:
    try:
        free = shutil.disk_usage(where).free // (1024 * 1024)
        findings.append((INFO, f"About {free} MiB free on that volume; a permission check cannot "
                               "guarantee enough space for the run."))
    except OSError:
        pass


def check_calibration(path: str | None) -> list[Finding]:
    findings: list[Finding] = []
    p = Path(path if path is not None else DEFAULT_CALIBRATION)
    label = _show(p)
    if path is None:
        findings.append((WARN, f"No --calibration-path given: the CLI default `{DEFAULT_CALIBRATION}` in the "
                               "current directory would be read or created. Use a path inside the run's "
                               "own directory."))
    parent_link = _symlinked_parent_failure("--calibration-path", p)
    if parent_link:  # nothing below a symlinked parent is inspected
        return findings + parent_link
    if p.is_symlink():  # checked first, whether it dangles or points at a file or directory
        return findings + [(FAIL, f"Calibration path {label} is a symbolic link. Preflight does not follow "
                                  "it, and a run could read, or replace, whatever it points to. Use a "
                                  "regular file path.")]
    if os.path.lexists(p):
        if p.is_dir():
            return findings + [(FAIL, f"Calibration path {label} is a directory.")]
        findings.append((WARN, f"Calibration file {label} already exists (contents not read). It would be "
                               "reused if it provably matches the evaluator, K and answers (and the seed, if "
                               "one is passed), and a mismatch stops the run. Replacing it needs "
                               "--recalibrate, which needs the user's approval."))
        return findings
    parent = p.parent
    if not parent.exists():
        return findings + [(FAIL, f"The parent directory of the calibration path ({_show(parent)}) does not "
                                  "exist. The CLI would run the whole calibration (costly for a remote "
                                  "evaluator) and only then fail to save it. Create the directory first.")]
    if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
        return findings + [(FAIL, f"The parent of the calibration path ({_show(parent)}) is not a writable "
                                  "directory.")]
    return findings + [(PASS, f"Calibration file {label} does not exist and its parent directory is "
                              "writable, so a new calibration can be saved there.")]


def estimate(n: int | None, k: int) -> list[Finding]:
    if n is None:
        return []
    return [(INFO, f"Estimated evaluator calls for N = {n}, K = {k}: new calibration {n * k} (0 if an "
                   f"existing compatible calibration is reused) + {n} scoring the references + at most "
                   f"{4 * n} scoring variants. Cost depends on tokens, pricing and any provider retries. "
                   "The CLI's own `run --estimate` prints the exact count and the evaluator's cost "
                   "estimate and makes no calls; use that number, not this one.")]


# --- driver --------------------------------------------------------------------------------

def run_checks(args: argparse.Namespace) -> list[Finding]:
    findings = check_python()
    package, installed = check_package()
    findings += package
    if installed:
        findings += check_cli()
    effective = "fixture" if args.demo else args.evaluator
    findings += check_evaluator(args.evaluator, args.demo)
    sources = [name for name, given in (("--demo", args.demo), ("--answers", args.answers is not None),
                                        ("--dataset", args.dataset is not None)) if given]
    if len(sources) > 1:
        findings.append((FAIL, f"Choose one dataset source; got {' and '.join(sources)}. The CLI refuses this."))
    elif args.dataset is not None:
        dataset, n = check_dataset(args.dataset)
        findings += dataset
        findings += estimate(n, args.k_runs)
    elif installed or not args.demo:
        answers, n = check_answers(args.answers, args.demo, effective)
        findings += answers
        findings += estimate(n, args.k_runs)
    findings += check_report_dir(args.report)
    findings += check_calibration(args.calibration_path)
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Exit codes: 0 no failed check, 1 at least one FAIL, 2 usage error.")
    parser.add_argument("--evaluator", default="fixture", help="fixture, or module:ClassName for the user's own evaluator (default: fixture)")
    parser.add_argument("--dataset", help="directory containing items.jsonl (id, answer, optional question and reference_answer)")
    parser.add_argument("--demo", action="store_true", help="plan a run with the bundled demo answers")
    parser.add_argument("--answers", help="legacy: directory of .txt reference answers")
    parser.add_argument("--report", help="directory the run would write its three outputs into")
    parser.add_argument("--calibration-path", help="calibration file the run would reuse or create")
    parser.add_argument("--k-runs", type=int, default=DEFAULT_K, help=f"K, for the call estimate (default {DEFAULT_K})")
    args = parser.parse_args(argv)
    if args.k_runs < 2:
        parser.error("--k-runs must be at least 2")

    print("EvalGuard (evalharness) preflight (read-only: no files created or changed, no API calls)")
    findings = run_checks(args)
    for level, message in findings:
        print(f"[{level}] {message}")
    counts = {lv: sum(1 for f in findings if f[0] == lv) for lv in (PASS, WARN, FAIL)}
    tail = ("Do not start the run until every FAIL is resolved." if counts[FAIL] else
            "No blocking problem found; that is not a guarantee that the run is safe or will succeed. "
            "Read every WARN.")
    print(f"Result: {counts[PASS]} pass, {counts[WARN]} warning(s), {counts[FAIL]} failure(s). {tail}")
    print("Not checked: whether any credential is valid, network access, free disk space, the evaluator's "
          "behaviour, the rubric, data sensitivity, calibration compatibility, or the contents of "
          "existing files.")
    return 1 if counts[FAIL] else 0


if __name__ == "__main__":
    sys.exit(main())
