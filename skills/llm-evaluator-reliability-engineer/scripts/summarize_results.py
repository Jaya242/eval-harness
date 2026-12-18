#!/usr/bin/env python3
"""Read-only summary of one EvalHarness ``results.json``, for an AI coding agent.

It loads the file through the project's own ``RunResults.from_json`` (schema, cross-field
checks) and ``verify_content_sha256`` (checksum), and prints only what that validated
record stores: metadata and the stored metrics. It parses nothing itself, recomputes no
metric, applies no threshold, and never says the evaluator is correct: the numbers describe
consistency and sensitivity on one answer set. Nothing is printed for a file that fails
validation or whose checksum does not match, so a bad file can never read as a finding.

A file existing, or even loading, does not show that a run succeeded. This script does not
see the CLI's exit code or the two report files; check those separately. A checksum guards
against accidental change, not tampering.

What the checksum covers: ``content_sha256`` is computed over the experiment and its results,
and EXCLUDES the whole ``execution`` block (generated time, duration, calibration source,
evaluator call counts) and the experiment's ``harness_version`` and ``python_version``. Those
are stored values: they are printed under their own heading, "Stored, NOT covered by the
checksum", and can be edited without the checksum noticing. Everything under "Checksum-verified
content", and every metric, is covered. The checksum design is the project's and is unchanged.

Exit codes (each is also printed on the last line):
  0  completed run, valid schema, checksum matches: the summary is presentable as findings
  1  failed run (valid and checksum-verified): progress and error records only, no findings
  2  usage error
  3  the file cannot be used: missing, not a regular file, a symlink (the file or any parent
     directory), unreadable, empty, or larger than the project's results size limit (it is not read past that limit)
  4  the content is not a results file this harness version supports: not JSON, not UTF-8,
     wrong kind, a newer schema_version, or it fails validation
  5  the checksum does not match the content: do not trust the file
  6  the evalharness package cannot be imported by this interpreter

File safety: no symlink is followed anywhere in the path you type. Where the platform supports
``dir_fd`` and ``O_NOFOLLOW`` (Linux, macOS), every component after the starting point is opened
relative to the previous one with ``O_NOFOLLOW``, so a symlink in the final component or in ANY
parent directory is refused by the open itself, with no check-then-open gap along the chain. The
starting point is the working directory for a relative path (the working directory and its
ancestors are not examined) and ``/`` for an absolute one. The only symlinks tolerated are macOS's
root-level ``/tmp``, ``/var`` and ``/etc``, and only when the link text, read without following it,
is exactly ``private/<name>``: the alias itself is never opened. ``/private`` and then ``<name>``
are opened directly with ``O_NOFOLLOW``, so retargeting the alias after that check cannot redirect
the read (it reads the canonical ``/private/<name>`` either way). ``..`` is resolved by the OS
physically. Where those facilities are missing, it falls back to checking each
component with ``lstat`` before opening: that refuses the same paths but has a check-then-open
window, so it protects only against a symlink that exists when the check runs. Neither mode
protects against hard links, bind mounts or a file replaced by another regular file.

Read-only: it opens the one file for reading and writes nothing: no file or directory is
created, modified or deleted, and bytecode writing is switched off before the package is
imported. It does not explicitly read environment variables or make network or evaluator calls,
and prints nothing from the environment (libraries it imports may read the environment on their
own). Standard library plus the installed ``evalharness`` package.

Privacy: the output is ASCII only. It contains no raw answers (the file stores none), prints no
environment values, and shows the input file by its base name only. It does NOT guarantee that
no local path appears: the free-form labels the file itself stores are filtered heuristically
(below), and an extensionless relative path can remain visible. The only free-form values it can
print are ones the file itself stores: the evaluator name and
identity, rubric and criterion names, perturbation names and a few reference ids for
errors. Each is escaped, truncated and, when it looks like a path, replaced. Only the
evaluator name, identity and version labels pass the project's strict label rules (heuristics,
not a guarantee); criterion, rubric and perturbation names and reference ids are free text.
Path detection is a heuristic with a known limit: absolute paths, ``~``, drive letters, ``..``
and backslashes, HTTP(S) URLs (including ``https:``, percent-encoded ``https%3A`` and ``www.`` hosts,
anywhere in the text), hidden or OS-directory first segments, and slash-containing values whose
last part has a file extension (``private-project/results/key.txt``) are replaced; a relative
path with no extension and no such segment (``private-project/results``) cannot be told from a
model id such as ``org/model-v2`` and is shown (escaped). The output says so. Review labels
before sharing the output outside the project. Exception text, from this script or from
validation, is never printed.

Usage (``<skill-dir>`` is the directory that contains SKILL.md; use the Python interpreter of
the environment where ``evalharness`` is installed):

  python <skill-dir>/scripts/summarize_results.py runs/audit-seed7/results.json
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # importing the package must not write __pycache__ into the project

import argparse
import errno
import json
import os
import re
import stat

EXIT_OK, EXIT_FAILED_RUN, EXIT_USAGE, EXIT_FILE, EXIT_INVALID, EXIT_CHECKSUM, EXIT_IMPORT = range(7)
MAX_LABEL = 60
MAX_SHOWN_ERRORS = 5
MAX_SHOWN_IDENTITY = 10

_ABSOLUTE = re.compile(r"(^|[\s:=,;(\[])(~|/|[A-Za-z]:[\\/])|\\|\.\.[/\\]")
# An HTTP(S) URL or web host anywhere in the text: the scheme (also percent-encoded, or missing its
# slashes), or a "www." host. Explicit, so it does not depend on the absolute-path pattern above.
_URL = re.compile(r"(?i)\bhttps?(?::|%3a)|\bwww\.[a-z0-9-]+\.[a-z]{2,}")
_TOKEN_SPLIT = re.compile(r"""[\s:=,;()\[\]'"<>|]+""")
# File-like endings for a slash-containing token (documents, configs, secrets, scripts, archives).
# Deliberately not model-file extensions (gguf, bin, pt): they appear in legitimate model labels.
_FILE_EXTENSIONS = frozenset(
    "txt json jsonl md csv tsv yaml yml toml ini cfg conf log py sh pem key crt cer env pkl db sqlite zip tar gz".split())
# First directory names that mean "a path on someone's machine" (the project's own list).
_OS_DIRECTORIES = frozenset(
    "users user home root etc var tmp usr opt mnt media private volumes library windows programdata proc dev "
    "sys srv boot bin sbin lib applications system documents downloads desktop appdata".split())

CAVEATS = (
    "These numbers describe consistency and sensitivity on this answer set, not correctness: an "
    "evaluator can be consistently wrong.",
    "N is the sample size. No confidence intervals are computed, and no passing threshold is applied.",
    "One run is one data point.",
)
LABELS_NOTICE = (
    "Labels (evaluator, identity, criteria, perturbation names, reference ids) are shown as stored, escaped. "
    "Absolute and file-like paths are hidden, but a relative path with no file extension (dir/sub) cannot be "
    "told from a model id such as org/model-v2 and is shown: review labels before sharing this output."
)
DERIVED_COMPLETED = (
    "Everything below this line (variants, headline metrics, warnings, noise floor, per-perturbation summaries "
    "and skipped-variant reasons) is derived from checksum-covered content."
)
DERIVED_FAILED = (
    "Everything below this line (progress counts and recorded errors) is derived from checksum-covered content."
)
NOT_VERIFIED = (
    "Not verified here: the CLI exit code, that reliability_report.md and reliability_report.html "
    "exist, and that this file belongs to the run just launched (compare 'Generated' with the run "
    "time). A checksum guards against accidental change, not tampering."
)
WARNING_TEXT = {  # fixed text per stored warning code
    "target_recall_unachieved": "No threshold reaches the target recall on this test set.",
    "no_preserving_variants": "No meaning-preserving variant was scored, so the invariance rate is undefined.",
    "no_mutating_variants": "No meaning-changing variant was scored, so regression detection is undefined.",
    "all_epsilon_zero": "The measured noise was zero on every criterion, so any change counts as drift; "
                        "that is not evidence of a perfectly stable evaluator.",
}


# --- safe text -------------------------------------------------------------------------------

def looks_like_path(text: str) -> bool:
    """Heuristic. True for absolute paths, ``~``, drive letters, ``..``, backslashes, HTTP(S) URLs, ``www.``
    hosts, and for a
    slash-containing word that has a hidden or OS-directory segment or ends in a file extension.
    False for ``org/model-v2``; also False for a bare relative path such as ``dir/sub`` (a known gap)."""
    if _ABSOLUTE.search(text) or _URL.search(text):
        return True
    for token in _TOKEN_SPLIT.split(text):
        if "/" not in token:
            continue
        segments = [part for part in token.split("/") if part]
        if not segments:
            continue
        if any(part.startswith(".") for part in segments):
            return True
        if len(segments) > 1 and segments[0].lower() in _OS_DIRECTORIES:
            return True
        last = segments[-1].rsplit(".", 1)
        if len(last) == 2 and last[1].lower() in _FILE_EXTENSIONS:
            return True
    return False


def safe(value: object, limit: int = MAX_LABEL) -> str:
    """Stored text as short ASCII-only text with no control characters; path-like text is replaced."""
    text = str(value)
    if looks_like_path(text):
        return "<path-like value hidden>"
    text = ascii(text)[1:-1]
    return text if len(text) <= limit else text[: limit - 3] + "..."


def num(value: float | None, places: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{places}f}"


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def rate_text(hits: int, total: int, rate: float | None) -> str:
    return f"{hits}/{total} = {pct(rate)}" if total else "n/a (0 variants)"


# --- reading the file ------------------------------------------------------------------------

class Refusal(Exception):
    """A problem with the input, carrying the exit code and a fixed message."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


# Opening every component relative to the previous one needs dir_fd and O_NOFOLLOW (POSIX).
_SECURE_WALK = (os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY"))
_ALIAS_NAMES = ("tmp", "var", "etc")  # macOS: /tmp, /var, /etc are symlinks to /private/<name>
_ROOT = os.sep  # where an absolute path starts (a module constant so tests can use a fake root)


def _is_system_alias(name: str, dir_fd: int | None = None) -> bool:
    """True if ``name`` is a root-level macOS alias: one of three names whose link text, read without
    following it, is exactly ``private/<name>``. ``dir_fd`` is the root directory when given."""
    if name not in _ALIAS_NAMES:
        return False
    try:
        target = os.readlink(name, dir_fd=dir_fd) if dir_fd is not None else os.readlink(os.path.join(_ROOT, name))
    except OSError:  # not a symlink, or unreadable
        return False
    return target in (f"private/{name}", f"/private/{name}")


def _path_parts(raw_path: str) -> tuple[bool, list[str]]:
    return os.path.isabs(raw_path), [part for part in raw_path.split(os.sep) if part not in ("", ".")]


def _is_symlink_at(name: str, dir_fd: int) -> bool:
    """Only chooses the message after an open refused; the refusal itself never depends on this."""
    try:
        return stat.S_ISLNK(os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode)
    except OSError:
        return False


_PARENT_SYMLINK = "A parent directory in the path is a symbolic link, so the file was not read. Pass a path with no symlinked directories."


def _open_canonical_alias(name: str, root_fd: int) -> int:
    """An fd for ``/private/<name>``, opened through directory descriptors with O_NOFOLLOW at both
    steps. The alias ``/<name>`` is never opened, so it cannot be followed. Every descriptor opened
    here is closed on failure; the returned one belongs to the caller. Raises Refusal."""
    try:
        private_fd = os.open("private", os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY, dir_fd=root_fd)
    except OSError:
        raise Refusal(EXIT_FILE, "The path cannot be used.") from None
    try:
        return os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY, dir_fd=private_fd)
    except OSError:
        raise Refusal(EXIT_FILE, "The path cannot be used.") from None
    finally:
        os.close(private_fd)


def _open_without_following(raw_path: str) -> int:
    """A read-only fd for the file, opening each component relative to the previous one with
    O_NOFOLLOW: no symlink is followed in any component, and nothing is checked-then-opened along
    the chain. The final component is opened O_NONBLOCK so a FIFO cannot block. Raises Refusal."""
    absolute, parts = _path_parts(raw_path)
    if not parts:
        raise Refusal(EXIT_FILE, "The path is a directory; pass the results.json file inside it.")
    try:
        dir_fd = os.open(_ROOT if absolute else ".", os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        raise Refusal(EXIT_FILE, "The path cannot be used.") from None
    try:
        for index, part in enumerate(parts):
            last = index == len(parts) - 1
            flags = os.O_RDONLY | os.O_NOFOLLOW | (os.O_NONBLOCK if last else os.O_DIRECTORY)
            try:
                fd = os.open(part, flags, dir_fd=dir_fd)
            except OSError as exc:
                if not last and absolute and index == 0 and _is_system_alias(part, dir_fd):
                    fd = _open_canonical_alias(part, dir_fd)  # /private/<part>; the alias is not opened
                elif _is_symlink_at(part, dir_fd):
                    raise Refusal(EXIT_FILE, "The path is a symbolic link; EvalHarness never writes one. "
                                             "Pass the results.json file itself." if last else _PARENT_SYMLINK) from None
                elif exc.errno == errno.ENOENT:
                    raise Refusal(EXIT_FILE, "The file does not exist.") from None
                elif exc.errno == errno.ENOTDIR:
                    raise Refusal(EXIT_FILE, "A parent of the path is not a directory.") from None
                else:
                    raise Refusal(EXIT_FILE, "The file cannot be opened for reading (check its permissions).") from None
            os.close(dir_fd)
            dir_fd = fd
        return fd
    except BaseException:
        os.close(dir_fd)
        raise


def _symlinked_parent_by_lstat(raw_path: str) -> bool:
    """Fallback walk (no dir_fd): True if an existing parent component is a symlink. Check-then-open."""
    absolute, parts = _path_parts(raw_path)
    current = _ROOT if absolute else os.getcwd()
    for index, part in enumerate(parts[:-1]):
        current = os.path.join(current, part)
        if part != ".." and os.path.islink(current) and not (absolute and index == 0 and _is_system_alias(part)):
            return True
    return False


def _open_fallback(raw_path: str) -> int:
    if _symlinked_parent_by_lstat(raw_path):
        raise Refusal(EXIT_FILE, _PARENT_SYMLINK)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        return os.open(raw_path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise Refusal(EXIT_FILE, "The path is a symbolic link.") from None
        raise Refusal(EXIT_FILE, "The file cannot be opened for reading (check its permissions).") from None


def read_text(raw_path: str, limit: int) -> str:
    """The file's text, read once, bounded by ``limit`` bytes. Raises Refusal; the message never
    contains the path or any system error text."""
    try:
        st = os.lstat(raw_path)
    except FileNotFoundError:
        raise Refusal(EXIT_FILE, "The file does not exist.") from None
    except (OSError, ValueError):
        raise Refusal(EXIT_FILE, "The path cannot be used.") from None
    if stat.S_ISLNK(st.st_mode):
        raise Refusal(EXIT_FILE, "The path is a symbolic link; EvalHarness never writes one. "
                                 "Pass the results.json file itself.")
    if stat.S_ISDIR(st.st_mode):
        raise Refusal(EXIT_FILE, "The path is a directory; pass the results.json file inside it.")
    if not stat.S_ISREG(st.st_mode):
        raise Refusal(EXIT_FILE, "The path is not a regular file.")
    too_big = Refusal(EXIT_FILE, f"The file is larger than the {limit}-byte limit for a results file, "
                                 "so it was not read.")
    fd = _open_without_following(raw_path) if _SECURE_WALK else _open_fallback(raw_path)
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise Refusal(EXIT_FILE, "The path is not a regular file.")
        if os.fstat(handle.fileno()).st_size > limit:
            raise too_big
        try:
            data = handle.read(limit + 1)  # bounded even if the file grows meanwhile
        except OSError:
            raise Refusal(EXIT_FILE, "The file could not be read.") from None
    if len(data) > limit:
        raise too_big
    if not data.strip():
        raise Refusal(EXIT_FILE, "The file is empty.")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise Refusal(EXIT_INVALID, "The file is not valid UTF-8, so it is not a results file.") from None


def load(text: str, run_results, supported_version: int, kind: str):
    """``run_results.from_json(text)``, or Refusal(4) with a fixed message. A peek at
    schema_version and kind only chooses *which* message; no value is taken from it."""
    try:
        return run_results.from_json(text)
    except Exception as exc:  # validation errors, recursion limits: none of their text is shown
        try:
            not_json = any(e.get("type") == "json_invalid" for e in exc.errors())  # type: ignore[attr-defined]
        except Exception:
            not_json = False
        if not_json:
            raise Refusal(EXIT_INVALID, "The file is not valid JSON, so it is not a results file.") from None
        reason = "The content fails this harness version's results validation."
        try:
            peek = json.loads(text)
        except Exception:
            peek = None
        if isinstance(peek, dict):
            version = peek.get("schema_version")
            if peek.get("kind") != kind:
                reason = "The file is not an EvalHarness run-results file (its kind does not match)."
            elif isinstance(version, int) and not isinstance(version, bool) and version > supported_version:
                reason = (f"The file's schema_version is newer than the {supported_version} this harness "
                          "supports; use the harness version that wrote it, or reinstall a newer one.")
        elif peek is not None:
            reason = "The file is not an EvalHarness run-results file (it is not a JSON object)."
        raise Refusal(EXIT_INVALID, reason) from None


# --- rendering (only stored fields) -----------------------------------------------------------

def _run_lines(r) -> list[str]:
    """The run block in two parts. The checksum covers the first; the second is stored-only."""
    e, x = r.experiment, r.execution
    source = ("bundled demo answers (says nothing about your own answers)" if r.run.dataset_source == "demo"
              else "an answers directory (path not recorded)")
    lines = ["Checksum-verified content (covered by content_sha256)", f"  Evaluator: {safe(e.evaluator_name)}"]
    items = sorted(e.evaluator_identity.items())
    for key, value in items[:MAX_SHOWN_IDENTITY]:
        lines.append(f"    identity {safe(key)}: {safe(value, 100)}")
    if len(items) > MAX_SHOWN_IDENTITY:
        lines.append(f"    ... {len(items) - MAX_SHOWN_IDENTITY} more identity field(s) not shown")
    if e.evaluator_name == "fixture":
        lines.append("    The fixture evaluator is simulated: it exercises the harness, not a real evaluator.")
    lines += [
        f"  Dataset: {source}; N = {e.n_reference_answers} reference answers; K = {e.k_runs_per_answer} runs per answer",
        f"  Seed: {r.run.seed.value} ({r.run.seed.source})",
        f"  Calibration reference: sha256 {r.calibration.sha256}",
        f"  Rubric: {safe(r.rubric.name)}, scale {r.rubric.scale_min}-{r.rubric.scale_max}, "
        f"criteria: {', '.join(safe(c) for c in r.experiment.criteria)}",
        f"  Content sha256: {r.content_sha256}",
    ]
    calibration = ("computed in this run" if x.calibration_source == "computed"
                   else "loaded from an earlier calibration file")
    calls = ", ".join(f"{safe(k)}={v}" for k, v in sorted(x.evaluator_calls.items())) or "none"
    lines += [
        "",
        "Stored, NOT covered by the checksum (execution metadata and provenance; shown as stored, "
        "and an edit to any of it would not be detected)",
        f"  Calibration source: {calibration}",
        f"  Evaluator calls recorded: {calls} (total {sum(x.evaluator_calls.values())})",
        f"  Generated: {safe(x.generated_at)}; duration {num(x.duration_seconds, 1)} s",
        f"  Harness version: {safe(e.harness_version)}; Python version: {safe(e.python_version)}",
    ]
    c = getattr(x, "cost", None)
    if c is not None:  # absent in results written before cost approval existed
        if c.estimated_amount is None:
            estimate = "cost unknown (the evaluator gave no estimate; unknown is not zero)"
        else:
            estimate = (f"estimated {num(c.estimated_amount, 4)} {safe(c.currency)} before the run "
                        f"({safe(c.basis)}); an estimate, not a bill")
        lines.append(f"  Cost and approval: {c.planned_calls} planned calls; {estimate}; "
                     f"approval {safe(c.approval)}"
                     + ("; run allowed with --accept-unknown-cost" if c.unknown_cost_accepted else ""))
    return lines


def _counts(r) -> str:
    s = r.summary
    return (f"{s.n_references} reference(s) x {s.n_perturbations} perturbation(s) = {s.n_variants} variants: "
            f"scored {s.scored}, skipped {s.skipped}, errors {s.errors}, not attempted {s.not_attempted}")


def render_completed(r) -> list[str]:
    m, inv, reg = r.metrics, r.metrics.invariance, r.metrics.regression
    out = ["STATUS: COMPLETED. Schema valid; the content checksum matches. The checksum covers the content under "
           "'Checksum-verified content' and every metric below, not the 'Stored, NOT covered' fields.", ""]
    out += _run_lines(r)
    out += ["", DERIVED_COMPLETED, ""]
    out += ["Variants: " + _counts(r), "", "Headline metrics (stored values)"]
    out.append("  Invariance rate: " + (
        f"{rate_text(inv.within_tolerance, inv.total, inv.rate)} meaning-preserving variants within epsilon on all criteria"
        if inv.total else "n/a (no meaning-preserving variant was scored)"))
    if not reg.defined:
        out.append(f"  Regression precision at recall {reg.target_recall:.2f}: n/a (no meaning-changing variant was scored)")
    else:
        threshold = "none (nothing flagged)" if reg.threshold is None else num(reg.threshold, 4)
        out.append(f"  Regression precision at recall {reg.target_recall:.2f}: {pct(reg.precision)} "
                   f"(achieved recall {num(reg.achieved_recall, 2)}, threshold {threshold}; "
                   f"TP={reg.true_positives}, FP={reg.false_positives}, FN={reg.false_negatives})")
        out.append("  Target recall: " + ("achieved" if reg.achieved_target else
                                          "NOT achieved on this test set (precision above is at the best recall reachable)"))
    for code in r.warnings:
        out.append(f"  Warning {safe(code)}: {WARNING_TEXT.get(code, 'see the harness documentation')}")
    out += ["", "Noise floor from calibration (sigma; epsilon = 3 sigma is the invariance tolerance)"]
    for name in r.experiment.criteria:
        nf = r.calibration.noise_floor[name]
        out.append(f"  {safe(name)}: sigma {num(nf.sigma)}, epsilon {num(nf.epsilon)}")
    out += ["", "Per perturbation (rate = share within epsilon for 'preserve', share flagged for 'mutate'; "
                "drift = mean absolute score change per criterion)"]
    for p in r.perturbations:
        rate = p.invariance if p.expected_effect == "preserve" else p.flag_rate
        aim = ""
        if p.expected_effect == "mutate":
            aim = f", {safe(p.expected_direction)} on {safe(p.target_criterion)}"
        c = p.counts
        head = (f"  {safe(p.name)} [{p.expected_effect}{aim}] scored {c.scored}, skipped {c.skipped}, "
                f"errors {c.errors}, not attempted {c.not_attempted}; ")
        if rate is None:
            out.append(head + "no scored variants")
        else:
            drift = ", ".join(f"{safe(k)} {num(v)}" for k, v in p.drift.items()) if p.drift else "n/a"
            out.append(head + f"rate {rate_text(rate.hits, rate.total, rate.rate)}; drift {drift}")
    reasons: dict[str, int] = {}
    for item in r.items:
        if item.status == "skipped":
            reasons[safe(item.skip_reason)] = reasons.get(safe(item.skip_reason), 0) + 1
    if reasons:
        out += ["", "Skipped variants by reason (a skipped variant is not scored)"]
        out += [f"  {reason}: {count}" for reason, count in sorted(reasons.items())]
    out += ["", "Reading these numbers"] + [f"  - {c}" for c in CAVEATS] + ["", LABELS_NOTICE, "", NOT_VERIFIED]
    return out


def render_failed(r) -> list[str]:
    out = ["STATUS: FAILED. The run did NOT complete. There are no metrics and no findings; the counts below "
           "show how far it got, not how reliable the evaluator is. Schema valid; the content checksum matches, but it "
           "does not cover the 'Stored, NOT covered' fields.", ""]
    out += _run_lines(r)
    out += ["", DERIVED_FAILED]
    refs = r.references
    scored_refs = sum(1 for x in refs if x.status == "scored")
    out += ["", f"Progress: {scored_refs} of {len(refs)} reference answers scored; " + _counts(r), "",
            f"Recorded errors: {len(r.errors)}"]
    for e in r.errors[:MAX_SHOWN_ERRORS]:
        where = f"reference {safe(e.reference_id)}" + (f", perturbation {safe(e.perturbation)}" if e.perturbation else "")
        out.append(f"  stage {safe(e.stage)}, category {safe(e.category)}, exception type {safe(e.type)} ({where})")
        out.append(f"    {safe(e.description, 120)}")
    if len(r.errors) > MAX_SHOWN_ERRORS:
        out.append(f"  ... {len(r.errors) - MAX_SHOWN_ERRORS} more error(s) not shown")
    out += ["", "Exception messages are never stored, so the cause cannot be read from this file. Do not present "
                "reliability_report.* files in the same directory as this run's: any there are from an earlier run.",
            "", LABELS_NOTICE]
    return out


# --- main ------------------------------------------------------------------------------------

def summarize(raw_path: str) -> tuple[int, list[str]]:
    """(exit code, output lines) for one results file. Never raises for bad input."""
    try:
        from evalharness.results import RESULTS_KIND, RESULTS_SCHEMA_VERSION, RunResults
        from evalharness.results_io import MAX_RESULTS_BYTES
    except Exception:  # ImportError, or a broken install; the text is not shown
        return EXIT_IMPORT, ["evalharness cannot be imported by this interpreter. Run this script with the "
                             "Python of the environment where it is installed; do not install anything "
                             "without the user's approval."]
    try:
        text = read_text(raw_path, MAX_RESULTS_BYTES)
        results = load(text, RunResults, RESULTS_SCHEMA_VERSION, RESULTS_KIND)
    except Refusal as refusal:
        return refusal.code, [f"NOT USABLE: {refusal.message}", "No results are presented from this file."]
    try:
        intact = results.verify_content_sha256()
    except Exception:
        intact = False
    if not intact:
        return EXIT_CHECKSUM, ["INVALID: the content checksum does not match the content (the file was "
                               "edited or written by a different harness version).",
                               "No results are presented from this file. Rerun the experiment."]
    if results.status == "completed" and results.metrics is not None:
        return EXIT_OK, render_completed(results)
    return EXIT_FAILED_RUN, render_failed(results)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="summarize_results.py", description=__doc__.split("\n\n")[0],
        epilog="Exit: 0 completed and verified; 1 failed run; 2 usage; 3 file unusable; 4 invalid or "
               "unsupported content; 5 checksum mismatch; 6 evalharness not importable.")
    parser.add_argument("results", metavar="RESULTS_JSON", help="path to an existing results.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    code, lines = summarize(args.results)
    name = safe(os.path.basename(args.results) or "results", 80)
    print(f"EvalHarness results summary - file: {name}")
    print("\n".join(lines))
    print(f"exit code {code}")
    return code


if __name__ == "__main__":
    sys.exit(main())
