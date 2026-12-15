"""Writing ``results.json``: the one place a ``RunResults`` reaches the filesystem.

The text always comes from ``RunResults.to_json()``, which validates the object
strictly and checks its checksum immediately before anything is written; no other
serialiser is used.

Publishing follows the calibration file's rules (see ``Calibration.save``): the text is
written and fsynced to a temp file in the destination directory, then published
atomically, so the destination is never half-written and a failure leaves no temp file.

Overwrite policy: ``results.json`` sits in the report directory, which a user re-runs
into, so replacing the previous run's results is normal - but only a file that *is* a
previous EvalHarness results file. ``previous_results_status`` loads whatever is there
through ``RunResults.from_json``; a file that does not load (some other file, a
directory, a symlink, a corrupt or newer-schema file, one larger than
``MAX_RESULTS_BYTES``) is never replaced and is never read past that limit.

A *failed* run never replaces a *completed* one, whatever the caller does: that rule
lives in ``save_results`` itself (``PreviousResultsKept``). A failed result may create
the file or replace an earlier failed one; a completed result replaces either.

A missing destination is created with a hard link, which fails if anything appeared in
the meantime, so new-file publication is race-safe. Replacing uses ``os.replace`` after
checking again; that check and the replace are not one atomic step, so a file swapped
in between those two instants could still be replaced. That window is accepted and
deliberately not closed with locking or a move-aside scheme.
"""
from __future__ import annotations

import contextlib
import os
import tempfile
from pathlib import Path

from pydantic import ValidationError

from evalharness.calibration import _create_exclusive, _destination_mode, _fsync_directory
from evalharness.results import RunResults

RESULTS_FILENAME = "results.json"

# The largest results file read (as an existing destination) or written. A results
# file is about 1 KiB per scored variant plus a small header, so 32 MiB is far beyond a
# realistic run (tens of thousands of variants) while still bounding memory. Over the
# limit the destination is refused unread, and a new file that big is not written.
MAX_RESULTS_BYTES = 32 * 1024 * 1024


class PreviousResultsKept(ValueError):
    """A failed result was not saved because a completed one is already there."""

    def __init__(self) -> None:
        super().__init__("Previous completed results kept; partial results not saved.")


def previous_results_status(path: Path) -> str | None:
    """None if nothing exists at ``path``; else the ``status`` of the EvalHarness results
    file there. Raises ValueError (naming no file contents) if what is there is not one."""
    path = Path(path)
    if not (path.exists() or path.is_symlink()):
        return None
    refusal = ValueError(
        f"'{path}' already exists and is not a results file written by this version of "
        "EvalHarness, so it was not modified. Move or delete it, or choose another --report directory."
    )
    if path.is_symlink() or not path.is_file():
        raise refusal
    too_big = ValueError(
        f"'{path}' is larger than the {MAX_RESULTS_BYTES}-byte limit for a results file, so it "
        "was not read or modified. Move or delete it, or choose another --report directory."
    )
    try:
        with open(path, "rb") as f:
            if os.fstat(f.fileno()).st_size > MAX_RESULTS_BYTES:
                raise too_big
            data = f.read(MAX_RESULTS_BYTES + 1)  # bounded even if the file grows meanwhile
        if len(data) > MAX_RESULTS_BYTES:
            raise too_big
        return RunResults.from_json(data.decode("utf-8")).status
    except (OSError, UnicodeDecodeError, ValidationError):
        raise refusal from None


def _previous_for(results: RunResults, path: Path) -> str | None:
    """Status of what is at ``path`` (see ``previous_results_status``), or raise
    ``PreviousResultsKept`` if ``results`` is a failed run and a completed one is there."""
    previous = previous_results_status(path)
    if previous == "completed" and results.status == "failed":
        raise PreviousResultsKept()
    return previous


def save_results(results: RunResults, path: Path) -> None:
    """Write ``results`` to ``path`` atomically; replace only a previous results file."""
    path = Path(path)
    text = results.to_json()  # validated and checksum-checked here, before any file exists
    if len(text.encode("utf-8")) > MAX_RESULTS_BYTES:
        raise ValueError(
            f"The results are larger than the {MAX_RESULTS_BYTES}-byte limit for a results "
            "file, so they were not saved."
        )
    _previous_for(results, path)  # refuse before creating anything
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp:
            tmp.write(text)
            tmp.flush()
            os.fsync(tmp.fileno())
        if _previous_for(results, path) is None:  # checked again just before publishing
            os.chmod(tmp_name, 0o644)  # mkstemp makes 0600
            try:
                _create_exclusive(tmp_name, path, what="results")
            except FileExistsError:
                raise ValueError(
                    f"'{path}' was created by another process while this one was running "
                    "and was not modified."
                ) from None
        else:
            os.chmod(tmp_name, _destination_mode(path))
            os.replace(tmp_name, path)
        _fsync_directory(path.parent)
    finally:
        with contextlib.suppress(OSError):  # gone after os.replace; leftover after link/failure
            os.unlink(tmp_name)
