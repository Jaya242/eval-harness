"""End-to-end reproducibility: separate Python processes, different PYTHONHASHSEED."""
import os
import re
import subprocess
import sys

_GENERATED = re.compile(r"^Generated: .*$", re.MULTILINE)
# How the seed was obtained (generated vs --seed) is part of the report's provenance, and
# is the one thing a replay is meant to differ in.
_SEED_SOURCE = re.compile(r"^(- \*\*Random seed\*\*: \d+) \(.*\)$", re.MULTILINE)
# ... and the seed source is hashed, so the results checksum differs with it.
_CHECKSUM = re.compile(r"(`content_sha256` of `results.json`\): )`[0-9a-f]{64}`")


def _run(tmp_path, tag, *args, hash_seed="random"):
    """Run the demo CLI in a fresh process; return (report text, calibration bytes, stdout)."""
    out_dir, cal = tmp_path / f"out-{tag}", tmp_path / f"cal-{tag}.json"
    cmd = [
        sys.executable, "-m", "evalharness", "run", "--demo",
        "--report", str(out_dir), "--calibration-path", str(cal), *args,
    ]
    env = {**os.environ, "PYTHONHASHSEED": hash_seed}
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    report = (out_dir / "reliability_report.md").read_text(encoding="utf-8")
    report = _GENERATED.sub("Generated: <masked>", report)
    report = _CHECKSUM.sub(r"\1`<sha>`", _SEED_SOURCE.sub(r"\1 (<source>)", report))
    return report, cal.read_bytes(), proc.stdout


def test_same_seed_gives_identical_report_and_calibration_across_processes(tmp_path):
    runs = [_run(tmp_path, h, "--seed", "123", hash_seed=h) for h in ("1", "2", "random")]
    assert runs[0][0] == runs[1][0] == runs[2][0]
    assert runs[0][1] == runs[1][1] == runs[2][1]


def test_different_seed_changes_results(tmp_path):
    a = _run(tmp_path, "a", "--seed", "123")
    b = _run(tmp_path, "b", "--seed", "124")
    assert a[1] != b[1]


def test_random_seed_is_printed_and_replayable(tmp_path):
    first = _run(tmp_path, "first")
    match = re.search(r"Using random seed (\d+)", first[2])
    assert match, first[2]
    replay = _run(tmp_path, "replay", "--seed", match.group(1), hash_seed="7")
    assert replay[0] == first[0]
    assert replay[1] == first[1]


def test_explicit_seed_prints_no_random_seed_notice(tmp_path):
    assert "Using random seed" not in _run(tmp_path, "x", "--seed", "5")[2]


def test_calibrate_command_is_reproducible_across_processes(tmp_path):
    outs = []
    for i, h in enumerate(("1", "2")):
        cal = tmp_path / f"c{i}.json"
        subprocess.run(
            [sys.executable, "-m", "evalharness", "calibrate", "--demo", "--seed", "9", "--out", str(cal)],
            env={**os.environ, "PYTHONHASHSEED": h}, capture_output=True, text=True, check=True,
        )
        outs.append(cal.read_bytes())
    assert outs[0] == outs[1]
