"""CLI calibration lifecycle: reuse only when provably compatible, never overwrite
without --recalibrate, and make no evaluator/API calls before the check passes."""
import json
import re

import pytest
from typer.testing import CliRunner

from evalharness import cli
from evalharness.calibration import Calibration
from evalharness.evaluators.fixture import FixtureEvaluator
from evalharness.fixtures.loader import load_demo_answers

runner = CliRunner()
N_DEMO = len(load_demo_answers())


@pytest.fixture()
def counting(monkeypatch):
    """Route the CLI to a FixtureEvaluator that counts evaluate() calls."""

    class Counting(FixtureEvaluator):
        calls = 0

        def evaluate(self, answer):
            type(self).calls += 1
            return super().evaluate(answer)

    monkeypatch.setattr(cli, "get_evaluator", lambda name, seed=None: Counting(seed=seed))
    return Counting


@pytest.fixture()
def paths(tmp_path):
    class P:
        cal = tmp_path / "cal.json"
        out = tmp_path / "out"
        dir = tmp_path

    return P


def text(result):
    """CLI output with whitespace collapsed: Rich wraps long lines at the terminal
    width (which varies with the temp-path length), so phrases can break mid-sentence."""
    return " ".join(result.output.split())


def calibrate_cmd(paths, *extra):
    return runner.invoke(cli.app, ["calibrate", "--demo", "--out", str(paths.cal), *extra])


def run_cmd(paths, *extra):
    return runner.invoke(cli.app, [
        "run", "--demo", "--report", str(paths.out), "--calibration-path", str(paths.cal), *extra,
    ])


def snapshot(paths):
    return paths.cal.read_bytes()


def listing(paths):
    return sorted(p.name for p in paths.dir.iterdir() if p.is_file())


# --- calibrate: defaults and overwrite policy ----------------------------------

def test_calibrate_defaults_to_all_bundled_answers(paths):
    assert calibrate_cmd(paths, "--k-runs", "2", "--seed", "1").exit_code == 0
    assert Calibration.load(paths.cal).n_reference_answers == N_DEMO


def test_calibrate_n_answers_selects_first_n_and_caps_with_a_warning(paths):
    assert calibrate_cmd(paths, "--k-runs", "2", "--n-answers", "5", "--seed", "1").exit_code == 0
    assert Calibration.load(paths.cal).n_reference_answers == 5
    result = calibrate_cmd(paths, "--k-runs", "2", "--n-answers", "99", "--seed", "1", "--recalibrate")
    assert result.exit_code == 0 and "only 12 answers available" in text(result)
    assert Calibration.load(paths.cal).n_reference_answers == N_DEMO


def test_calibrate_records_experiment_and_seed(paths):
    calibrate_cmd(paths, "--k-runs", "2", "--seed", "7")
    exp = Calibration.load(paths.cal).experiment
    assert exp is not None and exp.seed == 7 and exp.k_runs_per_answer == 2
    assert listing(paths) == ["cal.json"]  # no temp files left behind


def test_calibrate_refuses_to_overwrite_without_recalibrate(paths, monkeypatch):
    calibrate_cmd(paths, "--k-runs", "2", "--seed", "1")
    before = snapshot(paths)
    # If the guard worked, no evaluator is even constructed.
    monkeypatch.setattr(cli, "get_evaluator", lambda *a, **k: pytest.fail("evaluator was built"))
    result = calibrate_cmd(paths, "--k-runs", "2", "--seed", "2")
    assert result.exit_code == 1
    assert "already exists" in text(result) and "--recalibrate" in text(result)
    assert "Traceback" not in text(result)
    assert snapshot(paths) == before


def test_calibrate_recalibrate_replaces(paths):
    calibrate_cmd(paths, "--k-runs", "2", "--seed", "1")
    before = snapshot(paths)
    result = calibrate_cmd(paths, "--k-runs", "2", "--seed", "2", "--recalibrate")
    assert result.exit_code == 0
    assert snapshot(paths) != before
    assert Calibration.load(paths.cal).experiment.seed == 2
    assert listing(paths) == ["cal.json"]


def test_calibrate_refuses_to_overwrite_even_a_corrupt_file(paths):
    paths.cal.write_text("not json", encoding="utf-8")
    result = calibrate_cmd(paths, "--k-runs", "2")
    assert result.exit_code == 1 and paths.cal.read_text(encoding="utf-8") == "not json"


# --- run: reuse and the quick-start flow ---------------------------------------

def test_quick_start_calibrate_then_run_reuses_without_recomputing(paths, counting):
    assert calibrate_cmd(paths, "--seed", "3").exit_code == 0
    before = snapshot(paths)
    counting.calls = 0
    result = run_cmd(paths)  # no --seed, no --k-runs: the documented flow
    assert result.exit_code == 0, text(result)
    assert "Using existing calibration" in text(result)
    scored = int(re.search(r"Scored (\d+) perturbed variants", text(result)).group(1))
    assert counting.calls == N_DEMO + scored  # references + variants, no calibration calls
    assert snapshot(paths) == before


def test_run_without_a_file_computes_with_default_k_and_saves(paths):
    result = run_cmd(paths, "--seed", "4")
    assert result.exit_code == 0 and "No calibration found" in text(result)
    cal = Calibration.load(paths.cal)
    assert (cal.k_runs_per_answer, cal.n_reference_answers, cal.experiment.seed) == (5, N_DEMO, 4)
    assert listing(paths) == ["cal.json"]


def test_omitted_k_inherits_and_explicit_matching_k_is_accepted(paths):
    calibrate_cmd(paths, "--k-runs", "3", "--seed", "1")
    assert run_cmd(paths).exit_code == 0
    assert run_cmd(paths, "--k-runs", "3").exit_code == 0


# --- run: mismatches are rejected, all together, with no calls ------------------

def test_dataset_mismatch_reports_every_mismatch_and_makes_no_calls(paths, counting):
    calibrate_cmd(paths, "--k-runs", "2", "--n-answers", "5", "--seed", "1")
    before = snapshot(paths)
    counting.calls = 0
    result = run_cmd(paths)
    assert result.exit_code == 1
    for field in ("n_reference_answers", "dataset_fingerprint"):
        assert field in text(result)
    assert "--recalibrate" in text(result) and "not modified" in text(result)
    assert "Traceback" not in text(result)
    assert counting.calls == 0
    assert snapshot(paths) == before and not paths.out.exists()


def test_k_mismatch_is_reported_not_ignored(paths, counting):
    calibrate_cmd(paths, "--k-runs", "3", "--seed", "1")
    before = snapshot(paths)
    counting.calls = 0
    result = run_cmd(paths, "--k-runs", "4")
    assert result.exit_code == 1
    assert "k_runs_per_answer: calibration has 3, this run has 4" in text(result)
    assert counting.calls == 0 and snapshot(paths) == before


def test_evaluator_name_mismatch_no_longer_overwrites(paths, monkeypatch):
    class Other(FixtureEvaluator):
        name = "other-eval"

    monkeypatch.setattr(cli, "get_evaluator", lambda n, seed=None: Other(seed=seed))
    calibrate_cmd(paths, "--k-runs", "2", "--seed", "1")
    before = snapshot(paths)
    monkeypatch.setattr(cli, "get_evaluator", lambda n, seed=None: FixtureEvaluator(seed=seed))
    result = run_cmd(paths)
    assert result.exit_code == 1
    assert "evaluator_name: calibration has <withheld>, this run has 'fixture'" in text(result)
    assert snapshot(paths) == before


def test_identity_change_is_a_mismatch(paths, counting, monkeypatch):
    from evalharness.evaluators import fixture

    calibrate_cmd(paths, "--k-runs", "2", "--seed", "1")
    monkeypatch.setattr(fixture, "SCORER_VERSION", "2")
    counting.calls = 0
    result = run_cmd(paths)
    assert result.exit_code == 1
    assert "evaluator_identity.scorer_version: calibration has <withheld>, this run has '2'" in text(result)
    assert counting.calls == 0


def test_mismatch_output_survives_rich_markup(paths):
    calibrate_cmd(paths, "--k-runs", "2", "--n-answers", "5", "--seed", "1")
    result = run_cmd(paths)
    assert "Error:" in text(result)  # list-like text in messages must not be eaten as markup


# --- seed policy: only an explicit --seed is compared ---------------------------

def test_generated_seed_is_never_compared(paths):
    calibrate_cmd(paths, "--k-runs", "2", "--seed", "3")
    result = run_cmd(paths)  # random seed differs from 3, and that is fine
    assert result.exit_code == 0 and "Using random seed" in text(result)


def test_explicit_matching_seed_is_accepted(paths):
    calibrate_cmd(paths, "--k-runs", "2", "--seed", "3")
    assert run_cmd(paths, "--seed", "3").exit_code == 0


def test_explicit_different_seed_is_rejected(paths, counting):
    calibrate_cmd(paths, "--k-runs", "2", "--seed", "3")
    before = snapshot(paths)
    counting.calls = 0
    result = run_cmd(paths, "--seed", "4")
    assert result.exit_code == 1
    assert "seed: calibration has 3, this run has 4" in text(result)
    assert counting.calls == 0 and snapshot(paths) == before


def test_auto_generated_calibration_seed_is_recorded_and_checked_on_explicit_request(paths):
    result = calibrate_cmd(paths, "--k-runs", "2")
    seed = int(re.search(r"Using random seed (\d+)", text(result)).group(1))
    assert Calibration.load(paths.cal).experiment.seed == seed
    assert run_cmd(paths, "--seed", str(seed + 1)).exit_code == 1
    assert run_cmd(paths, "--seed", str(seed)).exit_code == 0


# --- legacy and corrupt files ----------------------------------------------------

LEGACY = {  # the pre-metadata format, frozen
    "evaluator_name": "fixture", "n_reference_answers": N_DEMO, "k_runs_per_answer": 5,
    "sigma_per_criterion": {"understanding": 0.3, "structure": 0.2, "facts": 0.3, "depth": 0.3},
    "epsilon_per_criterion": {"understanding": 0.9, "structure": 0.6, "facts": 0.9, "depth": 0.9},
}


def test_legacy_file_is_rejected_for_reuse_and_replaced_only_by_recalibrate(paths, counting):
    paths.cal.write_text(json.dumps(LEGACY, indent=2), encoding="utf-8")
    before = snapshot(paths)
    counting.calls = 0
    result = run_cmd(paths, "--seed", "2")
    assert result.exit_code == 1
    assert "no experiment metadata" in text(result) and "--recalibrate" in text(result)
    assert counting.calls == 0 and snapshot(paths) == before

    result = run_cmd(paths, "--seed", "2", "--recalibrate")
    assert result.exit_code == 0, text(result)
    assert Calibration.load(paths.cal).experiment is not None
    assert run_cmd(paths, "--seed", "2").exit_code == 0  # the replacement is reusable


def test_corrupt_file_is_rejected_and_replaceable_only_with_recalibrate(paths, counting):
    paths.cal.write_text('{"evaluator_name": "fixture"', encoding="utf-8")
    before = snapshot(paths)
    counting.calls = 0
    result = run_cmd(paths)
    assert result.exit_code == 1 and "Invalid calibration file" in text(result)
    assert "--recalibrate" in text(result) and counting.calls == 0
    assert snapshot(paths) == before

    assert run_cmd(paths, "--recalibrate", "--seed", "1").exit_code == 0
    assert Calibration.load(paths.cal).experiment is not None


def test_non_utf8_calibration_file_is_a_clean_error(paths):
    paths.cal.write_bytes(b"\xff\xfe\x00bad")
    result = run_cmd(paths)
    assert result.exit_code == 1 and "Traceback" not in text(result)
    assert paths.cal.read_bytes() == b"\xff\xfe\x00bad"


# --- --recalibrate on run ---------------------------------------------------------

def test_run_recalibrate_replaces_a_compatible_file_and_says_so(paths, counting):
    calibrate_cmd(paths, "--k-runs", "2", "--seed", "1")
    before = snapshot(paths)
    counting.calls = 0
    result = run_cmd(paths, "--recalibrate", "--seed", "9", "--k-runs", "3")
    assert result.exit_code == 0, text(result)
    assert "replacing the calibration" in text(result)
    assert counting.calls >= N_DEMO * 3  # calibration really ran
    cal = Calibration.load(paths.cal)
    assert (cal.k_runs_per_answer, cal.experiment.seed) == (3, 9)
    assert snapshot(paths) != before


def test_run_recalibrate_without_an_existing_file_just_computes(paths):
    result = run_cmd(paths, "--recalibrate", "--seed", "2")
    assert result.exit_code == 0 and paths.cal.exists()


def test_failed_run_after_reuse_does_not_touch_the_file(paths, monkeypatch):
    calibrate_cmd(paths, "--k-runs", "2", "--seed", "1")
    before = snapshot(paths)

    class Boom(FixtureEvaluator):
        def evaluate(self, answer):
            raise TimeoutError("api timeout")

    monkeypatch.setattr(cli, "get_evaluator", lambda n, seed=None: Boom(seed=seed))
    result = run_cmd(paths)
    assert result.exit_code == 1 and "TimeoutError" in text(result)
    assert snapshot(paths) == before and listing(paths) == ["cal.json"]


def test_usage_errors_still_exit_2(paths):
    assert run_cmd(paths, "--k-runs", "1").exit_code == 2
    assert run_cmd(paths, "--seed", "-1").exit_code == 2
    assert not paths.cal.exists()


# --- remote-style evaluator: no call before the compatibility check ---------------

@pytest.fixture()
def fake_api(monkeypatch):
    """Register an unseedable evaluator whose every call raises, and count the calls."""
    from tests.evaluator_doubles import RemoteStyleEvaluator

    class Failing(RemoteStyleEvaluator):
        calls = 0

        def evaluate(self, answer):
            Failing.calls += 1
            raise RuntimeError("network disabled in tests")

    monkeypatch.setattr(cli, "get_evaluator", lambda name, seed=None: Failing())
    return Failing


def _live_calibration(path, k):
    from evalharness.experiment import build_experiment_config
    from tests.evaluator_doubles import RemoteStyleEvaluator

    experiment = build_experiment_config(RemoteStyleEvaluator(), load_demo_answers(), k, seed=None)
    sigma = {"understanding": 0.1, "structure": 0.1, "facts": 0.1, "depth": 0.1}
    Calibration(
        evaluator_name="remote-style", n_reference_answers=N_DEMO, k_runs_per_answer=k,
        sigma_per_criterion=sigma, epsilon_per_criterion={c: 0.3 for c in sigma},
        experiment=experiment,
    ).save(path)


def test_remote_mismatch_is_rejected_before_any_call(paths, fake_api):
    _live_calibration(paths.cal, k=5)
    result = runner.invoke(cli.app, [
        "run", "--evaluator", "remote-style", "--report", str(paths.out),
        "--calibration-path", str(paths.cal), "--k-runs", "4",
    ])
    assert result.exit_code == 1
    assert "k_runs_per_answer: calibration has 5, this run has 4" in text(result)
    assert fake_api.calls == 0


def test_remote_compatible_calibration_passes_check_then_evaluator_is_called(paths, fake_api):
    _live_calibration(paths.cal, k=5)
    result = runner.invoke(cli.app, [
        "run", "--evaluator", "remote-style", "--report", str(paths.out),
        "--calibration-path", str(paths.cal), "--seed", "3",  # seed cannot apply to an unseedable evaluator
    ])
    assert "Using existing calibration" in text(result)  # the check passed...
    assert fake_api.calls >= 1                            # ...and only then was the API used
    assert result.exit_code == 1 and "evaluator_raised" in text(result)
    assert "network disabled" not in text(result)  # the evaluator's message is withheld


# --- a file appearing between the existence check and the save ------------------

CANARY = b"created by another process"


def _file_appears_during_calibration(monkeypatch, path):
    """Simulate another process creating `path` after our existence check, while the
    (slow) noise-floor experiment is still running."""
    real = cli._calibrate

    def calibrate_then_race(*args, **kwargs):
        cal = real(*args, **kwargs)
        path.write_bytes(CANARY)
        return cal

    monkeypatch.setattr(cli, "_calibrate", calibrate_then_race)


def test_run_does_not_overwrite_a_file_created_during_calibration(paths, monkeypatch):
    _file_appears_during_calibration(monkeypatch, paths.cal)
    result = run_cmd(paths, "--seed", "1")
    assert result.exit_code == 1
    assert "created by another process" in text(result)
    assert "was not modified" in text(result) and "--recalibrate" in text(result)
    assert "Traceback" not in text(result)
    assert snapshot(paths) == CANARY  # byte-identical
    assert listing(paths) == ["cal.json"]  # no temp files; report never written
    assert not paths.out.exists()


def test_calibrate_does_not_overwrite_a_file_created_during_calibration(paths, monkeypatch):
    _file_appears_during_calibration(monkeypatch, paths.cal)
    result = calibrate_cmd(paths, "--k-runs", "2", "--seed", "1")
    assert result.exit_code == 1
    assert "created by another process" in text(result) and "--recalibrate" in text(result)
    assert snapshot(paths) == CANARY and listing(paths) == ["cal.json"]


def test_recalibrate_may_replace_a_file_that_appeared_during_calibration(paths, monkeypatch):
    _file_appears_during_calibration(monkeypatch, paths.cal)
    result = calibrate_cmd(paths, "--k-runs", "2", "--seed", "1", "--recalibrate")
    assert result.exit_code == 0, text(result)
    assert Calibration.load(paths.cal).experiment is not None
    assert listing(paths) == ["cal.json"]


def test_run_recalibrate_may_replace_a_file_that_appeared_during_calibration(paths, monkeypatch):
    _file_appears_during_calibration(monkeypatch, paths.cal)
    result = run_cmd(paths, "--seed", "1", "--recalibrate")
    assert result.exit_code == 0, text(result)
    assert Calibration.load(paths.cal).experiment is not None


def test_new_calibration_file_has_normal_permissions(paths):
    import stat

    calibrate_cmd(paths, "--k-runs", "2", "--seed", "1")
    assert stat.S_IMODE(paths.cal.stat().st_mode) == 0o644


# --- publication failures: clear errors, nothing saved ---------------------------

def _link_raises(monkeypatch, exc):
    monkeypatch.setattr("evalharness.calibration.os.link", lambda *a, **k: (_ for _ in ()).throw(exc))


def test_calibrate_explains_a_filesystem_without_hard_links(paths, monkeypatch):
    import errno

    _link_raises(monkeypatch, OSError(errno.ENOTSUP, "Operation not supported"))
    result = calibrate_cmd(paths, "--k-runs", "2", "--seed", "1")
    out = text(result)
    assert result.exit_code == 1 and "Traceback" not in out
    assert "Nothing was saved" in out and "hard link" in out
    assert "may not support hard links" in out and "Choose a location" in out
    assert listing(paths) == []  # no calibration, no temp file


def test_run_explains_a_filesystem_without_hard_links_and_writes_no_report(paths, monkeypatch):
    import errno

    _link_raises(monkeypatch, OSError(errno.ENOTSUP, "Operation not supported"))
    result = run_cmd(paths, "--seed", "1")
    assert result.exit_code == 1
    assert "Nothing was saved" in text(result) and "Choose a location" in text(result)
    assert listing(paths) == [] and not paths.out.exists()


@pytest.mark.parametrize("code, detail", [
    ("EIO", "Input/output error"),
    ("ENOSPC", "No space left on device"),
    ("EACCES", "Permission denied"),
])
def test_other_publication_errors_are_reported_without_a_misleading_hint(paths, monkeypatch, code, detail):
    import errno

    _link_raises(monkeypatch, OSError(getattr(errno, code), detail))
    result = calibrate_cmd(paths, "--k-runs", "2", "--seed", "1")
    out = text(result)
    assert result.exit_code == 1 and "Traceback" not in out
    assert detail in out and "Nothing was saved" in out
    assert "may not support hard links" not in out
    assert listing(paths) == []


def test_a_failed_publication_leaves_an_existing_file_untouched(paths, monkeypatch):
    import errno

    paths.cal.write_bytes(CANARY)
    _link_raises(monkeypatch, OSError(errno.EIO, "Input/output error"))
    # `run` on an existing (invalid) file never reaches save; `calibrate` is refused first.
    assert calibrate_cmd(paths, "--k-runs", "2").exit_code == 1
    assert run_cmd(paths).exit_code == 1
    assert snapshot(paths) == CANARY and listing(paths) == ["cal.json"]


def test_recalibrate_does_not_need_hard_links(paths, monkeypatch):
    calibrate_cmd(paths, "--k-runs", "2", "--seed", "1")
    monkeypatch.setattr("evalharness.calibration.os.link",
                        lambda *a, **k: pytest.fail("--recalibrate must replace, not link"))
    result = calibrate_cmd(paths, "--k-runs", "2", "--seed", "2", "--recalibrate")
    assert result.exit_code == 0, text(result)
    assert Calibration.load(paths.cal).experiment.seed == 2 and listing(paths) == ["cal.json"]
