"""Bring-your-own evaluator: loading, the input boundary, cost approval, end to end.

The evaluators here are real modules written to a temporary directory and loaded through
the real ``--evaluator module:Class`` path; nothing is mocked at the boundary under test.
None of them touches a network.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import textwrap
import uuid
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evalharness.cli import app
from evalharness.evaluators import get_evaluator
from evalharness.evaluators.custom import EvaluatorLoadError, IsolatedEvaluator, load_evaluator
from evalharness.fixtures.loader import load_dataset_from_dir
from evalharness.perturbations import ALL_PERTURBATIONS
from evalharness.types import Answer, CostEstimate, EvalInput

runner = CliRunner()

# Several doubles return constant scores, so calibration measures zero noise and warns
# (rightly). That is not what these tests are about.
pytestmark = pytest.mark.filterwarnings("ignore:All calibration epsilon values are 0")

PERTURBATION_WORDS = [p.name for p in ALL_PERTURBATIONS] + [
    "perturb", "::", "mutation", "dropped_sentence", "identity_fallback", "typo_rate",
    "expected_effect", "preserve", "original", "variant", "calibration", "reference",
]
ROWS = [
    {"id": "a1", "question": "Why is the sky blue?",
     "answer": "The sky looks blue because air scatters short wavelengths of sunlight more strongly. "
               "Therefore blue light reaches our eyes from every direction. However, at sunset the "
               "light travels through more air, so reds remain. In 1871 Lord Rayleigh explained this.",
     "reference_answer": "Rayleigh scattering of sunlight by air molecules."},
    {"id": "a2", "question": "What is a noun?",
     "answer": "A noun names a person, place or thing. For example, teacher and city are nouns. "
               "Moreover, nouns can be the subject of a sentence, and there are 8 parts of speech.",
     "reference_answer": "A word that names a person, place, thing or idea."},
]

SPY = '''
from evalharness.types import EvalInput

SEEN = []          # every EvalInput this evaluator was handed, in order
RAW_TYPES = []

class Spy:
    name = "spy"
    makes_external_calls = False
    identity = {"kind": "spy"}

    def evaluate(self, item):
        SEEN.append(item)
        RAW_TYPES.append(type(item))
        return item.result({"understanding": 5.0, "structure": 5.0, "facts": 5.0, "depth": 5.0})
'''


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """A working directory with an isolated sys.path and sys.modules, and a dataset."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    before = set(sys.modules)
    ds = tmp_path / "dataset"
    ds.mkdir()
    write_rows(ds, ROWS)
    yield tmp_path
    for name in set(sys.modules) - before:
        del sys.modules[name]


def write_rows(directory: Path, rows) -> None:
    (directory / "items.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def module(workdir: Path, source: str) -> str:
    name = f"ev_{uuid.uuid4().hex[:10]}"
    (workdir / f"{name}.py").write_text(textwrap.dedent(source), encoding="utf-8")
    return name


def run_cli(workdir: Path, evaluator: str, *extra: str, input: str | None = None):
    return runner.invoke(app, [
        "run", "--dataset", str(workdir / "dataset"), "--evaluator", evaluator,
        "--report", str(workdir / "out"), "--calibration-path", str(workdir / "cal.json"),
        "--seed", "3", "--k-runs", "2", *extra,
    ], input=input)


def oneline(result) -> str:
    return " ".join(result.output.split())


# --- loading --------------------------------------------------------------------------------

def test_loads_a_class_from_the_current_directory(workdir):
    name = module(workdir, SPY)
    ev = load_evaluator(f"{name}:Spy")
    assert isinstance(ev, IsolatedEvaluator)
    assert ev.name == "spy" and ev.identity == {"kind": "spy"}


def test_get_evaluator_routes_module_class_and_keeps_the_fixture(workdir):
    name = module(workdir, SPY)
    assert isinstance(get_evaluator(f"{name}:Spy"), IsolatedEvaluator)
    assert get_evaluator("fixture", seed=1).name == "fixture"
    with pytest.raises(KeyError, match="module:ClassName"):
        get_evaluator("nope")


@pytest.mark.parametrize("spec", ["", "nocolon", "a:b:c", "1bad:Cls", "mod:1Cls", "mod:", ":Cls",
                                  "../x:Cls", "mod.:Cls", "mod:Cls ", "a b:C"])
def test_malformed_specs_are_rejected_before_any_import(spec, workdir):
    with pytest.raises(EvaluatorLoadError, match="module:ClassName"):
        load_evaluator(spec)


def test_missing_module_missing_class_and_not_a_class(workdir):
    with pytest.raises(EvaluatorLoadError, match="was not found"):
        load_evaluator("no_such_module_xyz:Cls")
    name = module(workdir, "VALUE = 3\nclass Real:\n    name='r'\n    def evaluate(self, item): ...\n")
    with pytest.raises(EvaluatorLoadError, match="no attribute 'Missing'"):
        load_evaluator(f"{name}:Missing")
    with pytest.raises(EvaluatorLoadError, match="is not a class"):
        load_evaluator(f"{name}:VALUE")


def test_interface_errors_are_explicit(workdir):
    no_eval = module(workdir, "class C:\n    name='c'\n")
    with pytest.raises(EvaluatorLoadError, match="no evaluate"):
        load_evaluator(f"{no_eval}:C")
    no_name = module(workdir, "class C:\n    def evaluate(self, item): ...\n")
    with pytest.raises(EvaluatorLoadError, match="name"):
        load_evaluator(f"{no_name}:C")
    bad_ident = module(workdir, "class C:\n    name='c'\n    identity={'api_key': 'x'}\n"
                                "    def evaluate(self, item): ...\n")
    with pytest.raises(EvaluatorLoadError, match="identity"):
        load_evaluator(f"{bad_ident}:C")


def test_failures_while_importing_or_constructing_never_echo_the_message(workdir):
    canary = "sk-ant-CANARY-0123456789abcdef"
    boom_import = module(workdir, f"raise RuntimeError('{canary}')\n")
    with pytest.raises(EvaluatorLoadError) as info:
        load_evaluator(f"{boom_import}:C")
    assert canary not in str(info.value) and "RuntimeError" in str(info.value)
    boom_init = module(workdir, f"class C:\n    name='c'\n    def __init__(self):\n"
                                f"        raise ValueError('{canary}')\n    def evaluate(self, item): ...\n")
    with pytest.raises(EvaluatorLoadError) as info:
        load_evaluator(f"{boom_init}:C")
    assert canary not in str(info.value) and "ValueError" in str(info.value)


def test_seed_is_passed_only_to_seedable_classes(workdir):
    seeded = module(workdir, "class C:\n    name='c'\n    seedable=True\n"
                             "    def __init__(self, seed=None):\n        self.seed=seed\n"
                             "    def evaluate(self, item): ...\n")
    plain = module(workdir, "class C:\n    name='c'\n    def evaluate(self, item): ...\n")
    assert load_evaluator(f"{seeded}:C", seed=41).seed == 41
    load_evaluator(f"{plain}:C", seed=41)  # would raise TypeError if seed were passed


# --- the input boundary ---------------------------------------------------------------------

def test_the_evaluator_is_handed_an_evalinput_and_nothing_else(workdir):
    name = module(workdir, SPY)
    result = run_cli(workdir, f"{name}:Spy")
    assert result.exit_code == 0, result.output
    spy = sys.modules[name]
    assert spy.SEEN, "the evaluator was never called"
    assert set(spy.RAW_TYPES) == {EvalInput}
    for item in spy.SEEN:
        assert set(type(item).model_fields) == {"id", "answer", "question", "reference_answer"}
        assert re.fullmatch(r"item-\d{6}", item.id)
        assert not hasattr(item, "metadata") and not hasattr(item, "text")


def test_no_harness_label_reaches_the_evaluator(workdir):
    name = module(workdir, SPY)
    assert run_cli(workdir, f"{name}:Spy").exit_code == 0
    seen = sys.modules[name].SEEN
    # Strip the dataset's own context, then nothing the harness knows may remain.
    for item in seen:
        blob = " ".join(str(v) for v in (item.id, item.question, item.reference_answer))
        for word in PERTURBATION_WORDS:
            assert word not in blob, word
        assert "a1" not in item.id and "a2" not in item.id  # the dataset id is withheld
    # Ids are opaque and one-use, so no call can be linked to another by id.
    ids = [i.id for i in seen]
    assert len(set(ids)) == len(ids)


def test_originals_and_variants_present_the_same_way_with_context_intact(workdir):
    name = module(workdir, SPY)
    assert run_cli(workdir, f"{name}:Spy", "--perturbations", "typo_injection,paraphrase,dropped_clause"
                   ).exit_code == 0
    seen = sys.modules[name].SEEN
    by_question: dict[str, list[EvalInput]] = {}
    for item in seen:
        by_question.setdefault(item.question, []).append(item)
    assert set(by_question) == {r["question"] for r in ROWS}
    for row in ROWS:
        group = by_question[row["question"]]
        # The question and reference are the dataset's, unchanged, on EVERY call for the item:
        # calibration repeats, the original and each variant alike.
        assert {i.reference_answer for i in group} == {row["reference_answer"]}
        assert any(i.answer == row["answer"] for i in group)  # the original
        assert any(i.answer != row["answer"] for i in group)  # at least one variant
        assert all(type(i) is EvalInput for i in group)


def test_context_is_absent_when_the_dataset_has_none(workdir):
    write_rows(workdir / "dataset", [{"id": r["id"], "answer": r["answer"]} for r in ROWS])
    name = module(workdir, SPY)
    assert run_cli(workdir, f"{name}:Spy").exit_code == 0
    assert {(i.question, i.reference_answer) for i in sys.modules[name].SEEN} == {(None, None)}


def test_variants_keep_their_originals_context_when_built():
    from evalharness.variants import build_variant

    answer = Answer(id="x", text="One. Two because 5 reasons. Three, 1999.", question="Q?", reference_answer="R.")
    for pert in ALL_PERTURBATIONS:
        variant = build_variant(answer, pert, seed=1)
        assert variant.answer.question == "Q?" and variant.answer.reference_answer == "R."


def test_a_result_with_a_foreign_id_is_rejected(workdir):
    name = module(workdir, SPY.replace("item.result(", "__import__('evalharness.types', fromlist=['x']).EvalResult(answer_id='a1', scores=item.result(")
                  .replace('"depth": 5.0})', '"depth": 5.0}).scores)'))
    result = run_cli(workdir, f"{name}:Spy")
    assert result.exit_code == 1
    assert "invalid_evaluator_output" in oneline(result)


def test_invalid_outputs_fail_the_run_honestly_and_never_become_scores(workdir):
    cases = {
        "wrong type": "return {'understanding': 5}",
        "missing criterion": "return item.result({'understanding': 5.0, 'structure': 5.0, 'facts': 5.0})",
        "out of range": "return item.result({'understanding': 11.0, 'structure': 5.0, 'facts': 5.0, 'depth': 5.0})",
        "nan": "return item.result({'understanding': float('nan'), 'structure': 5.0, 'facts': 5.0, 'depth': 5.0})",
    }
    for label, body in cases.items():
        name = module(workdir, f"class C:\n    name='c'\n    makes_external_calls=False\n"
                               f"    def evaluate(self, item):\n        {body}\n")
        for stale in ("cal.json",):
            (workdir / stale).unlink(missing_ok=True)
        result = run_cli(workdir, f"{name}:C", "--recalibrate")
        assert result.exit_code == 1, label
        assert not (workdir / "out" / "reliability_report.md").exists(), label


# --- evaluator failures ----------------------------------------------------------------------

def test_an_evaluator_exception_stops_the_run_and_leaks_nothing(workdir):
    canary = "sk-ant-api03-CANARYCANARYCANARY"
    name = module(workdir, f"class C:\n    name='c'\n    makes_external_calls=False\n"
                           f"    def evaluate(self, item):\n        raise ConnectionError('{canary}')\n")
    result = run_cli(workdir, f"{name}:C")
    assert result.exit_code == 1
    assert "evaluator_raised" in oneline(result) and canary not in result.output
    for path in workdir.rglob("*"):
        if path.is_file() and path.suffix in {".json", ".md", ".html"}:
            assert canary not in path.read_text(encoding="utf-8"), path


def test_a_failed_run_after_calibration_records_status_failed_and_no_report(workdir):
    name = module(workdir, """
        from evalharness.types import EvalInput
        class C:
            name = "c"
            makes_external_calls = False
            n = 0
            def evaluate(self, item):
                C.n += 1
                if C.n > 6:   # 2 answers x K=2 calibration = 4, then the first references
                    raise RuntimeError("boom")
                return item.result({"understanding": 5.0, "structure": 5.0, "facts": 5.0, "depth": 5.0})
    """)
    # Calibration and the run use separate instances, but the counter is on the class.
    result = run_cli(workdir, f"{name}:C")
    assert result.exit_code == 1
    data = json.loads((workdir / "out" / "results.json").read_text(encoding="utf-8"))
    assert data["status"] == "failed" and data["errors"]
    assert not (workdir / "out" / "reliability_report.md").exists()


# --- cost approval ---------------------------------------------------------------------------

COUNTING = '''
from evalharness.types import CostEstimate

CALLS = []

class Paid:
    name = "paid"
    identity = {"model": "demo-model", "prompt": "v1"}
    PRICE = %(price)s

    def estimate_cost(self, n_calls):
        if self.PRICE is None:
            return None
        return CostEstimate(amount=n_calls * self.PRICE, currency="USD",
                            basis="%(basis)s")

    def evaluate(self, item):
        CALLS.append(item.id)
        return item.result({"understanding": 6.0, "structure": 6.0, "facts": 6.0, "depth": 6.0})
'''


def paid(workdir, price="0.01", basis="0.01 USD per call, flat; test double"):
    return module(workdir, COUNTING % {"price": price, "basis": basis})


def test_a_billable_evaluator_asks_first_and_declining_makes_zero_calls(workdir):
    name = paid(workdir)
    result = run_cli(workdir, f"{name}:Paid", input="n\n")
    assert result.exit_code == 1
    assert sys.modules[name].CALLS == []
    out = oneline(result)
    assert "Not approved" in out and "No evaluator calls were made" in out
    assert not (workdir / "cal.json").exists() and not (workdir / "out").exists()


def test_no_input_at_all_is_a_refusal_not_an_approval(workdir):
    name = paid(workdir)
    result = run_cli(workdir, f"{name}:Paid", input="")
    assert result.exit_code == 1 and sys.modules[name].CALLS == []


def test_approval_runs_and_the_call_count_shown_equals_the_calls_made(workdir):
    name = paid(workdir)
    result = run_cli(workdir, f"{name}:Paid", input="y\n")
    assert result.exit_code == 0, result.output
    out = oneline(result)
    shown = int(re.search(r"Evaluator calls: (\d+)", out).group(1))
    assert shown == len(sys.modules[name].CALLS)
    # exact plan: N*K calibration + N references + scored variants
    data = json.loads((workdir / "out" / "results.json").read_text(encoding="utf-8"))
    calls = data["execution"]["evaluator_calls"]
    assert sum(calls.values()) == shown
    assert calls["calibration"] == 2 * 2 and calls["reference_scoring"] == 2
    assert "Estimated cost" in out and "0.01 USD per call" in out
    assert f"{shown * 0.01:.4f} USD" in out
    cost = data["execution"]["cost"]
    assert cost["approval"] == "confirmed" and cost["planned_calls"] == shown
    assert cost["estimated_amount"] == pytest.approx(shown * 0.01) and cost["currency"] == "USD"
    assert cost["makes_external_calls"] is True


def test_yes_flag_is_recorded_and_estimate_makes_no_calls(workdir):
    name = paid(workdir)
    dry = run_cli(workdir, f"{name}:Paid", "--estimate")
    assert dry.exit_code == 0 and sys.modules[name].CALLS == []
    assert "nothing was run" in oneline(dry) and not (workdir / "cal.json").exists()
    real = run_cli(workdir, f"{name}:Paid", "--yes")
    assert real.exit_code == 0 and sys.modules[name].CALLS
    cost = json.loads((workdir / "out" / "results.json").read_text(encoding="utf-8"))["execution"]["cost"]
    assert cost["approval"] == "confirmed_by_flag"


def test_an_unknown_cost_is_shown_as_unknown_not_free(workdir):
    name = paid(workdir, price="None")
    out = oneline(run_cli(workdir, f"{name}:Paid", "--estimate"))
    assert "unknown" in out and "Unknown is not free" in out and "0.00" not in out


def test_an_unknown_cost_is_refused_even_with_yes_or_a_typed_y(workdir):
    name = paid(workdir, price="None")
    for extra, answer in (((), "y\n"), (("--yes",), None)):
        result = run_cli(workdir, f"{name}:Paid", *extra, input=answer)
        assert result.exit_code == 1, extra
        assert "Refused" in oneline(result) and "--accept-unknown-cost" in oneline(result)
    assert sys.modules[name].CALLS == []
    assert not (workdir / "cal.json").exists() and not (workdir / "out").exists()


def test_the_unknown_cost_override_runs_is_recorded_and_still_needs_confirmation(workdir):
    name = paid(workdir, price="None")
    declined = run_cli(workdir, f"{name}:Paid", "--accept-unknown-cost", input="n\n")
    assert declined.exit_code == 1 and sys.modules[name].CALLS == []
    result = run_cli(workdir, f"{name}:Paid", "--accept-unknown-cost", "--yes")
    assert result.exit_code == 0, result.output
    out = oneline(result)
    assert "UNKNOWN cost" in out
    shown = int(re.search(r"Evaluator calls: (\d+)", out).group(1))
    assert shown == len(sys.modules[name].CALLS)  # the count is still exact
    data = json.loads((workdir / "out" / "results.json").read_text(encoding="utf-8"))
    cost = data["execution"]["cost"]
    assert cost["estimated_amount"] is None and cost["unknown_cost_accepted"] is True
    assert cost["approval"] == "confirmed_by_flag" and cost["planned_calls"] == shown
    md = (workdir / "out" / "reliability_report.md").read_text(encoding="utf-8")
    assert "unknown, not zero" in md and "--accept-unknown-cost" in md


def test_a_known_cost_never_records_an_unknown_override(workdir):
    name = paid(workdir)
    assert run_cli(workdir, f"{name}:Paid", "--accept-unknown-cost", "--yes").exit_code == 0
    cost = json.loads((workdir / "out" / "results.json").read_text(encoding="utf-8"))["execution"]["cost"]
    assert cost["unknown_cost_accepted"] is False


def test_calibrate_refuses_an_unknown_cost_too(workdir):
    name = paid(workdir, price="None")
    result = runner.invoke(app, ["calibrate", "--dataset", str(workdir / "dataset"),
                                 "--evaluator", f"{name}:Paid", "--out", str(workdir / "c3.json"),
                                 "--k-runs", "2", "--seed", "1", "--yes"])
    assert result.exit_code == 1 and sys.modules[name].CALLS == []


def test_a_reused_calibration_is_not_counted_and_the_plan_says_so(workdir):
    name = paid(workdir)
    assert run_cli(workdir, f"{name}:Paid", "--yes").exit_code == 0
    first = len(sys.modules[name].CALLS)
    again = run_cli(workdir, f"{name}:Paid", "--yes")
    assert again.exit_code == 0, again.output
    second = len(sys.modules[name].CALLS) - first
    assert second == first - 2 * 2  # no calibration calls the second time
    assert "reusing the compatible calibration" in oneline(again)


def test_a_failing_call_is_not_retried(workdir):
    name = module(workdir, """
        CALLS = []
        class C:
            name = "c"
            def evaluate(self, item):
                CALLS.append(1)
                raise ConnectionError("down")
    """)
    result = run_cli(workdir, f"{name}:C", "--yes", "--accept-unknown-cost")
    assert result.exit_code == 1
    assert len(sys.modules[name].CALLS) == 1  # one call, one failure, no retry


def test_a_broken_estimate_stops_before_any_call(workdir):
    name = module(workdir, """
        CALLS = []
        class C:
            name = "c"
            def estimate_cost(self, n_calls):
                raise RuntimeError("sk-ant-CANARY")
            def evaluate(self, item):
                CALLS.append(1)
    """)
    result = run_cli(workdir, f"{name}:C", "--yes", "--accept-unknown-cost")
    assert result.exit_code == 1 and sys.modules[name].CALLS == []
    assert "sk-ant-CANARY" not in result.output and "RuntimeError" in oneline(result)


def test_the_fixture_needs_no_approval_and_reports_zero_external_calls(tmp_path):
    result = runner.invoke(app, ["run", "--demo", "--seed", "5", "--k-runs", "2",
                                 "--report", str(tmp_path / "out"),
                                 "--calibration-path", str(tmp_path / "cal.json")])
    assert result.exit_code == 0, result.output
    assert "External calls: none" in oneline(result)
    cost = json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))["execution"]["cost"]
    assert cost["approval"] == "not_required" and cost["makes_external_calls"] is False
    assert cost["estimated_amount"] == 0.0


def test_calibrate_command_is_gated_too(workdir):
    name = paid(workdir)
    declined = runner.invoke(app, ["calibrate", "--dataset", str(workdir / "dataset"),
                                   "--evaluator", f"{name}:Paid", "--out", str(workdir / "c2.json"),
                                   "--k-runs", "2", "--seed", "1"], input="n\n")
    assert declined.exit_code == 1 and sys.modules[name].CALLS == []


def test_plan_counts_match_a_real_run_for_every_perturbation_subset(workdir):
    from evalharness.cost import plan_calls
    from evalharness.perturbations import get_perturbation

    refs = load_dataset_from_dir(workdir / "dataset")
    for names in (["paraphrase"], ["typo_injection", "dropped_clause"], [p.name for p in ALL_PERTURBATIONS]):
        perts = [get_perturbation(n) for n in names]
        plan = plan_calls(refs, perts, calibration_runs=3, seed=3)
        assert plan.calibration == len(refs) * 3 and plan.reference_scoring == len(refs)
        assert plan.variant_scoring + plan.no_op_variants == len(refs) * len(perts)


# --- CLI argument handling -------------------------------------------------------------------

def test_dataset_sources_are_mutually_exclusive(workdir):
    result = runner.invoke(app, ["run", "--demo", "--dataset", str(workdir / "dataset")])
    assert result.exit_code == 1 and "one dataset source" in oneline(result)
    assert "Traceback" not in result.output


def test_unknown_perturbation_and_unknown_evaluator_are_clean_errors(workdir):
    name = module(workdir, SPY)
    bad = run_cli(workdir, f"{name}:Spy", "--perturbations", "paraphrase,nope")
    assert bad.exit_code == 1 and "Unknown perturbation: nope" in oneline(bad)
    assert sys.modules[name].SEEN == []
    gone = run_cli(workdir, "ghost_module:Thing")
    assert gone.exit_code == 1 and "was not found" in oneline(gone) and "Traceback" not in gone.output


def test_a_bad_dataset_is_a_clean_error_with_a_line_number(workdir):
    (workdir / "dataset" / "items.jsonl").write_text('{"id": "a"}\n', encoding="utf-8")
    result = run_cli(workdir, "fixture")
    assert result.exit_code == 1 and "line 1" in oneline(result) and "answer" in oneline(result)


def test_perturbation_subset_is_what_runs_and_is_reported(workdir):
    name = module(workdir, SPY)
    assert run_cli(workdir, f"{name}:Spy", "--perturbations", "typo_injection").exit_code == 0
    data = json.loads((workdir / "out" / "results.json").read_text(encoding="utf-8"))
    assert [p["name"] for p in data["perturbations"]] == ["typo_injection"]


# --- reproducibility --------------------------------------------------------------------------

def test_the_same_seed_gives_identical_variants_and_a_seedable_evaluator_identical_results(workdir):
    name = module(workdir, """
        import hashlib, random
        class C:
            name = "seeded"
            seedable = True
            makes_external_calls = False
            def __init__(self, seed=None):
                self.seed = seed; self.n = {}
            def evaluate(self, item):
                key = hashlib.sha256(item.answer.encode()).hexdigest()
                k = self.n.get(key, 0); self.n[key] = k + 1
                r = random.Random(f"{self.seed}:{key}:{k}")
                return item.result({c: round(5 + r.random(), 3) for c in
                                    ("understanding", "structure", "facts", "depth")})
    """)
    docs = []
    for tag in "ab":
        out = workdir / f"out-{tag}"
        r = runner.invoke(app, ["run", "--dataset", str(workdir / "dataset"), "--evaluator", f"{name}:C",
                                "--report", str(out), "--calibration-path", str(workdir / f"cal-{tag}.json"),
                                "--seed", "9", "--k-runs", "2"])
        assert r.exit_code == 0, r.output
        docs.append(json.loads((out / "results.json").read_text(encoding="utf-8")))
    assert docs[0]["content_sha256"] == docs[1]["content_sha256"]


# --- reports ------------------------------------------------------------------------------------

def test_reports_show_cost_and_the_limits_and_contain_no_secret(workdir, monkeypatch):
    secret = "sk-ant-api03-SECRETSECRETSECRET"
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret)
    name = paid(workdir)
    assert run_cli(workdir, f"{name}:Paid", "--yes").exit_code == 0
    out = workdir / "out"
    md = (out / "reliability_report.md").read_text(encoding="utf-8")
    html = (out / "reliability_report.html").read_text(encoding="utf-8")
    assert "Cost and approval" in md and "0.01 USD per call" in md and "approved with --yes" in md
    assert "Cost and approval" in html
    assert "controlled test case" in md and "consistently wrong" in md
    for path in out.iterdir():
        assert secret not in path.read_text(encoding="utf-8")
    assert secret not in (workdir / "cal.json").read_text(encoding="utf-8")
    json.loads((out / "results.json").read_text(encoding="utf-8"))  # valid JSON


# --- the installed-style CLI, as a user runs it ------------------------------------------------

def test_real_subprocess_run_with_the_shipped_example(tmp_path):
    root = Path(__file__).resolve().parent.parent
    example = root / "examples" / "byo_evaluator"
    proc = subprocess.run(
        [sys.executable, "-m", "evalharness", "run", "--dataset", "dataset",
         "--evaluator", "local_demo_evaluator:LocalDemoEvaluator", "--seed", "7", "--k-runs", "3",
         "--calibration-path", str(tmp_path / "cal.json"), "--report", str(tmp_path / "out")],
        cwd=example, capture_output=True, text=True, timeout=180,
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(root), "HOME": str(tmp_path)},
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    for name in ("results.json", "reliability_report.md", "reliability_report.html"):
        assert (tmp_path / "out" / name).stat().st_size > 0
    data = json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))
    assert data["status"] == "completed" and data["execution"]["cost"]["approval"] == "not_required"


def test_cost_estimate_model_rejects_junk():
    with pytest.raises(ValueError):
        CostEstimate(amount=-1, currency="USD", basis="x")
    with pytest.raises(ValueError):
        CostEstimate(amount=float("nan"), currency="USD", basis="x")
    with pytest.raises(ValueError):
        CostEstimate(amount=1, currency="US$", basis="x")
    with pytest.raises(ValueError):
        CostEstimate(amount=1, currency="USD", basis="line1\nline2")


# --- the shipped LLM example, with the network call replaced -------------------------------------

def test_the_shipped_llm_example_parses_scores_and_never_invents_one(monkeypatch):
    """Only ``_call_model`` is replaced: prompt building, parsing, the cost estimate and the
    isolation boundary are the example's real code. No network is touched."""
    import importlib.util
    import types

    root = Path(__file__).resolve().parent.parent / "examples" / "byo_evaluator"
    spec = importlib.util.spec_from_file_location("llm_example", root / "llm_evaluator_anthropic.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=lambda **kw: object()))
    monkeypatch.setenv("EVALGUARD_JUDGE_MODEL", "judge-model-1")
    monkeypatch.delenv("EVALGUARD_PRICE_PER_CALL_USD", raising=False)

    judge = mod.AnthropicJudge()
    assert judge.estimate_cost(10) is None  # unknown, not zero
    monkeypatch.setenv("EVALGUARD_PRICE_PER_CALL_USD", "0.02")
    assert judge.estimate_cost(10).amount == pytest.approx(0.2)

    sent = []
    replies = iter(['{"understanding": 7, "structure": 6.5, "facts": 8, "depth": 5}', "not json", '{"facts": 1}'])
    judge._call_model = lambda text: (sent.append(text), next(replies))[1]
    item = EvalInput(id="item-000001", answer="A.", question="Q?", reference_answer="R.")
    result = judge.evaluate(item)
    assert result.by_criterion() == {"understanding": 7.0, "structure": 6.5, "facts": 8.0, "depth": 5.0}
    assert "<question>Q?</question>" in sent[0] and "<reference_answer>R.</reference_answer>" in sent[0]
    for bad in range(2):
        with pytest.raises(ValueError):
            judge.evaluate(item)


def test_a_local_evaluator_without_an_estimate_is_recorded_as_zero_external_cost(workdir):
    name = module(workdir, """
        class C:
            name = "local"
            makes_external_calls = False
            def evaluate(self, item):
                return item.result({"understanding": 5.0, "structure": 5.0, "facts": 5.0, "depth": 5.0})
    """)
    assert run_cli(workdir, f"{name}:C").exit_code == 0
    cost = json.loads((workdir / "out" / "results.json").read_text(encoding="utf-8"))["execution"]["cost"]
    assert cost["estimated_amount"] == 0.0 and cost["approval"] == "not_required"


def _load_llm_example(monkeypatch):
    import importlib.util
    import types

    root = Path(__file__).resolve().parent.parent / "examples" / "byo_evaluator"
    spec = importlib.util.spec_from_file_location("llm_example_2", root / "llm_evaluator_anthropic.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=lambda **kw: object()))
    monkeypatch.setenv("EVALGUARD_JUDGE_MODEL", "judge-model-1")
    return mod


def test_the_llm_example_requires_a_model_and_never_reads_the_key(monkeypatch):
    mod = _load_llm_example(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-MUSTNOTAPPEAR")
    judge = mod.AnthropicJudge()
    assert "MUSTNOTAPPEAR" not in json.dumps(judge.identity) and "api_key" not in str(judge.identity)
    monkeypatch.delenv("EVALGUARD_JUDGE_MODEL")
    with pytest.raises(RuntimeError, match="EVALGUARD_JUDGE_MODEL"):
        mod.AnthropicJudge()
    source = (Path(mod.__file__)).read_text(encoding="utf-8")
    assert "ANTHROPIC_API_KEY" not in source.split('"""', 2)[2]  # only the docstring mentions it


def test_the_llm_example_handles_fences_refusals_truncation_and_bad_prices(monkeypatch):
    import types

    mod = _load_llm_example(monkeypatch)
    judge = mod.AnthropicJudge()
    item = EvalInput(id="item-000001", answer="A.")

    def reply(text, stop="end_turn"):
        block = types.SimpleNamespace(type="text", text=text)
        thinking = types.SimpleNamespace(type="thinking", thinking="")
        response = types.SimpleNamespace(stop_reason=stop, content=[thinking, block])
        judge._client = types.SimpleNamespace(messages=types.SimpleNamespace(create=lambda **kw: response))

    reply('```json\n{"understanding": 7, "structure": 6, "facts": 8, "depth": 5}\n```')
    assert judge.evaluate(item).by_criterion()["facts"] == 8.0
    reply("", stop="refusal")
    with pytest.raises(RuntimeError, match="declined"):
        judge.evaluate(item)
    reply('{"understanding": 7', stop="max_tokens")
    with pytest.raises(RuntimeError, match="cut off"):
        judge.evaluate(item)
    reply('{"understanding": 7, "structure": 6, "facts": 8, "depth": "high"}')
    with pytest.raises(ValueError, match="did not return"):
        judge.evaluate(item)
    reply('{"understanding": 70, "structure": 6, "facts": 8, "depth": 5}')
    from evalharness.calibration import EvaluatorFailed, evaluate_checked
    from evalharness.evaluators.custom import IsolatedEvaluator
    with pytest.raises(EvaluatorFailed):  # an out-of-range score is never clipped or accepted
        evaluate_checked(IsolatedEvaluator(judge), Answer(id="a", text="A."))
    for bad in ("nan", "-1", "abc"):
        monkeypatch.setenv("EVALGUARD_PRICE_PER_CALL_USD", bad)
        with pytest.raises(ValueError):
            judge.estimate_cost(3)
