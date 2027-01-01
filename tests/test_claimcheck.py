"""Claim verification: claim generation, reply parsing, evidence check, metrics and the CLI.

Everything runs offline: models are replaced by small fakes.
"""
from __future__ import annotations

import json
import re

import pytest
from typer.testing import CliRunner

from evalharness.claimcheck import cli as claim_cli
from evalharness.claimcheck import metrics as M
from evalharness.claimcheck import providers
from evalharness.claimcheck.claims import CONTRADICTED, SUPPORTED, Claim, generate_claims
from evalharness.claimcheck.source import (
    PaperError, load_paper, normalise, strip_references, truncate_at_sentence,
)
from evalharness.claimcheck.verify import (
    Call, evidence_in_paper, parse_reply, run_model,
)
from evalharness.cli import app

PAPER = (
    "Abstract. We study how model size affects reading accuracy on long documents. "
    "The larger model improved accuracy from 71.4% to 83.2% on the held-out test set. "
    "Training took 48 hours on 16 accelerators and used a batch size of 256. "
    "The authors found that accuracy is higher when the documents are shorter. "
    "The smaller model does not benefit from the extra training data in this setting. "
    "Results were collected in 2021 across four languages and three document types. "
    "Reading speed increased by 30% when the cache was enabled for all requests. "
    "Participants were recruited from three universities and were paid for their time. "
    "The second experiment was repeated with 12 annotators and showed similar trends. "
    "Figure 3 shows the training curves for both models. This confirms the earlier result."
)
runner = CliRunner()


def test_normalise_joins_hyphenation_and_whitespace():
    assert normalise("a cross-\nvalidation\n\n  test") == "a crossvalidation test"


def test_truncate_cuts_at_a_sentence_end():
    text, cut = truncate_at_sentence("One two three. Four five six. Seven eight nine.", 30)
    assert cut and text == "One two three. Four five six."
    assert truncate_at_sentence("short", 100) == ("short", False)


def test_claims_are_paired_labelled_and_reproducible():
    a = generate_claims(PAPER, 4, seed=1)
    assert a == generate_claims(PAPER, 4, seed=1)
    assert len(a) == 8
    for sup, con in zip(a[::2], a[1::2]):
        assert (sup.label, con.label) == (SUPPORTED, CONTRADICTED)
        assert sup.pair_id == con.pair_id and sup.text != con.text
        assert sup.text in PAPER and con.text not in PAPER
        assert con.kind in {"number", "negation", "antonym"}


def test_claims_skip_context_dependent_sentences():
    texts = " ".join(c.text for c in generate_claims(PAPER, 10, seed=3))
    assert "Figure 3" not in texts and "This confirms" not in texts


def test_a_different_seed_can_pick_different_claims():
    assert {c.text for c in generate_claims(PAPER, 3, seed=1)} != {c.text for c in generate_claims(PAPER, 3, seed=2)}


@pytest.mark.parametrize("reply, expected", [
    ('{"verdict": "supported", "evidence": "x"}', ("supported", "x")),
    ('Here you go: ```json\n{"verdict": "Contradicted", "evidence": ""}\n```', ("contradicted", "")),
])
def test_parse_reply_accepts_json_around_prose(reply, expected):
    assert parse_reply(reply) == expected


@pytest.mark.parametrize("reply", ["no json here", '{"verdict": "maybe"}', '{"evidence": "x"}', "{broken}"])
def test_parse_reply_rejects_bad_replies(reply):
    with pytest.raises(ValueError):
        parse_reply(reply)


def test_evidence_must_appear_in_the_paper():
    assert evidence_in_paper("improved accuracy from 71.4% to 83.2%", PAPER)
    assert evidence_in_paper("  The LARGER model improved accuracy ", PAPER)
    assert evidence_in_paper("Training took 48 hours ... a batch size of 256", PAPER)
    assert not evidence_in_paper("improved accuracy from 71.4% to 99.9%", PAPER)
    assert not evidence_in_paper("", PAPER)
    assert not evidence_in_paper("too short", PAPER)


class Scripted:
    """A fake model that answers from a script keyed by claim text."""

    def __init__(self, spec, answer):
        self.spec, self._answer, self.calls = spec, answer, 0

    def complete(self, system, user):
        self.calls += 1
        claim = user.split("<claim>")[1].split("</claim>")[0]
        return self._answer(claim, self.calls)


def _perfect(claims):
    labels = {c.text: c.label for c in claims}
    return lambda claim, n: json.dumps({"verdict": labels[claim], "evidence": "improved accuracy from 71.4% to 83.2%"})


def test_run_model_collects_k_calls_per_claim():
    claims = generate_claims(PAPER, 3, seed=1)
    run = run_model(Scripted("fake:a", _perfect(claims)), PAPER, claims, k_runs=2)
    assert run.error is None and run.calls_made == len(claims) * 2
    assert all(len(v) == 2 and v[0].evidence_valid for v in run.trials.values())


def test_run_model_stops_on_the_first_error_and_keeps_no_message():
    claims = generate_claims(PAPER, 3, seed=1)

    def boom(claim, n):
        if n == 3:
            raise RuntimeError("secret model output sk-123")
        return '{"verdict": "supported", "evidence": ""}'

    run = run_model(Scripted("fake:a", boom), PAPER, claims, k_runs=2)
    assert run.error == {"type": "RuntimeError", "at": "claim p001-c, run 1 of 2"}
    assert "secret" not in json.dumps(run.error)
    assert run.calls_made == 3


def _claims():
    return [
        Claim("p1-s", "p1", "a", SUPPORTED, "original"), Claim("p1-c", "p1", "b", CONTRADICTED, "number"),
        Claim("p2-s", "p2", "c", SUPPORTED, "original"), Claim("p2-c", "p2", "d", CONTRADICTED, "negation"),
    ]


def test_metrics_for_a_perfect_steady_model():
    claims = _claims()
    trials = {c.id: [Call(c.label, True, True)] * 3 for c in claims}
    m = M.compute(claims, trials)
    assert m["majority_accuracy"] == 1.0 and m["correct_every_run"] == 1.0
    assert m["flip_rate"] == 0.0 and m["false_support_rate"] == 0.0
    assert m["evidence_valid_rate"] == 1.0 and m["majority_accuracy_ci95"][1] == 1.0


def test_metrics_catch_false_support_flips_and_bad_quotes():
    claims = _claims()
    trials = {
        "p1-s": [Call("supported", True, True)] * 3,
        "p1-c": [Call("supported", True, False)] * 3,  # false claim called supported, fake quote
        "p2-s": [Call("supported", True, True), Call("contradicted", True, True), Call("supported", True, True)],
        "p2-c": [Call("contradicted", False), Call(None), Call("not_stated")],
    }
    m = M.compute(claims, trials)
    assert m["majority_accuracy"] == 0.5  # p1-s and p2-s right; p1-c wrong; p2-c has no majority
    assert m["false_support_rate"] == pytest.approx(3 / 6)
    assert m["flip_rate"] == 0.5
    assert m["unparseable_rate"] == pytest.approx(1 / 12)
    assert m["evidence_valid_rate"] is not None and m["evidence_valid_rate"] < 1
    assert m["contradicted_by_kind"]["number"] == {"correct": 0, "total": 1}


def test_metrics_with_one_run_have_no_flip_rate():
    claims = _claims()
    m = M.compute(claims, {c.id: [Call(c.label)] for c in claims})
    assert m["flip_rate"] is None


def test_wilson_interval_is_wide_for_few_claims():
    lo, hi = M.wilson(3, 3)
    assert lo < 0.5 and hi == 1.0 and M.wilson(0, 0) is None


def test_spec_validation_and_missing_sdk():
    assert providers.parse_spec("gemini:some-model-1.5") == ("gemini", "some-model-1.5")
    for bad in ["nomodel", "other:m", "openai:", "openai:bad model", "anthropic:../x"]:
        with pytest.raises(providers.ProviderError):
            providers.parse_spec(bad)


def test_load_paper_rejects_unsupported_and_tiny(tmp_path):
    (tmp_path / "a.docx").write_text("x")
    (tmp_path / "tiny.txt").write_text("hello")
    with pytest.raises(PaperError):
        load_paper(tmp_path / "a.docx")
    with pytest.raises(PaperError):
        load_paper(tmp_path / "tiny.txt")


def _fake_factory(answer_for):
    def make(spec, min_gap=None):
        return Scripted(spec, answer_for(spec))
    return make


@pytest.fixture
def paper(tmp_path):
    p = tmp_path / "paper.txt"
    p.write_text(PAPER)
    return p


def test_cli_compares_two_models_and_writes_files(monkeypatch, paper, tmp_path):
    claims = generate_claims(PAPER, 4, seed=5)

    def answer_for(spec):
        if spec.endswith("good"):
            return _perfect(claims)
        return lambda claim, n: '{"verdict": "supported", "evidence": ""}'  # agrees with everything

    monkeypatch.setattr(claim_cli, "make_provider", _fake_factory(answer_for))
    out = tmp_path / "out"
    result = runner.invoke(app, ["verify", "--paper", str(paper), "--model", "openai:good", "--model", "gemini:bad",
                                 "--n-claims", "4", "--k-runs", "2", "--seed", "5", "--price-per-call", "0",
                                 "--yes", "--out", str(out)])
    assert result.exit_code == 0, result.output
    data = json.loads((out / "verify_results.json").read_text())
    by_spec = {m["spec"]: m["metrics"] for m in data["models"]}
    assert by_spec["openai:good"]["majority_accuracy"] == 1.0
    assert by_spec["gemini:bad"]["majority_accuracy"] == 0.5
    assert by_spec["gemini:bad"]["false_support_rate"] == 1.0
    report = (out / "verify_report.md").read_text()
    assert report.index("`openai:good`") < report.index("`gemini:bad`")
    assert data["status"] == "completed" and "text" in data["claims"][0]
    assert PAPER[:60] not in (out / "verify_results.json").read_text()


def test_cli_estimate_makes_no_calls(monkeypatch, paper, tmp_path):
    made = []
    monkeypatch.setattr(claim_cli, "make_provider", lambda spec, min_gap=None: made.append(spec) or Scripted(spec, None))
    result = runner.invoke(app, ["verify", "--paper", str(paper), "--model", "openai:m", "--estimate",
                                 "--price-per-call", "0.01", "--out", str(tmp_path / "o")])
    assert result.exit_code == 0 and "nothing was run" in result.output and "USD" in result.output
    assert not (tmp_path / "o").exists()


def test_cli_refuses_unknown_cost_and_declined_approval(monkeypatch, paper, tmp_path):
    monkeypatch.setattr(claim_cli, "make_provider", lambda spec, min_gap=None: Scripted(spec, None))
    base = ["verify", "--paper", str(paper), "--model", "openai:m", "--out", str(tmp_path / "o")]
    assert runner.invoke(app, base + ["--yes"]).exit_code == 1  # unknown cost
    declined = runner.invoke(app, base + ["--price-per-call", "0"], input="n\n")
    assert declined.exit_code == 1 and "Not approved" in declined.output


def test_cli_reports_a_model_that_fails_midway(monkeypatch, paper, tmp_path):
    def answer_for(spec):
        def go(claim, n):
            if n > 2:
                raise ConnectionError("leaky text sk-abc")
            return '{"verdict": "supported", "evidence": ""}'
        return go

    monkeypatch.setattr(claim_cli, "make_provider", _fake_factory(answer_for))
    out = tmp_path / "o"
    result = runner.invoke(app, ["verify", "--paper", str(paper), "--model", "openai:m", "--n-claims", "3",
                                 "--k-runs", "2", "--price-per-call", "0", "--yes", "--out", str(out)])
    assert "sk-abc" not in result.output and "sk-abc" not in (out / "verify_results.json").read_text()
    data = json.loads((out / "verify_results.json").read_text())
    assert data["models"][0]["status"] == "partial" and data["models"][0]["error"]["type"] == "ConnectionError"


def _minimal_pdf(lines):
    def esc(s):
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    body = "BT /F1 10 Tf 40 780 Td 12 TL\n" + "".join(f"({esc(l)}) Tj T*\n" for l in lines) + "ET"
    objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 800] /Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(body)} >>\nstream\n{body}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = "%PDF-1.4\n", []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{obj}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n" + "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    return out.encode("latin-1")


def test_a_pdf_is_read_and_yields_claims(tmp_path):
    pytest.importorskip("pypdf")
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(_minimal_pdf(re.split(r"(?<=\.)\s+", PAPER)))
    text = load_paper(pdf)
    assert "improved accuracy from 71.4% to 83.2%" in text
    assert generate_claims(text, 3, seed=1)


def test_claims_skip_markdown_and_quantified_sentences():
    text = (
        "The | table | row | shows 12 values for the first group of participants here today. "
        "The **bold** result improved accuracy from 71.4% to 83.2% on the held-out test set today. "
        "The model is always faster when the batch size is larger than the default setting here. "
        "The larger model improved accuracy from 71.4% to 83.2% on the held-out test set today."
    )
    made = [c.text for c in generate_claims(text, 5, seed=1)]
    assert made and all("|" not in t and "*" not in t for t in made)
    negations = [c for c in generate_claims(text, 5, seed=1) if c.kind == "negation"]
    assert all("always" not in c.text for c in negations)


def test_estimate_needs_no_sdk_or_key(monkeypatch, paper, tmp_path):
    def explode(spec, min_gap=None):
        raise AssertionError("a provider was created during --estimate")

    monkeypatch.setattr(claim_cli, "make_provider", explode)
    result = runner.invoke(app, ["verify", "--paper", str(paper), "--model", "anthropic:m", "--estimate",
                                 "--price-per-call", "0", "--out", str(tmp_path / "o")])
    assert result.exit_code == 0 and "nothing was run" in result.output


def test_references_are_cut_and_bibliography_sentences_are_not_claims():
    body = PAPER + " " * 1
    full = body + " References Smith, J. 2020. In Proceedings of the 17th Conference, pages 557-583, Tokyo, Japan."
    assert strip_references(full) == body.rstrip()
    assert strip_references("short References here") == "short References here"
    refs = (
        "In Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics, pages 465-470. "
        "Hasan, Saad Mahamood, Simon Mille, and Emiel van Miltenburg wrote it up in 2020 for the field. "
    )
    assert not [c for c in generate_claims(refs, 5, seed=1) if "Proceedings" in c.text]


def test_fragments_split_at_abbreviations_are_not_claims():
    text = (
        "The judge is detected by patterns matching a model name followed by verbs (e.g. "
        "GPT-4, Claude and others), and the rest of the method is described in detail later on. "
        "The larger model improved accuracy from 71.4% to 83.2% on the held-out test set today."
    )
    made = [c.text for c in generate_claims(text, 5, seed=1)]
    assert made and all(t.count("(") == t.count(")") for t in made)
    assert not any(t.endswith("e.g.") for t in made)


def test_headings_citations_and_fragments_are_not_mutated_or_used():
    text = (
        "Our findings provide a baseline for tracking where the field stands. 1 Introduction The archive now holds 120 papers in total today. "
        "In a similar spirit, Reiter (2024) argues that rule-based systems retain lasting value in this era. "
        "(2020) emphasise that the same term can carry different meanings across papers in this area."
    )
    for c in generate_claims(text, 5, seed=1):
        assert c.text[0].isupper()
        assert "Introduction" not in c.text
        assert "(2024)" in c.text or "Reiter" not in c.text
        assert not c.text.startswith("(")


# --- reworded claims and claim reuse ------------------------------------------------------

from evalharness.claimcheck.reuse import ReuseError, load_claims  # noqa: E402
from evalharness.claimcheck.reword import check_reword, longest_shared_run, reword_claims  # noqa: E402
from evalharness.claimcheck.source import fingerprint, strip_references  # noqa: E402


def test_false_claims_know_the_edit_a_rewrite_must_keep():
    for c in generate_claims(PAPER, 10, seed=1):
        assert (c.keep is None) == (c.label == SUPPORTED)
        if c.keep:
            assert c.keep in c.text


PLAIN = "The larger model improved accuracy from 71.4% to 83.2% on the held-out test set in this study."


@pytest.mark.parametrize("new, keep, reason", [
    ("On the held-out test set, accuracy rose from 71.4% to 83.2% for the bigger model in this study.", None, None),
    ("", None, "not_one_line"),
    ("Line one.\nLine two.", None, "not_one_line"),
    ("Short.", None, "length"),
    (PLAIN, None, "unchanged"),
    ("On the held-out test set, accuracy rose from 71.4% to 93.2% for the bigger model in this study.", None, "numbers_changed"),
    ("On the held-out test set, accuracy rose from 71.4% for the bigger model in this study of it.", None, "numbers_changed"),
    ("On the held-out test set, accuracy rose from 71.4% to 83.2% for the bigger model in this study.", "is not", "edit_lost"),
    ("The larger model improved accuracy from 71.4% to 83.2% on the held-out test set, so it did.", None, "copied_wording"),
    ("Unrelated words appear here with 71.4% then 83.2% and nothing else about this at all today, ok.", None, "off_topic"),
])
def test_check_reword(new, keep, reason):
    assert check_reword(PLAIN, new, keep) == reason


def test_longest_shared_run():
    assert longest_shared_run("a b c d e".split(), "x b c d y".split()) == 3
    assert longest_shared_run([], ["a"]) == 0


def _scramble_writer():
    """A fake writer: interleaves the words (no long run survives) and re-appends the kept phrase."""
    class W:
        spec = "openai:writer"
        prompts = []

        def complete(self, system, user):
            sentence = user.split("<sentence>")[1].split("</sentence>")[0]
            keep = user.split("<keep>")[1].split("</keep>")[0] if "<keep>" in user else ""
            words = (sentence.replace(keep, "", 1) if keep else sentence).split()
            return " ".join(words[::2] + words[1::2] + ([keep] if keep else []))

    return W()


def test_reword_claims_keeps_the_edit_and_records_the_plain_wording():
    claims = generate_claims(PAPER, 4, seed=1)
    new, stats = reword_claims(_scramble_writer(), claims)
    assert stats["reworded"] == len(claims) and stats["kept_plain"] == 0
    for old, c in zip(claims, new):
        assert c.plain == old.text and c.text != old.text and c.label == old.label
        if c.keep:
            assert c.keep in c.text


def test_a_rewrite_that_drops_the_edit_is_rejected_and_the_claim_stays_plain():
    claims = generate_claims(PAPER, 3, seed=1)

    class Fixer:  # "corrects" every claim: returns the true sentence's wording for false twins
        spec = "openai:fixer"

        def complete(self, system, user):
            return "Something unrelated with a few words but no numbers or the kept edit in it at all."

    new, stats = reword_claims(Fixer(), claims)
    assert stats["reworded"] == 0 and all(c.plain is None for c in new)
    assert sum(stats["rejected"].values()) == len(claims)


def test_a_writer_error_propagates_without_a_retry():
    class Boom:
        spec = "openai:writer"
        calls = 0

        def complete(self, system, user):
            Boom.calls += 1
            raise ConnectionError("secret")

    with pytest.raises(ConnectionError):
        reword_claims(Boom(), generate_claims(PAPER, 2, seed=1))
    assert Boom.calls == 1


def _factory(models, seen):
    """Providers by spec: the writer rewords, any other spec is a model that records what it was shown."""
    def make(spec, min_gap=None):
        if spec == "openai:writer":
            return _scramble_writer()

        def answer(claim, n):
            seen.append(claim)
            return '{"verdict": "supported", "evidence": ""}'
        return Scripted(spec, answer)
    return make


def test_cli_rewords_claims_and_models_only_see_the_rewrites(monkeypatch, paper, tmp_path):
    seen = []
    monkeypatch.setattr(claim_cli, "make_provider", _factory(None, seen))
    out = tmp_path / "o"
    result = runner.invoke(app, ["verify", "--paper", str(paper), "--model", "gemini:m", "--reword-with", "openai:writer",
                                 "--n-claims", "3", "--k-runs", "1", "--seed", "1", "--price-per-call", "0",
                                 "--yes", "--out", str(out)])
    assert result.exit_code == 0, result.output
    data = json.loads((out / "verify_results.json").read_text())
    assert data["claim_style"]["writer"] == "openai:writer" and data["claim_style"]["reworded"] == 6
    plains = {c["plain"] for c in data["claims"]}
    assert plains and not (set(seen) & plains)  # the plain sentences were never shown to the model
    report = (out / "verify_report.md").read_text()
    assert "reworded by `openai:writer`" in report and "plain wording" in report


def test_cli_estimate_counts_the_writer_calls(monkeypatch, paper, tmp_path):
    monkeypatch.setattr(claim_cli, "make_provider", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no provider")))
    result = runner.invoke(app, ["verify", "--paper", str(paper), "--model", "gemini:m", "--reword-with", "openai:writer",
                                 "--n-claims", "3", "--k-runs", "2", "--seed", "1", "--price-per-call", "0", "--estimate"])
    assert result.exit_code == 0
    assert "Claim-writing calls: 6" in result.output and "Model calls: 18." in result.output  # 6*2*1 + 6
    assert "not the whole paper" in result.output


def test_cli_stops_before_any_model_when_no_rewrite_passes(monkeypatch, paper, tmp_path):
    seen = []

    def make(spec, min_gap=None):
        if spec == "openai:writer":
            return Scripted(spec, lambda c, n: "Nothing like the sentence and without its numbers at all in it.")
        return Scripted(spec, lambda c, n: seen.append(c) or "{}")

    monkeypatch.setattr(claim_cli, "make_provider", make)
    result = runner.invoke(app, ["verify", "--paper", str(paper), "--model", "gemini:m", "--reword-with", "openai:writer",
                                 "--n-claims", "2", "--price-per-call", "0", "--yes", "--out", str(tmp_path / "o")])
    assert result.exit_code == 1 and "no model was tested" in result.output and not seen


def test_cli_reuse_gives_a_new_model_the_identical_claims(monkeypatch, paper, tmp_path):
    seen = []
    monkeypatch.setattr(claim_cli, "make_provider", _factory(None, seen))
    first = tmp_path / "first"
    assert runner.invoke(app, ["verify", "--paper", str(paper), "--model", "gemini:m", "--reword-with", "openai:writer",
                               "--n-claims", "3", "--k-runs", "1", "--seed", "1", "--price-per-call", "0", "--yes",
                               "--out", str(first)]).exit_code == 0
    second = tmp_path / "second"
    result = runner.invoke(app, ["verify", "--paper", str(paper), "--model", "anthropic:other", "--reuse-claims",
                                 str(first / "verify_results.json"), "--k-runs", "1", "--price-per-call", "0", "--yes",
                                 "--out", str(second)])
    assert result.exit_code == 0, result.output
    a = json.loads((first / "verify_results.json").read_text())
    b = json.loads((second / "verify_results.json").read_text())
    assert a["claims"] == b["claims"] and b["claim_style"]["writer"] == "openai:writer"


def test_cli_rejects_reword_together_with_reuse(paper, tmp_path):
    result = runner.invoke(app, ["verify", "--paper", str(paper), "--model", "gemini:m", "--reword-with", "openai:w",
                                 "--reuse-claims", str(paper), "--estimate", "--price-per-call", "0"])
    assert result.exit_code == 1 and "drop --reword-with" in result.output


def test_reuse_rejects_wrong_paper_and_bad_files(paper, tmp_path):
    good = {"tool": "evalguard-claimcheck", "paper": {"fingerprint": "abc"},
            "claims": [{"id": "p1-s", "pair_id": "p1", "text": "t", "label": "supported", "kind": "original"}]}
    f = tmp_path / "r.json"
    f.write_text(json.dumps(good))
    assert load_claims(f, "abc")[0][0].id == "p1-s"
    with pytest.raises(ReuseError):
        load_claims(f, "different")  # another paper
    for bad in [{"tool": "other"}, {**good, "claims": []},
                {**good, "claims": [{**good["claims"][0], "label": "maybe"}]},
                {**good, "claims": good["claims"] * 2},
                {**good, "claims": [{"id": "x"}]}]:
        f.write_text(json.dumps(bad))
        with pytest.raises(ReuseError):
            load_claims(f, "abc")
    f.write_text("not json")
    with pytest.raises(ReuseError):
        load_claims(f, "abc")


def test_error_label_shows_the_status_but_never_the_message():
    from evalharness.claimcheck.verify import error_label

    class Http(Exception):
        code = 503

    assert error_label(Http("secret sk-1")) == "Http (HTTP 503)"
    assert error_label(RuntimeError("secret")) == "RuntimeError"

    class Odd(Exception):
        code = "boom"

    assert error_label(Odd()) == "Odd"


@pytest.mark.parametrize("model, in_message", [("gemma-4-31b-it", True), ("gemini-3.5-flash-lite", False)])
def test_gemma_gets_the_instruction_in_the_message_not_as_a_system_instruction(monkeypatch, model, in_message):
    pytest.importorskip("google.genai")
    from types import SimpleNamespace as S
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    provider = providers.make_provider(f"gemini:{model}", min_gap=0)
    seen = {}

    def fake(**kwargs):
        seen.update(kwargs)
        return S(candidates=[S(finish_reason=S(name="STOP"))], text="ok")

    provider._client = S(models=S(generate_content=fake))
    assert provider.complete("SYSTEM TEXT", "USER TEXT") == "ok"
    assert ("SYSTEM TEXT" in seen["contents"]) is in_message
    assert (seen["config"].system_instruction is None) is in_message


def test_our_own_call_errors_show_their_fixed_message():
    from evalharness.claimcheck.verify import error_label

    assert error_label(providers.CallError("The reply was cut off at max_output_tokens.")) == (
        "CallError: The reply was cut off at max_output_tokens."
    )


def test_gemma_gets_more_time_and_more_output_room(monkeypatch):
    pytest.importorskip("google.genai")
    from types import SimpleNamespace as S
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    slow = providers.make_provider("gemini:gemma-4-31b-it", min_gap=0)
    fast = providers.make_provider("gemini:gemini-3.5-flash-lite", min_gap=0)
    assert slow._client._api_client._http_options.timeout == int(providers.SLOW_MODEL_TIMEOUT_SECONDS * 1000)
    assert fast._client._api_client._http_options.timeout == int(providers.TIMEOUT_SECONDS * 1000)
    seen = {}

    def fake(**kwargs):
        seen.update(kwargs)
        return S(candidates=[S(finish_reason=S(name="STOP"))], text="ok")

    slow._client = S(models=S(generate_content=fake))
    slow.complete("s", "u")
    assert seen["config"].max_output_tokens == providers.GEMMA_MAX_TOKENS
