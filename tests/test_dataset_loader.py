"""The items.jsonl dataset loader, the optional grading-context fields, and the v1/v2 fingerprint."""
import json

import pytest

from evalharness.experiment import dataset_fingerprint
from evalharness.fixtures.loader import (
    DATASET_FILENAME,
    MAX_DATASET_BYTES,
    DatasetError,
    load_dataset_from_dir,
    load_demo_answers,
)
from evalharness.types import Answer

SECRET = "SECRET-answer-text-do-not-echo"


def write(tmp_path, *lines, name=DATASET_FILENAME, newline="\n"):
    (tmp_path / name).write_text(newline.join(lines) + newline, encoding="utf-8")
    return tmp_path


def row(**fields):
    base = {"id": "a1", "answer": "An answer."}
    base.update(fields)
    return json.dumps(base, ensure_ascii=False)  # raw UTF-8 in the file, not u-escapes


# --- the happy paths -------------------------------------------------------------------------------

def test_answers_only(tmp_path):
    write(tmp_path, row(id="a1", answer="First."), row(id="a2", answer="Second."))
    items = load_dataset_from_dir(tmp_path)
    assert [(a.id, a.text, a.question, a.reference_answer) for a in items] == [
        ("a1", "First.", None, None), ("a2", "Second.", None, None)]
    assert all(a.metadata == {} for a in items)


def test_question_and_reference_answer_are_loaded(tmp_path):
    write(tmp_path, row(id="q1-a", question="What is X?", reference_answer="X is Y."),
          row(id="q1-b", answer="Another.", question="What is X?", reference_answer="X is Y."))
    items = load_dataset_from_dir(tmp_path)
    assert [(a.question, a.reference_answer) for a in items] == [("What is X?", "X is Y.")] * 2


def test_only_a_question_is_allowed(tmp_path):
    write(tmp_path, row(id="a1", question="Q?"), row(id="a2", question="Q?"))
    items = load_dataset_from_dir(tmp_path)
    assert all(a.question == "Q?" and a.reference_answer is None for a in items)


def test_null_means_not_given_on_every_item(tmp_path):
    write(tmp_path, row(id="a1", question=None), row(id="a2", question=None, reference_answer=None))
    assert all(a.question is None and a.reference_answer is None for a in load_dataset_from_dir(tmp_path))


def test_file_order_blank_lines_crlf_and_bom(tmp_path):
    lines = ["", row(id="b", answer="naïve σ answer"), "   ", row(id="a", answer="second"), ""]
    (tmp_path / DATASET_FILENAME).write_bytes(b"\xef\xbb\xbf" + "\r\n".join(lines).encode("utf-8"))
    items = load_dataset_from_dir(tmp_path)
    assert [a.id for a in items] == ["b", "a"]  # file order, not sorted
    assert items[0].text == "naïve σ answer"  # the BOM belongs to the file, not to the first id


def test_raw_u2028_and_u0085_in_a_string_survive_loading_and_do_not_split_the_line(tmp_path):
    """Written as actual UTF-8 bytes: json.dumps would escape these, and str.splitlines()
    would break the line at them. They are legal unescaped inside a JSON string."""
    raw = ('{"id": "a", "answer": "x\u2028y\u0085z"}\n'      # real characters in the file
           '{"id": "b", "answer": "second"}\n')
    data = raw.encode("utf-8")
    assert "\u2028".encode("utf-8") in data and "\u0085".encode("utf-8") in data  # not an escape sequence
    assert len(raw.splitlines()) == 4  # what a splitlines()-based reader would have seen
    (tmp_path / DATASET_FILENAME).write_bytes(data)
    items = load_dataset_from_dir(tmp_path)
    assert [a.id for a in items] == ["a", "b"]
    assert items[0].text == "x\u2028y\u0085z"


def test_non_ascii_text_is_loaded_from_raw_utf8_and_from_escapes_alike(tmp_path):
    (tmp_path / DATASET_FILENAME).write_bytes(
        '{"id": "a", "answer": "σ é"}\n{"id": "b", "answer": "\\u03c3 \\u00e9"}\n'.encode("utf-8"))
    assert [a.text for a in load_dataset_from_dir(tmp_path)] == ["σ é", "σ é"]


def test_answers_load_into_the_existing_answer_type(tmp_path):
    write(tmp_path, row())
    assert isinstance(load_dataset_from_dir(tmp_path)[0], Answer)


# --- strictness ------------------------------------------------------------------------------------

@pytest.mark.parametrize("extra", ["label", "expected_score", "score", "metadata", "Question", "reference"])
def test_unknown_fields_are_rejected_by_name(tmp_path, extra):
    write(tmp_path, row(**{extra: "good answer"}))
    with pytest.raises(DatasetError, match=rf"line 1: unknown field.*'{extra}'"):
        load_dataset_from_dir(tmp_path)


def test_missing_required_fields(tmp_path):
    write(tmp_path, json.dumps({"answer": "x"}))
    with pytest.raises(DatasetError, match=r"line 1: missing required field 'id'"):
        load_dataset_from_dir(tmp_path)
    write(tmp_path, json.dumps({"id": "a1"}))
    with pytest.raises(DatasetError, match=r"line 1: missing required field 'answer'"):
        load_dataset_from_dir(tmp_path)


@pytest.mark.parametrize("field, value", [
    ("answer", 5), ("answer", True), ("answer", ["x"]), ("answer", None), ("answer", ""), ("answer", "  \n "),
    ("question", 5), ("question", ""), ("question", "   "), ("reference_answer", {"a": 1}),
    ("id", 7), ("id", None), ("id", True), ("id", ["a1"]),
])
def test_values_must_be_strings_and_text_must_not_be_empty(tmp_path, field, value):
    write(tmp_path, row(**{field: value}))
    with pytest.raises(DatasetError, match=rf"line 1: .*'{field}'"):
        load_dataset_from_dir(tmp_path)


@pytest.mark.parametrize("bad_id", [
    "a b", "a/b", "a\\b", "a::b", "-a", ".a", "_a", "é1", "a\nb", "a" * 65, "http://x", "a,b", "../a",
    " a1", "a1 ", "a1\n", "\ta1", "a1\u00a0", "", " ", "\n",
])
def test_ids_must_be_safe_labels(tmp_path, bad_id):
    write(tmp_path, row(id=bad_id))
    with pytest.raises(DatasetError, match=r"line 1: field 'id' must be 1-64 characters"):
        load_dataset_from_dir(tmp_path)


@pytest.mark.parametrize("good_id", ["a", "A1", "gs2-federalism-01", "q1.a_2", "0", "a" * 64])
def test_ordinary_ids_are_accepted(tmp_path, good_id):
    write(tmp_path, row(id=good_id))
    assert load_dataset_from_dir(tmp_path)[0].id == good_id


def test_duplicate_ids_name_both_lines(tmp_path):
    write(tmp_path, row(id="a1"), "", row(id="a2"), row(id="a1"))
    with pytest.raises(DatasetError, match=r"line 4: duplicate id \(first used on line 1\)"):
        load_dataset_from_dir(tmp_path)


def test_duplicate_keys_in_one_object_are_rejected_not_silently_merged(tmp_path):
    (tmp_path / DATASET_FILENAME).write_text('{"id": "a1", "answer": "x", "answer": "y"}\n', encoding="utf-8")
    with pytest.raises(DatasetError, match=r"line 1: a key appears twice"):
        load_dataset_from_dir(tmp_path)


@pytest.mark.parametrize("line, match", [
    ("not json", r"line 1: not valid JSON"),
    ('{"id": "a1", "answer": "x"', r"line 1: not valid JSON"),
    ('["a1", "x"]', r"line 1: each line must be a JSON object"),
    ('"just a string"', r"line 1: each line must be a JSON object"),
    ("null", r"line 1: each line must be a JSON object"),
    ("42", r"line 1: each line must be a JSON object"),
])
def test_each_line_must_be_a_json_object(tmp_path, line, match):
    (tmp_path / DATASET_FILENAME).write_text(line + "\n", encoding="utf-8")
    with pytest.raises(DatasetError, match=match):
        load_dataset_from_dir(tmp_path)


@pytest.mark.parametrize("field", ["question", "reference_answer"])
def test_a_context_field_must_be_on_every_item_or_on_none(tmp_path, field):
    write(tmp_path, row(id="a1", **{field: "ctx"}), row(id="a2"))
    with pytest.raises(DatasetError, match=rf"'{field}' is given on line 1 but missing on line 2"):
        load_dataset_from_dir(tmp_path)
    write(tmp_path, row(id="a1"), row(id="a2", **{field: None}), row(id="a3", **{field: "ctx"}))
    with pytest.raises(DatasetError, match=rf"'{field}' is given on line 3 but missing on line 1"):
        load_dataset_from_dir(tmp_path)


def test_question_and_reference_are_independent_fields(tmp_path):
    write(tmp_path, row(id="a1", question="Q?"), row(id="a2", question="Q?"))  # no reference anywhere: fine
    assert load_dataset_from_dir(tmp_path)[0].reference_answer is None


@pytest.mark.parametrize("content", ["", "\n\n", "   \n"])
def test_no_items_is_an_error(tmp_path, content):
    (tmp_path / DATASET_FILENAME).write_text(content, encoding="utf-8")
    with pytest.raises(DatasetError, match="contains no items"):
        load_dataset_from_dir(tmp_path)


# --- files and directories -------------------------------------------------------------------------

def test_missing_directory_and_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset directory not found"):
        load_dataset_from_dir(tmp_path / "nope")
    with pytest.raises(FileNotFoundError, match=r"items\.jsonl not found"):
        load_dataset_from_dir(tmp_path)


def test_a_file_where_the_directory_should_be(tmp_path):
    f = tmp_path / "x.jsonl"
    f.write_text(row() + "\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Dataset directory not found"):
        load_dataset_from_dir(f)


def test_a_directory_named_items_jsonl(tmp_path):
    (tmp_path / DATASET_FILENAME).mkdir()
    with pytest.raises(FileNotFoundError, match=r"items\.jsonl not found"):
        load_dataset_from_dir(tmp_path)


def test_invalid_utf8(tmp_path):
    (tmp_path / DATASET_FILENAME).write_bytes(b'{"id": "a1", "answer": "\xff\xfe"}\n')
    with pytest.raises(DatasetError, match="not valid UTF-8"):
        load_dataset_from_dir(tmp_path)


def test_oversized_file_is_refused_before_reading(tmp_path, monkeypatch):
    write(tmp_path, row())
    monkeypatch.setattr("evalharness.fixtures.loader.MAX_DATASET_BYTES", 5)
    with pytest.raises(DatasetError, match="larger than"):
        load_dataset_from_dir(tmp_path)
    assert MAX_DATASET_BYTES == 32 * 1024 * 1024


def test_the_text_files_loader_ignores_items_jsonl(tmp_path):
    from evalharness.fixtures.loader import load_answers_from_dir
    write(tmp_path, row())
    (tmp_path / "a.txt").write_text("plain", encoding="utf-8")
    assert [a.id for a in load_answers_from_dir(tmp_path)] == ["a"]


# --- errors never echo the content -----------------------------------------------------------------

@pytest.mark.parametrize("line", [
    json.dumps({"id": "a1", "answer": SECRET, "label": "x"}),
    json.dumps({"id": "a1", "answer": SECRET, "question": 5}),
    '{"id": "a1", "answer": "%s", "id": "a2"}' % SECRET,
    json.dumps({"id": "bad id " + SECRET, "answer": "x"}),
])
def test_error_messages_do_not_contain_dataset_text(tmp_path, line):
    (tmp_path / DATASET_FILENAME).write_text(line + "\n", encoding="utf-8")
    with pytest.raises(DatasetError) as caught:
        load_dataset_from_dir(tmp_path)
    assert SECRET not in str(caught.value)


def test_malformed_json_error_does_not_echo_the_line(tmp_path):
    (tmp_path / DATASET_FILENAME).write_text('{"id": "a1", "answer": "%s" oops\n' % SECRET, encoding="utf-8")
    with pytest.raises(DatasetError) as caught:
        load_dataset_from_dir(tmp_path)
    assert SECRET not in str(caught.value)


def test_a_context_inconsistency_error_does_not_echo_context(tmp_path):
    write(tmp_path, row(id="a1", question=SECRET), row(id="a2"))
    with pytest.raises(DatasetError) as caught:
        load_dataset_from_dir(tmp_path)
    assert SECRET not in str(caught.value)


# --- text is preserved exactly; whitespace-only text is rejected -----------------------------------

EDGE_CASES = [
    "  leading and trailing spaces  ",
    "\n\nleading and trailing newlines\n\n",
    "\ttabs\t",
    "\u00a0non-breaking\u00a0",
    "\u2028separators\u2028",
    "\u3000ideographic\u3000",
    " \r\nCRLF edge\r\n ",
    "interior   spaces\n\n\tand\ttabs are kept",
    "e\u0301 decomposed accent is not normalised",
    "trailing space after a newline \n ",
]


@pytest.mark.parametrize("value", EDGE_CASES)
@pytest.mark.parametrize("field", ["answer", "question", "reference_answer"])
def test_text_fields_are_preserved_exactly_as_supplied(tmp_path, field, value):
    fields = {"question": "q", "reference_answer": "r", "answer": "a"}
    fields[field] = value
    write(tmp_path, row(id="a1", **fields), row(id="a2", **{k: v + "!" for k, v in fields.items()}))
    item = load_dataset_from_dir(tmp_path)[0]
    assert getattr(item, "text" if field == "answer" else field) == value


@pytest.mark.parametrize("blank", [" ", "   ", "\n", "\t", "\r\n", " \n\t ", "\u00a0", "\u2028", "\u3000", "\u00a0\u2028 "])
@pytest.mark.parametrize("field", ["answer", "question", "reference_answer"])
def test_whitespace_only_text_is_rejected_in_every_text_field(tmp_path, field, blank):
    fields = {"question": "q", "reference_answer": "r"}
    fields[field] = blank
    write(tmp_path, row(id="a1", **{k: v for k, v in fields.items()}))
    with pytest.raises(DatasetError, match=rf"line 1: field '{field}' is empty"):
        load_dataset_from_dir(tmp_path)


def test_a_valid_value_is_never_replaced_by_a_trimmed_copy(tmp_path):
    original = "  keep  me \n"
    write(tmp_path, row(answer=original, question=original, reference_answer=original))
    item = load_dataset_from_dir(tmp_path)[0]
    assert item.text is not None and item.text == original
    assert item.question == original and item.reference_answer == original
    assert item.text != original.strip()


def test_the_txt_loader_still_strips_each_file(tmp_path):
    from evalharness.fixtures.loader import load_answers_from_dir
    (tmp_path / "a.txt").write_text("  naïve σ answer \n", encoding="utf-8")
    assert load_answers_from_dir(tmp_path)[0].text == "naïve σ answer"


# --- unpaired surrogates are rejected with a controlled error --------------------------------------
#
# A JSON escape such as "\ud800" decodes to a lone surrogate code point: a str that cannot be
# encoded as UTF-8, so the fingerprint (which hashes the text) would raise UnicodeEncodeError.
# The loader must reject it first, naming the line and field but never the value.

LONE_SURROGATES = [
    r"\ud800", r"\udbff", r"\udc00", r"\udfff",   # both ends of the high and low ranges
    r"\ude00\ud83d",                               # a pair in the wrong order
    r"\ud83d\ud83d",                               # two high surrogates
    r"\ud83d",                                     # the first half of an emoji, alone
    r"text before \ud800 and after",               # inside ordinary text
    r"\ud800 starts", r"ends \udc00",              # at either edge
]
TEXT_FIELDS = ["answer", "question", "reference_answer"]


def raw_line(item_id="a1", **escaped_fields):
    """A JSONL line built by hand, so the surrogate stays a JSON escape in the file."""
    fields = {"answer": "ok"}
    fields.update(escaped_fields)
    body = ", ".join(f'"{k}": "{v}"' for k, v in fields.items())
    return '{"id": "%s", %s}' % (item_id, body)


@pytest.mark.parametrize("escaped", LONE_SURROGATES)
@pytest.mark.parametrize("field", TEXT_FIELDS)
def test_an_unpaired_surrogate_is_rejected_in_every_text_field(tmp_path, field, escaped):
    others = {f: "fine" for f in ("question", "reference_answer")}  # context must be consistent
    good = raw_line("a1", **others)
    bad = raw_line("a2", **{**others, field: escaped})
    (tmp_path / DATASET_FILENAME).write_text("\n".join([good, bad]) + "\n", encoding="utf-8")
    with pytest.raises(DatasetError) as caught:
        load_dataset_from_dir(tmp_path)
    assert not isinstance(caught.value, UnicodeError)
    assert f"line 2: field '{field}' contains an unpaired surrogate" in str(caught.value)


@pytest.mark.parametrize("field", TEXT_FIELDS)
def test_the_error_names_the_line_after_blank_lines_and_never_shows_the_value(tmp_path, field):
    lines = [raw_line("a1"), "", "   ", raw_line("a2"), raw_line("a3", **{field: "SECRETTEXT-" + r"\ud800"})]
    if field != "answer":  # keep the context fields all-or-none on the good lines
        lines[0] = raw_line("a1", **{field: "ok"})
        lines[3] = raw_line("a2", **{field: "ok"})
    (tmp_path / DATASET_FILENAME).write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(DatasetError) as caught:
        load_dataset_from_dir(tmp_path)
    message = str(caught.value)
    assert f"line 5: field '{field}' contains an unpaired surrogate" in message
    assert "SECRETTEXT" not in message                       # none of the value
    assert "ud800" not in message.lower() and "\ud800" not in message and "\\u" not in message


def test_a_surrogate_in_the_id_is_an_id_error_not_a_crash(tmp_path):
    (tmp_path / DATASET_FILENAME).write_text(raw_line(r"a\ud800") + "\n", encoding="utf-8")
    with pytest.raises(DatasetError, match=r"line 1: field 'id' must be 1-64 characters") as caught:
        load_dataset_from_dir(tmp_path)
    assert "ud800" not in str(caught.value).lower()


def test_a_surrogate_written_as_raw_bytes_is_rejected_as_invalid_utf8(tmp_path):
    # ED A0 80 is the UTF-8-style encoding of U+D800 (CESU/WTF-8). Strict UTF-8 refuses it.
    (tmp_path / DATASET_FILENAME).write_bytes(b'{"id": "a1", "answer": "x\xed\xa0\x80y"}\n')
    with pytest.raises(DatasetError, match="not valid UTF-8"):
        load_dataset_from_dir(tmp_path)


BS = chr(92)  # a backslash: escapes are assembled from it, so they cannot turn into real characters


def json_escape(*units):
    """The JSON text for UTF-16 code units, for example 0xD83D -> a backslash, then ``ud83d``."""
    return "".join(f"{BS}u{unit:04x}" for unit in units)


def test_a_valid_surrogate_pair_escape_is_an_emoji_and_loads(tmp_path):
    grin, thumbs, flag = chr(0x1F600), chr(0x1F44D), chr(0x1F1E6)
    escaped = {
        "answer": json_escape(0xD83D, 0xDE00) + " ok",
        "question": json_escape(0xD83D, 0xDC4D) + "?",
        "reference_answer": json_escape(0xD83C, 0xDDE6),
    }
    expected = {"answer": grin + " ok", "question": thumbs + "?", "reference_answer": flag}

    # The file holds the ASCII escape text, and none of the characters those escapes stand for.
    data = (raw_line("a1", **escaped) + "\n").encode("utf-8")
    assert data.isascii()
    for units in ((0xD83D, 0xDE00), (0xD83D, 0xDC4D), (0xD83C, 0xDDE6)):
        assert json_escape(*units).encode("ascii") in data
    for char in (grin, thumbs, flag):
        assert char.encode("utf-8") not in data
    (tmp_path / DATASET_FILENAME).write_bytes(data)
    from_escapes = load_dataset_from_dir(tmp_path)
    assert (from_escapes[0].text, from_escapes[0].question, from_escapes[0].reference_answer) == (
        expected["answer"], expected["question"], expected["reference_answer"])
    for value in (from_escapes[0].text, from_escapes[0].question, from_escapes[0].reference_answer):
        value.encode("utf-8")  # a real pair, not two lone surrogates: this does not raise

    # The same values supplied as raw UTF-8 emoji give an identical item and fingerprint.
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    raw_data = (raw_line("a1", **expected) + "\n").encode("utf-8")
    assert not raw_data.isascii() and grin.encode("utf-8") in raw_data
    (raw_dir / DATASET_FILENAME).write_bytes(raw_data)
    from_raw = load_dataset_from_dir(raw_dir)
    assert from_raw == from_escapes
    assert dataset_fingerprint(from_raw) == dataset_fingerprint(from_escapes)


VALID_UNICODE = [
    "plain ascii",
    "naïve σ answer, ünïcödé",
    "日本語のテキスト and 中文",
    "العربية و עברית",
    "emoji \U0001F600 \U0001F44D\U0001F3FD \U0001F468‍\U0001F469‍\U0001F467 \U0001F1EE\U0001F1F3",
    "é decomposed and é composed",
    "highest code point \U0010FFFF and \U00010000",
    "replacement char � and zero width ​",
    "an interior BOM char ﻿ is just text",
    "nul \u0000 and controls \u0001 \u001f are JSON-legal",
]


@pytest.mark.parametrize("text", VALID_UNICODE)
@pytest.mark.parametrize("field", TEXT_FIELDS)
def test_valid_unicode_loads_unchanged_and_fingerprints_in_every_text_field(tmp_path, field, text):
    fields = {"answer": "a", "question": "q", "reference_answer": "r"}
    fields[field] = text
    other = {k: v + "!" for k, v in fields.items()}
    lines = [json.dumps({"id": "a1", **fields}), json.dumps({"id": "a2", **other}, ensure_ascii=False)]
    (tmp_path / DATASET_FILENAME).write_text("\n".join(lines) + "\n", encoding="utf-8")
    items = load_dataset_from_dir(tmp_path)
    assert getattr(items[0], "text" if field == "answer" else field) == text
    fingerprint = dataset_fingerprint(items)  # must not raise UnicodeEncodeError
    assert fingerprint.startswith("v2:")


def test_every_dataset_that_loads_can_be_fingerprinted(tmp_path):
    lines = [json.dumps({"id": f"a{i}", "answer": text}, ensure_ascii=bool(i % 2)) for i, text in enumerate(VALID_UNICODE)]
    (tmp_path / DATASET_FILENAME).write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert dataset_fingerprint(load_dataset_from_dir(tmp_path)).startswith("v1:")


def test_unicode_fingerprints_are_stable_and_distinguish_similar_text(tmp_path):
    def fp(text):
        d = tmp_path / str(len(list(tmp_path.iterdir())))
        d.mkdir()
        (d / DATASET_FILENAME).write_text(json.dumps({"id": "a", "answer": text}) + "\n", encoding="utf-8")
        return dataset_fingerprint(load_dataset_from_dir(d))

    assert fp("\U0001F600") == fp("\U0001F600")
    assert fp("\U0001F600") == dataset_fingerprint([Answer(id="a", text="\U0001F600")])
    assert fp("é") != fp("é")  # decomposed and composed forms are different text
    assert fp("\U0001F600") != fp("\U0001F601")


# --- the fingerprint: v1 is untouched, v2 covers the context ---------------------------------------

DEMO_V1 = "v1:90de2778d37239dcbbc57bc11dff53cbbeed885c46920fb1942a0f882229030f"
PAIR_V1 = "v1:5d5d2bd2a5ba6af110538b3ef94914dd4214018a4d1782a2f2e0cada80619690"


def test_v1_fingerprints_are_unchanged_so_existing_calibrations_stay_valid():
    assert dataset_fingerprint(load_demo_answers()) == DEMO_V1
    assert dataset_fingerprint([Answer(id="a", text="x"), Answer(id="b", text="y")]) == PAIR_V1


def test_an_answers_only_jsonl_dataset_has_the_same_fingerprint_as_the_same_text_files(tmp_path):
    write(tmp_path, row(id="a", answer="x"), row(id="b", answer="y"))
    assert dataset_fingerprint(load_dataset_from_dir(tmp_path)) == PAIR_V1


def _ctx(**kw):
    return [Answer(id="a", text="x", **kw), Answer(id="b", text="y", **kw)]


def test_context_selects_the_v2_fingerprint():
    fp = dataset_fingerprint(_ctx(question="Q?"))
    assert fp.startswith("v2:") and len(fp) == 3 + 64


@pytest.mark.parametrize("a, b", [
    (dict(question="Q?"), dict(question="Q2?")),
    (dict(reference_answer="R"), dict(reference_answer="R2")),
    (dict(question="Q?"), dict(question="Q?", reference_answer="R")),
    (dict(question="Q?"), dict(reference_answer="Q?")),  # the same text in a different field
])
def test_editing_or_moving_context_changes_the_fingerprint(a, b):
    assert dataset_fingerprint(_ctx(**a)) != dataset_fingerprint(_ctx(**b))


def test_context_fingerprint_ignores_order_and_changes_with_text_or_id():
    items = _ctx(question="Q?")
    assert dataset_fingerprint(items) == dataset_fingerprint(list(reversed(items)))
    assert dataset_fingerprint(items) != dataset_fingerprint(
        [Answer(id="a", text="x2", question="Q?"), Answer(id="b", text="y", question="Q?")])
    assert dataset_fingerprint(items) != dataset_fingerprint(
        [Answer(id="a2", text="x", question="Q?"), Answer(id="b", text="y", question="Q?")])


def test_context_does_not_collide_with_the_same_dataset_without_it():
    assert dataset_fingerprint(_ctx(question="Q?")) != dataset_fingerprint(_ctx())


def test_fingerprint_rejects_duplicate_ids_in_both_versions():
    with pytest.raises(ValueError, match="Duplicate reference answer ids"):
        dataset_fingerprint([Answer(id="a", text="x"), Answer(id="a", text="y")])
    with pytest.raises(ValueError, match="Duplicate reference answer ids"):
        dataset_fingerprint([Answer(id="a", text="x", question="Q"), Answer(id="a", text="y", question="Q")])


def test_fingerprint_accepts_a_generator_like_before():
    assert dataset_fingerprint(a for a in [Answer(id="a", text="x"), Answer(id="b", text="y")]) == PAIR_V1


def test_fingerprint_never_contains_dataset_text():
    fp = dataset_fingerprint(_ctx(question=SECRET, reference_answer=SECRET))
    assert SECRET not in fp


def test_edge_whitespace_changes_the_fingerprint_in_the_dataset_format(tmp_path):
    def fp(**fields):
        d = tmp_path / str(len(list(tmp_path.iterdir())))
        d.mkdir()
        write(d, row(id="a", **fields), row(id="b", answer="y", **{k: v for k, v in fields.items() if k != "answer"}))
        return dataset_fingerprint(load_dataset_from_dir(d))

    variants = [fp(answer=a) for a in ("x", " x", "x ", "x\n", "\nx")]
    assert len(set(variants)) == len(variants)  # every edge-whitespace variant is distinct
    assert fp(answer="x", question="Q") != fp(answer="x", question="Q ")
    assert fp(answer="x", reference_answer="R") != fp(answer="x", reference_answer="\nR")
    assert fp(answer="x", question="Q").startswith("v2:") and fp(answer="x").startswith("v1:")


def test_legacy_txt_datasets_keep_their_stripped_v1_fingerprint(tmp_path):
    from evalharness.fixtures.loader import load_answers_from_dir
    (tmp_path / "a.txt").write_text("  x \n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("y", encoding="utf-8")
    assert dataset_fingerprint(load_answers_from_dir(tmp_path)) == PAIR_V1


def test_new_answer_fields_default_to_none_and_are_not_required():
    a = Answer(id="a", text="x")
    assert a.question is None and a.reference_answer is None
    assert Answer(id="a", text="x", metadata={"k": 1}).metadata == {"k": 1}
