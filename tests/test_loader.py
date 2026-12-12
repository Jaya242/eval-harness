import pytest

from evalharness.fixtures.loader import load_answers_from_dir, load_demo_answers


def test_demo_answers_have_unique_ids_and_text():
    answers = load_demo_answers()
    assert len(answers) == 12
    assert len({a.id for a in answers}) == 12
    assert all(a.text.strip() for a in answers)


def test_load_from_dir_reads_utf8_and_strips(tmp_path):
    (tmp_path / "a.txt").write_text("  naïve σ answer \n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("second", encoding="utf-8")
    (tmp_path / "ignored.md").write_text("not an answer", encoding="utf-8")
    answers = load_answers_from_dir(tmp_path)
    assert [(a.id, a.text) for a in answers] == [("a", "naïve σ answer"), ("b", "second")]


def test_load_from_dir_strips_a_bom(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"\xef\xbb\xbfhello")
    assert load_answers_from_dir(tmp_path)[0].text == "hello"


def test_load_from_dir_rejects_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        load_answers_from_dir(tmp_path / "missing")


def test_load_from_dir_rejects_empty_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="No .txt files"):
        load_answers_from_dir(tmp_path)


@pytest.mark.parametrize("content", ["", "   ", "\n\n"])
def test_load_from_dir_rejects_blank_files_naming_the_file(tmp_path, content):
    (tmp_path / "blank.txt").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=r"blank\.txt.*empty"):
        load_answers_from_dir(tmp_path)


def test_load_from_dir_rejects_invalid_utf8_naming_the_file(tmp_path):
    (tmp_path / "bad.txt").write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ValueError, match=r"bad\.txt.*not valid UTF-8"):
        load_answers_from_dir(tmp_path)
