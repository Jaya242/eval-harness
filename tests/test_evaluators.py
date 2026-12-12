"""Live-evaluator response parsing. `_parse` needs no API key or network, so the
instance is created without running __init__ (which requires ANTHROPIC_API_KEY)."""
import pytest

from evalharness.evaluators.superkalam import SuperKalamEvaluator
from evalharness.types import ALL_CRITERIA


@pytest.fixture()
def parse():
    ev = SuperKalamEvaluator.__new__(SuperKalamEvaluator)
    return lambda raw: ev._parse(raw, "a1")


GOOD = '{"understanding": 6.5, "structure": 7, "facts": 5.25, "depth": 4}'


def _with(**overrides):
    base = {"understanding": 5, "structure": 5, "facts": 5, "depth": 5}
    base.update(overrides)
    import json
    return json.dumps(base)


def test_parse_valid_response(parse):
    result = parse(GOOD)
    assert result.answer_id == "a1"
    assert [s.criterion for s in result.scores] == list(ALL_CRITERIA)
    assert result.by_criterion() == {
        "understanding": 6.5, "structure": 7.0, "facts": 5.25, "depth": 4.0,
    }


def test_parse_tolerates_fences_and_extra_keys(parse):
    raw = '```json\n{"understanding": 5, "structure": 5, "facts": 5, "depth": 5, "note": "x"}\n```'
    assert len(parse(raw).scores) == 4


def test_parse_accepts_range_boundaries(parse):
    result = parse(_with(understanding=0, depth=10))
    assert result.by_criterion()["understanding"] == 0.0
    assert result.by_criterion()["depth"] == 10.0


@pytest.mark.parametrize("bad", [85, 10.01, -0.01, -4, 1e9])
def test_parse_rejects_out_of_range_instead_of_clipping(parse, bad):
    with pytest.raises(ValueError, match=r"Out-of-range score for criterion 'facts'"):
        parse(_with(facts=bad))


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_parse_rejects_non_finite(parse, literal):
    raw = '{"understanding": %s, "structure": 5, "facts": 5, "depth": 5}' % literal
    with pytest.raises(ValueError, match=r"Non-finite score for criterion 'understanding'"):
        parse(raw)


def test_parse_rejects_null(parse):
    with pytest.raises(ValueError, match=r"Null score for criterion 'depth'"):
        parse(_with(depth=None))


@pytest.mark.parametrize("bad", ['"7"', '"high"', "true", "[5]"])
def test_parse_rejects_non_numeric(parse, bad):
    raw = '{"understanding": 5, "structure": 5, "facts": %s, "depth": 5}' % bad
    with pytest.raises(ValueError, match=r"Non-numeric score for criterion 'facts'"):
        parse(raw)


def test_parse_rejects_missing_criterion(parse):
    with pytest.raises(ValueError, match=r"Missing criterion 'depth'"):
        parse('{"understanding": 5, "structure": 5, "facts": 5}')


def test_parse_rejects_no_json_and_invalid_json(parse):
    with pytest.raises(ValueError, match="no JSON object"):
        parse("I cannot score this.")
    with pytest.raises(ValueError, match="invalid JSON"):
        parse('{"understanding": 5, "structure": 5,, "facts": 5, "depth": 5}')
