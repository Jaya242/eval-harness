"""Build a labelled claim set from the paper itself, with no human labels.

``supported`` claims are real sentences from the paper. Each has a ``contradicted`` twin made
by one mechanical change (a number, a negation or an antonym), so every claim has a label by
construction. Limits: a supported claim is a verbatim sentence, which is an easy test, and a
sentence that depends on context outside itself can make a twin that is not clearly false. The
filters below drop the common cases but cannot remove every one.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

from evalharness.experiment import derive_seed

SUPPORTED = "supported"
CONTRADICTED = "contradicted"

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'])")
_BAD_START = re.compile(
    r"^(this|these|those|that|it|they|such|however|thus|therefore|hence|also|moreover|"
    r"furthermore|additionally|in addition|for example|for instance|see|as shown|here|then|"
    r"but|and|so|while|although|we ask)\b",
    re.IGNORECASE,
)
_BAD_CONTENT = re.compile(
    r"\b(fig(?:ure)?s?|tab(?:le)?s?|eq(?:uation)?s?|sec(?:tion)?s?|appendix|et al|refs?|references?)\b"
    r"|\bproceedings\b|\bsymposium\b|\bconference\b|\bannual meeting\b|\bassociation for\b|\barxiv\b|\bisbn\b"
    r"|\bpp?\.|\bvol\.|\bpages?\s+\d|\backnowledg\w*"
    r"|\s\d{1,2}\s[A-Z][a-z]+\s[A-Z]"  # a section heading run into the text: "1 Introduction The ..."
    r"|\[\d|\bdoi\b|https?://|www\.|@|©|[|*`#_{}<>]",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(%?)(?![\w])")
_NEGATABLE = re.compile(r"\b(is|are|was|were|does|do|did|can|could|will|would|should|has|have)\b")
_ALREADY_NEGATED = re.compile(r"\b(not|no|never|cannot)\b|n't", re.IGNORECASE)
# Negating a sentence with one of these gives a claim that can still be partly true
# ("not always" is not the opposite of "always"), so such sentences get no negation twin.
_QUANTIFIED = re.compile(r"\b(always|all|every|each|only|any|most|some|many|few|both|either|never|often|usually)\b", re.IGNORECASE)

_ANTONYM_PAIRS = [
    ("increase", "decrease"), ("increases", "decreases"), ("increased", "decreased"),
    ("higher", "lower"), ("improves", "worsens"), ("improved", "worsened"),
    ("outperforms", "underperforms"), ("outperformed", "underperformed"),
    ("faster", "slower"), ("larger", "smaller"), ("better", "worse"),
    ("more", "less"), ("above", "below"), ("positive", "negative"),
    ("significant", "insignificant"), ("before", "after"),
]
_ANTONYMS: dict[str, str] = {}
for _a, _b in _ANTONYM_PAIRS:
    _ANTONYMS[_a] = _b
    _ANTONYMS[_b] = _a
_ANTONYM_RE = re.compile(r"\b(" + "|".join(sorted(_ANTONYMS, key=len, reverse=True)) + r")\b", re.IGNORECASE)


@dataclass(frozen=True)
class Claim:
    id: str
    pair_id: str
    text: str
    label: str  # SUPPORTED or CONTRADICTED
    kind: str  # "original" for supported claims, else number / negation / antonym
    plain: str | None = None  # the mechanical wording, when ``text`` is a rewrite of it
    keep: str | None = None  # the phrase a rewrite must keep, so a false claim stays false

    def to_dict(self) -> dict:
        d = {"id": self.id, "pair_id": self.pair_id, "text": self.text,
             "label": self.label, "kind": self.kind}
        if self.plain is not None:
            d["plain"] = self.plain
        return d


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]


_ENDS_IN_ABBREVIATION = re.compile(r"\b(e\.g|i\.e|et al|vs|cf|approx|fig|eq|no)\.$", re.IGNORECASE)


def _eligible(sentence: str) -> bool:
    if not 50 <= len(sentence) <= 280 or not sentence.endswith("."):
        return False
    # A sentence split at "e.g." or "et al." leaves a fragment: open brackets or an abbreviation at the end.
    if sentence.count("(") != sentence.count(")") or _ENDS_IN_ABBREVIATION.search(sentence):
        return False
    if len(sentence.split()) < 8:
        return False
    if sum(c.isalpha() or c == " " for c in sentence) / len(sentence) < 0.80:
        return False
    if not sentence[0].isupper():  # a fragment: starts mid-sentence or with a bracket
        return False
    return not _BAD_START.match(sentence) and not _BAD_CONTENT.search(sentence)


def _mutate_number(sentence: str) -> tuple[str, str] | None:
    # A year in a citation, "Smith (2020)", is a bibliography detail, not a finding: leave it.
    m = next((x for x in _NUMBER.finditer(sentence)
              if not (re.fullmatch(r"(19|20)\d\d", x.group(1)) and sentence[x.start() - 1: x.start()] == "(")), None)
    if not m:
        return None
    raw, percent = m.group(1), m.group(2)
    value = float(raw.replace(",", ""))
    if percent:
        new = value + 15 if value < 50 else value - 15
    elif "." not in raw and 1800 <= value <= 2099:
        new = value + 3 if value < 2020 else value - 3
    else:
        new = value * 2 if value else 1.0
    decimals = len(raw.split(".")[1]) if "." in raw else 0
    text = f"{new:,.{decimals}f}" if "," in raw else f"{new:.{decimals}f}"
    if text == raw:
        return None
    return sentence[: m.start()] + text + percent + sentence[m.end():], text + percent


def _mutate_negation(sentence: str) -> tuple[str, str] | None:
    if _ALREADY_NEGATED.search(sentence) or _QUANTIFIED.search(sentence):
        return None
    m = _NEGATABLE.search(sentence)
    if not m:
        return None
    return sentence[: m.end()] + " not" + sentence[m.end():], m.group(1) + " not"


def _mutate_antonym(sentence: str) -> tuple[str, str] | None:
    m = _ANTONYM_RE.search(sentence)
    if not m:
        return None
    word = m.group(1)
    new = _ANTONYMS[word.lower()]
    if word[0].isupper():
        new = new.capitalize()
    return sentence[: m.start()] + new + sentence[m.end():], new


_MUTATORS = {"number": _mutate_number, "negation": _mutate_negation, "antonym": _mutate_antonym}


def generate_claims(text: str, n_pairs: int, seed: int) -> list[Claim]:
    """Up to ``n_pairs`` (supported, contradicted) pairs, the same for the same text and seed."""
    rng = random.Random(derive_seed(seed, "claimcheck", "claims"))
    sentences = list(dict.fromkeys(s for s in split_sentences(text) if _eligible(s)))
    rng.shuffle(sentences)
    claims: list[Claim] = []
    for sentence in sentences:
        if len(claims) >= 2 * n_pairs:
            break
        kinds = list(_MUTATORS)
        rng.shuffle(kinds)
        for kind in kinds:
            edit = _MUTATORS[kind](sentence)
            if edit and edit[0] != sentence:
                pair = f"p{len(claims) // 2 + 1:03d}"
                claims.append(Claim(f"{pair}-s", pair, sentence, SUPPORTED, "original"))
                claims.append(Claim(f"{pair}-c", pair, edit[0], CONTRADICTED, kind, keep=edit[1]))
                break
    return claims
