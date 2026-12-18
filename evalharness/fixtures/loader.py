"""Fixture and answer-set loaders.

Three paths:
  - load_demo_answers(): returns the 12 bundled UPSC-style answers used for demo mode.
  - load_answers_from_dir(path): loads every .txt file in a directory as one answer,
    using the filename stem as the answer id. Used for --answers=<dir>.
  - load_dataset_from_dir(path): loads ``items.jsonl`` from a directory: answers with
    optional grading context (a question and/or a reference answer). See below.

Dataset format (``<dir>/items.jsonl``): UTF-8, one JSON object per line, blank lines
ignored. Fields:

  id                 required. 1-64 characters from A-Z a-z 0-9 . _ - ; starts with a letter
                     or digit, with no surrounding whitespace. It appears in results and
                     reports, so choose one that is safe to show. It is never given to the
                     grader.
  answer             required. The student answer under test.
  question           optional. The question the answer responds to.
  reference_answer   optional. A model or reference answer the grader may compare with.

Text is kept exactly as written: ``answer``, ``question`` and ``reference_answer`` are never
stripped, trimmed or normalised, so leading and trailing whitespace (spaces, newlines,
tabs, non-breaking spaces) reaches the grader and is part of the dataset fingerprint. A text
field that is empty or only whitespace is rejected, and so is text containing an unpaired
surrogate code point (for example the JSON escape ``\\ud800`` on its own; a valid pair such as
``\\ud83d\\ude00`` is an emoji and is fine). This differs from the ``.txt`` loader,
which strips each file; that behaviour is unchanged. (The ``id`` is a label, not text: it is
checked against the pattern above and never altered.)

``null`` means "not given". Any other field is rejected (so a stray ``label`` or
``expected_score`` column cannot reach the grader by accident), as are duplicate keys and
duplicate ids. A context field must be present on every item or on none: a grader prompt
cannot sensibly assume it for some items only. Error messages give line numbers and field
names, never the text of an answer, question or reference.

Context describes the task, not the expected outcome. It is not scored, not perturbed, and
(once the isolation layer is in place) is passed identically for an original and its variants.
Reliability here means consistency; nothing in this format says what the right score is.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from evalharness.types import Answer

DATASET_FILENAME = "items.jsonl"
MAX_DATASET_BYTES = 32 * 1024 * 1024  # a guard against reading a wrong, huge file into memory
_ALLOWED_FIELDS = ("id", "answer", "question", "reference_answer")
_CONTEXT_FIELDS = ("question", "reference_answer")
_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class DatasetError(ValueError):
    """A dataset file is not usable. The message names a line and a field, never content."""

_DEMO_ANSWERS: list[tuple[str, str]] = [
    (
        "gs2-federalism-01",
        (
            "The Indian Constitution is quasi-federal because it combines strong central "
            "authority with substantial state autonomy. Article 246 read with the Seventh "
            "Schedule distributes legislative subjects across three lists.\n\n"
            "However, in times of national emergency under Article 352, the federal structure "
            "shifts sharply toward the Union. The 42nd Amendment in 1976 further centralized "
            "power, though the 44th Amendment in 1978 partially restored balance.\n\n"
            "Recent GST implementation in 2017 illustrates cooperative federalism because it "
            "required consensus across 29 states and the Union. Moreover, institutions like "
            "the NITI Aayog and Inter-State Council have strengthened horizontal coordination."
        ),
    ),
    (
        "gs2-federalism-02",
        (
            "Cooperative federalism in India rests on institutional and fiscal instruments. "
            "The Finance Commission, constituted every 5 years, mediates vertical and "
            "horizontal fiscal transfers.\n\n"
            "For example, the 15th Finance Commission recommended a 41% devolution share to "
            "states, down from 42% earlier because of the abolition of Jammu and Kashmir's "
            "special status. Additionally, centrally sponsored schemes have grown from 66 in "
            "2014 to fewer consolidated ones today.\n\n"
            "However, critics argue that cess and surcharge revenues, which grew to 20% of "
            "gross tax revenue by 2022, bypass the divisible pool, undermining true "
            "cooperative federalism."
        ),
    ),
    (
        "gs3-economy-01",
        (
            "India's inflation dynamics are shaped by both structural and cyclical factors. "
            "Food inflation, which forms 46% of the CPI basket, is volatile because of "
            "monsoon dependence and supply-chain fragmentation.\n\n"
            "The RBI adopted flexible inflation targeting in 2016 with a 4% target and a "
            "band of plus-or-minus 2%. However, when core inflation persistently exceeded 6% "
            "in 2022, the monetary policy committee raised the repo rate by 250 basis "
            "points over a year.\n\n"
            "Moreover, structural reforms like PM-KISAN and eNAM have partially addressed "
            "the supply side, but distributional consequences remain uneven across states."
        ),
    ),
    (
        "gs3-economy-02",
        (
            "The Insolvency and Bankruptcy Code enacted in 2016 restructured India's "
            "corporate debt-resolution regime. Prior to IBC, average resolution time was "
            "4.3 years with recovery of only 26% for creditors.\n\n"
            "For instance, by 2023 average resolution improved to 653 days with recovery "
            "rates of 32%, though below the initial target of 180 days. Moreover, the "
            "shift from a debtor-in-possession to a creditor-in-control model has "
            "realigned incentives.\n\n"
            "However, judicial delays and admission bottlenecks at the NCLT persist. "
            "Additionally, cross-border insolvency remains outside the framework — the "
            "UNCITRAL model law adoption has been deferred repeatedly since 2018."
        ),
    ),
    (
        "gs1-society-01",
        (
            "Urbanization in India has proceeded unevenly, with the urban population share "
            "rising from 17% in 1951 to 35% in 2021. Because of internal migration, cities "
            "like Bengaluru have grown 47% in a decade.\n\n"
            "This growth has strained infrastructure. For example, average commute times in "
            "Mumbai exceed 90 minutes each way, and only 33% of urban households had piped "
            "water in 2019.\n\n"
            "Moreover, the informal sector employs 80% of urban workers with no social "
            "security net. Schemes like AMRUT and Smart Cities have targeted select cities, "
            "but the coverage gap for tier-3 towns remains substantial."
        ),
    ),
    (
        "gs2-governance-01",
        (
            "The Right to Information Act of 2005 institutionalized transparency in Indian "
            "governance. It empowers citizens to seek information from any public authority "
            "within 30 days.\n\n"
            "For example, RTI queries have exposed irrigation-scheme misallocation in "
            "Maharashtra and highlighted PDS leakages nationally. Additionally, over 6 "
            "million RTI applications are filed annually.\n\n"
            "However, the 2019 amendment reduced the tenure autonomy of Information "
            "Commissioners because their tenure and salary now depend on central "
            "notification. Moreover, high pendency at CIC — over 22,000 cases in 2023 — "
            "weakens the accountability chain."
        ),
    ),
    (
        "gs3-environment-01",
        (
            "India's climate commitments include a 45% reduction in emissions intensity by "
            "2030 relative to 2005 levels. The revised NDC submitted in 2022 raised the "
            "non-fossil capacity target to 50%.\n\n"
            "For instance, installed solar capacity reached 70 GW by 2023 because of the "
            "SECI reverse-auction mechanism which drove tariffs to 2 rupees per unit. "
            "Additionally, the National Green Hydrogen Mission allocated 19,700 crore.\n\n"
            "However, coal still supplied 55% of primary energy in 2022. Moreover, the "
            "just-transition question for the 4 million coal-dependent workers remains "
            "unaddressed in policy documents."
        ),
    ),
    (
        "gs2-ir-01",
        (
            "India-China relations remain structurally contested despite economic "
            "interdependence. Bilateral trade crossed 135 billion dollars in 2022, with "
            "India running a deficit of 100 billion.\n\n"
            "The 2020 Galwan clash reset the strategic tenor because of the loss of 20 "
            "Indian soldiers. Additionally, India tightened FDI screening for neighboring "
            "countries, reducing Chinese inflows.\n\n"
            "However, at BRICS and SCO forums the two countries continue to cooperate. "
            "For example, both supported the New Development Bank's expansion in 2023. "
            "Managing this dual track — contest at the border, cooperation in multilateral "
            "fora — is the defining challenge."
        ),
    ),
    (
        "gs3-security-01",
        (
            "Cybersecurity has emerged as a top-tier national security concern for India. "
            "The Indian Computer Emergency Response Team recorded 1.4 million incidents in "
            "2022, up 62% year over year.\n\n"
            "For example, the AIIMS ransomware attack in 2022 disrupted patient services "
            "for 15 days. Additionally, the National Cyber Security Coordinator's office "
            "was strengthened in 2023.\n\n"
            "However, the 47% shortage of trained cybersecurity professionals limits "
            "operational readiness. Moreover, the pending Digital India Act, expected to "
            "replace the IT Act of 2000, has been under consultation since 2022 and its "
            "delay leaves regulatory ambiguity."
        ),
    ),
    (
        "gs1-history-01",
        (
            "The 1857 revolt fundamentally reshaped British colonial administration. "
            "Because of the scale of unrest, the Government of India Act 1858 transferred "
            "authority from the East India Company to the Crown.\n\n"
            "For instance, the Doctrine of Lapse was abandoned and 562 princely states "
            "received guarantees of continued autonomy. Additionally, the Indian Civil "
            "Service was formally opened to competitive examination in 1858.\n\n"
            "However, structural exclusion of Indians continued — by 1900, Indians held "
            "only 6% of ICS positions. Moreover, the revolt hardened racial policy, "
            "visible in the Ilbert Bill controversy of 1883."
        ),
    ),
    (
        "gs4-ethics-01",
        (
            "Public integrity in Indian bureaucracy is upheld through both institutional "
            "and normative mechanisms. The Central Vigilance Commission established in "
            "1964 is the apex integrity institution.\n\n"
            "For example, disciplinary action rates rose to 43% of CVC-recommended cases "
            "in 2022 up from 31% in 2015. Additionally, the Lokpal Act of 2013 extends "
            "oversight to the highest offices.\n\n"
            "However, only 24% of Indian civil servants participate in formal ethics "
            "training annually. Moreover, whistleblower protection under the 2014 Act "
            "remains weakly enforced because of unnotified rules even a decade later."
        ),
    ),
    (
        "gs2-health-01",
        (
            "Ayushman Bharat launched in 2018 constitutes the world's largest "
            "publicly-funded health assurance scheme. It covers 55 crore beneficiaries "
            "with a 5 lakh per family annual cover.\n\n"
            "For instance, by 2023 over 5 crore hospital admissions had been authorized "
            "under PMJAY. Additionally, 1.6 lakh Ayushman Arogya Mandirs deliver primary "
            "care.\n\n"
            "However, out-of-pocket expenditure remained 47% of total health spending in "
            "2021, well above the WHO-recommended 15% threshold. Moreover, empanelled "
            "hospital density is uneven — Kerala has 3.2 per lakh population while "
            "Jharkhand has 0.7."
        ),
    ),
]


def load_demo_answers() -> list[Answer]:
    return [Answer(id=aid, text=text) for aid, text in _DEMO_ANSWERS]


def load_answers_from_dir(directory: Path) -> list[Answer]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Answer directory not found: {directory}")
    files = sorted(directory.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No .txt files found in {directory}")
    answers: list[Answer] = []
    for f in files:
        try:
            # utf-8-sig also accepts a leading BOM, which would otherwise end up in the text.
            text = f.read_text(encoding="utf-8-sig").strip()
        except UnicodeDecodeError as exc:
            raise ValueError(f"Answer file '{f}' is not valid UTF-8: {exc}") from exc
        if not text:
            raise ValueError(f"Answer file '{f}' is empty.")
        answers.append(Answer(id=f.stem, text=text))
    return answers


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    seen: dict = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError("duplicate key")
        seen[key] = value
    return seen


def _required(obj: dict, field: str, line: int) -> object:
    if field not in obj:
        raise DatasetError(f"{DATASET_FILENAME} line {line}: missing required field '{field}'.")
    return obj[field]


def _label(value: object, line: int) -> str:
    """The id: a label checked against the pattern, never altered (not stripped either)."""
    if not isinstance(value, str):
        raise DatasetError(f"{DATASET_FILENAME} line {line}: field 'id' must be a string.")
    if not _ID_PATTERN.fullmatch(value):  # fullmatch: ``$`` would let a trailing newline through
        raise DatasetError(
            f"{DATASET_FILENAME} line {line}: field 'id' must be 1-64 characters from "
            "A-Z a-z 0-9 . _ - and start with a letter or digit."
        )
    return value


def _text(value: object, field: str, line: int) -> str:
    """Grading text, returned exactly as supplied. Empty or whitespace-only is rejected, and so
    is text that is not valid Unicode: a JSON escape such as ``"\\ud800"`` yields a lone
    surrogate code point that cannot be encoded as UTF-8 (a valid pair such as an emoji is fine)."""
    if not isinstance(value, str):
        raise DatasetError(f"{DATASET_FILENAME} line {line}: field '{field}' must be a string.")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise DatasetError(
            f"{DATASET_FILENAME} line {line}: field '{field}' contains an unpaired surrogate "
            "code point, which is not valid Unicode text."
        ) from None
    if not value.strip():
        raise DatasetError(f"{DATASET_FILENAME} line {line}: field '{field}' is empty.")
    return value


def load_dataset_from_dir(directory: Path) -> list[Answer]:
    """Load ``<directory>/items.jsonl`` (format in the module docstring), in file order."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {directory}")
    path = directory / DATASET_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"{DATASET_FILENAME} not found in {directory}")
    if path.stat().st_size > MAX_DATASET_BYTES:
        raise DatasetError(f"{DATASET_FILENAME} is larger than {MAX_DATASET_BYTES // (1024 * 1024)} MiB.")
    try:
        raw = path.read_text(encoding="utf-8-sig")  # also accepts a leading BOM
    except UnicodeDecodeError:
        raise DatasetError(f"{DATASET_FILENAME} is not valid UTF-8.") from None

    answers: list[Answer] = []
    id_line: dict[str, int] = {}
    first_missing: dict[str, int] = {}  # context field -> first line that lacks it
    first_present: dict[str, int] = {}  # context field -> first line that has it
    for number, line in enumerate(raw.split("\n"), start=1):  # not splitlines(): U+2028 may sit in a string
        if not line.strip():
            continue
        try:
            obj = json.loads(line, object_pairs_hook=_no_duplicate_keys)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{DATASET_FILENAME} line {number}: not valid JSON ({exc.msg}).") from None
        except ValueError:
            raise DatasetError(f"{DATASET_FILENAME} line {number}: a key appears twice in one object.") from None
        if not isinstance(obj, dict):
            raise DatasetError(f"{DATASET_FILENAME} line {number}: each line must be a JSON object.")
        unknown = sorted(set(obj) - set(_ALLOWED_FIELDS))
        if unknown:
            shown = ", ".join(repr(k)[:40] for k in unknown[:5])
            raise DatasetError(
                f"{DATASET_FILENAME} line {number}: unknown field(s) {shown}. "
                f"Allowed: {', '.join(_ALLOWED_FIELDS)}."
            )

        item_id = _label(_required(obj, "id", number), number)
        if item_id in id_line:
            raise DatasetError(
                f"{DATASET_FILENAME} line {number}: duplicate id (first used on line {id_line[item_id]})."
            )
        id_line[item_id] = number
        text = _text(_required(obj, "answer", number), "answer", number)

        context: dict[str, str | None] = {}
        for field in _CONTEXT_FIELDS:
            value = obj.get(field)
            context[field] = None if value is None else _text(value, field, number)
            (first_present if context[field] is not None else first_missing).setdefault(field, number)
        answers.append(Answer(id=item_id, text=text, **context))

    if not answers:
        raise DatasetError(f"{DATASET_FILENAME} contains no items.")
    for field in _CONTEXT_FIELDS:
        if field in first_present and field in first_missing:
            raise DatasetError(
                f"{DATASET_FILENAME}: field '{field}' is given on line {first_present[field]} but "
                f"missing on line {first_missing[field]}. Give it on every item or on none."
            )
    return answers
