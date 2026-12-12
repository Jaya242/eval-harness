"""Fixture and answer-set loaders.

Two paths:
  - load_demo_answers(): returns the 12 bundled UPSC-style answers used for demo mode.
  - load_answers_from_dir(path): loads every .txt file in a directory as one answer,
    using the filename stem as the answer id. Used for --answers=<dir>.
"""
from __future__ import annotations

from pathlib import Path

from evalharness.types import Answer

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
