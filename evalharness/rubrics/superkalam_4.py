"""The 4-criterion rubric that mirrors SuperKalam's public Mains-evaluation surface.

Verify against superkalam.com/upsc-mains-evaluation before pointing the harness at
their live evaluator — if they rename or add a criterion, extend ALL_CRITERIA in
types.py and add a description here.
"""
from __future__ import annotations

from evalharness.types import ALL_CRITERIA, CriterionKey

SUPERKALAM_4CRIT: dict[CriterionKey, str] = {
    "understanding": "How well the answer addresses the specific demand of the question.",
    "structure": "Clarity of introduction, body, and conclusion. Logical flow between paragraphs.",
    "facts": "Accuracy and relevance of examples, dates, schemes, statistics.",
    "depth": "Multidimensional analysis — beyond surface reproduction of NCERT content.",
}

# Sanity check: rubric must cover exactly ALL_CRITERIA.
assert set(SUPERKALAM_4CRIT) == set(ALL_CRITERIA), (
    "Rubric definition drifted from ALL_CRITERIA in types.py"
)
