"""The four-criterion rubric the harness scores against: understanding, structure, facts, depth.

To change the criteria, extend ALL_CRITERIA in types.py and add a description here.
The descriptions are hashed into the fixture evaluator's identity (and into every
results file), so editing their text makes saved calibrations incompatible.
"""
from __future__ import annotations

from evalharness.types import ALL_CRITERIA, CriterionKey

FOUR_CRITERIA_RUBRIC: dict[CriterionKey, str] = {
    "understanding": "How well the answer addresses the specific demand of the question.",
    "structure": "Clarity of introduction, body, and conclusion. Logical flow between paragraphs.",
    "facts": "Accuracy and relevance of examples, dates, schemes, statistics.",
    "depth": "Multidimensional analysis — beyond surface reproduction of NCERT content.",
}

# Sanity check: rubric must cover exactly ALL_CRITERIA.
assert set(FOUR_CRITERIA_RUBRIC) == set(ALL_CRITERIA), (
    "Rubric definition drifted from ALL_CRITERIA in types.py"
)
