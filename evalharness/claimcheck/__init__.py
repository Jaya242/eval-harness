"""Claim verification: which model best checks a claim against a paper, and how steady is it?

The paper is its own answer key. Real sentences from it are true by construction; a false twin
is made by changing a number, flipping a negation or reversing a word such as "increase". Each
model is asked, K times per claim, whether the paper supports the claim, and must quote the
passage that justifies its answer. The quote is checked against the paper by code.

What this measures is how well a model checks short, self-contained claims against *this*
paper and how steady it is on repeats. It is not a measure of a model's general accuracy.
"""
