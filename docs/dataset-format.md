# Dataset format

`--dataset DIR` reads **`DIR/items.jsonl`**: UTF-8, one JSON object per line.

```json
{"id":"item-001","question":"What is photosynthesis?","answer":"Photosynthesis is the process by which plants convert light energy into chemical energy.","reference_answer":"Plants use light, water and carbon dioxide to produce sugars and oxygen."}
{"id":"item-002","question":"What is evaporation?","answer":"Evaporation is the conversion of a liquid into vapour.","reference_answer":"Evaporation is the change of a liquid into gas at its surface."}
```

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | A label for the item: 1-64 characters, letters, digits, `.`, `_`, `-`, starting with a letter or digit. EvalGuard uses it for bookkeeping and reports. **It is never shown to your evaluator.** |
| `answer` | yes | The AI-generated answer to grade. |
| `question` | no | The question the answer responds to. |
| `reference_answer` | no | A reference answer, if you have one. |

## Rules (all enforced, with a line number and field name in the error)

- Text is preserved **exactly**: no trimming, no normalisation. Whitespace-only text is rejected.
- Malformed JSON, non-object lines, unknown fields, wrong types, `null` for a required field,
  duplicate JSON keys, duplicate ids, unsafe ids and invalid Unicode (lone surrogates) are errors.
- `question` and `reference_answer` are each **all-or-none**: if one item has the field, every
  item must (`null` counts as absent). This keeps the grading context uniform across the dataset.
- The file may be at most 32 MiB. Blank lines are skipped. A file with no items is an error.
- Error messages never include your answer text.

## What the evaluator sees

For every call, original or perturbed, your evaluator receives an
[`EvalInput`](custom-evaluator.md): the answer text, plus `question` and `reference_answer`
when your dataset has them. The question and reference answer are **copied unchanged** onto
every perturbed variant; only the answer text is perturbed.

## Fingerprints and calibration reuse

EvalGuard fingerprints the dataset (`v2:` when it has context fields, otherwise `v1:`) and a
saved calibration is reused only if the fingerprint matches. Editing any answer, question or
reference answer, even one space, invalidates it.

## Legacy `.txt` datasets

`--answers DIR` still reads a directory of `.txt` files (one answer per file, the file stem is
the id, surrounding whitespace is trimmed). They carry no question or reference answer. Their
fingerprint format is unchanged. `--dataset`, `--answers` and `--demo` are mutually exclusive.
