# Connect your own evaluator

EvalGuard tests **your** grader. You write a small Python class; EvalGuard loads it by name,
calls it, and measures it. You never edit EvalGuard's source, and you choose the LLM
provider (or none).

> **Security: your evaluator runs in EvalGuard's own Python process.** Loading
> `--evaluator my_module:MyClass` imports your module and runs its code with your permissions,
> your environment variables (including API keys) and your network. It is **not sandboxed**
> and EvalGuard cannot make untrusted code safe. Only load code you wrote or have read. The
> input boundary below keeps harness *labels* away from your evaluator; it does not stop
> code in the same process from inspecting that process.

## The interface

```python
from evalharness.types import CostEstimate, EvalInput, EvalResult

class MyEvaluator:
    name = "my-evaluator"                      # required: a short label (letters, digits . _ + - space)

    # optional ------------------------------------------------------------------------
    identity = {"model": "my-model-id", "prompt_version": "3"}   # what a saved calibration depends on
    seedable = False                           # True only if __init__(self, seed=None) makes scores repeatable
    makes_external_calls = True                # default. False = never touches a network/paid service
    def estimate_cost(self, n_calls: int) -> CostEstimate | None: ...

    def evaluate(self, item: EvalInput) -> EvalResult:         # required
        ...
```

- `__init__` takes **no arguments** (or only `seed=` when `seedable = True`). Read credentials
  from environment variables inside it, never from arguments or files in the dataset.
- **`name`** and **`identity`** are provenance. They are printed in reports and saved in
  `results.json` and the calibration file, so they must be short labels: no URLs, paths or
  anything that looks like a credential (EvalGuard rejects those). Put the model id, a prompt
  version or hash and settings in `identity`; when any of them changes, a saved calibration
  stops matching and EvalGuard asks you to recalibrate.
- **Version:** use an `identity` entry such as `"version": "2"` or `"prompt_version": "2"`.

### `EvalInput` (everything your evaluator receives)

| Attribute | Meaning |
|---|---|
| `item.answer` | the text to grade |
| `item.question` | the question, or `None` if the dataset has none |
| `item.reference_answer` | the reference answer, or `None` |
| `item.id` | an **opaque one-use id** (`item-000007`). Copy it into your result; `item.result(...)` does this for you |

It is frozen and has no other fields. It does **not** contain: the perturbation's name or
description, whether this is an original or a variant, expected outcomes, the dataset id,
calibration data, run settings or any harness metadata. Originals, calibration repeats and
variants all arrive the same way. The question and reference are the dataset's own and are
never altered.

### `EvalResult` (what you return)

Scores for exactly four criteria, each a finite number from 0 to 10:
`understanding`, `structure`, `facts`, `depth`. The easy way:

```python
return item.result({"understanding": 7.5, "structure": 6.0, "facts": 8.0, "depth": 5.5},
                   rationale="optional text")
```

Anything else (wrong type, a missing or extra criterion, NaN, out of range, a foreign
`answer_id`) **stops the run** with an error that names the stage and answer but not the
output. EvalGuard never turns a bad output into a score. If your evaluator raises, the run
also stops (a partial `results.json` with `status: "failed"` is written, no reports).

## Run it

Put `my_evaluator.py` in the directory you run from (the current directory is on the import path):

```bash
evalharness run --dataset ./dataset --evaluator my_evaluator:MyEvaluator --seed 1 --k-runs 5
```

`--evaluator module:ClassName` also works for an installed package (`mypkg.graders:Judge`).
Errors you may see: module not found (run from the right directory), class missing, "no
evaluate method", an invalid `name`/`identity`, or "constructing ... raised TypeError" (the
constructor needs arguments). Messages show exception *types* only because import and
constructor messages can contain secrets.

## Cost and approval

Anything that does not declare `makes_external_calls = False` is treated as billable.
Before a single call, EvalGuard prints the plan:

```
Run plan
  Evaluator calls: 84 (calibration 60, reference scoring 12, variant scoring 12) ...
  Estimated cost: 0.8400 USD — 84 calls x 0.01 USD per call (your EVALGUARD_PRICE_PER_CALL_USD)
Make up to 84 evaluator calls? [y/N]:
```

- The count is exact for the run as planned: calibration (N answers x K runs, or 0 if a
  compatible calibration file is reused), N reference scorings, and every variant that will
  actually be scored (variants identical to their original are skipped and not counted).
- **The price comes only from you.** Implement `estimate_cost(n_calls)` returning a
  `CostEstimate(amount, currency, basis)`; `basis` states your assumptions and is shown and
  recorded. If you provide none the cost is **unknown**, and a billable evaluator with an
  unknown cost is **refused** (exit 1, zero calls) unless you also pass
  `--accept-unknown-cost`. A typed "y" or `--yes` alone does not accept an unknown cost; the
  override is a separate, explicit flag, still needs the usual confirmation, and is recorded in
  `results.json` and the reports. An evaluator that declares `makes_external_calls = False`
  is recorded as zero external cost and needs neither.
- Declining, or giving no input, makes **zero** calls. `--yes` approves a *known* cost
  non-interactively (recorded as such). `--estimate` prints the plan (including an unknown
  cost) and stops, and never needs the override. The `calibrate` command is gated the same way.
- **No retries.** EvalGuard never repeats a failed call. If you add retries inside your
  evaluator they are extra billable calls that EvalGuard cannot count: either keep them to
  zero (`max_retries=0` in most SDKs, as the shipped example does) or include them in `estimate_cost`.
- **Timeouts belong to your adapter** (an SDK/client timeout). EvalGuard does not run your
  code in a worker thread because that would leave a paid call running after a "timeout".

## Credentials

Set them as environment variables in your shell (`export ANTHROPIC_API_KEY=...`); the SDK
reads them. Never paste a key into the dataset, a command line, a config committed to git,
or a chat. EvalGuard never reads, prints, logs or stores them, and reports/results contain
none (tests check this). Because your code runs in-process, *your* code can read them, so
keep your evaluator simple and reviewed.

## Reproducibility

`--seed` fixes EvalGuard's own randomness (perturbations) and is passed to your class only if
it sets `seedable = True`. A remote LLM is generally **not** deterministic even at
temperature 0, so repeated runs against a hosted model will differ. That is what the
noise-floor measurement is for.

## Examples

- `examples/byo_evaluator/local_demo_evaluator.py`: runnable, free, **a local demonstration
  fixture, not an LLM**.
- `examples/byo_evaluator/llm_evaluator_anthropic.py`: a real LLM judge using the Anthropic
  SDK. Provider-specific only because an SDK has to be chosen for working code; swap
  `_call_model` for another provider. Its parsing, prompt and cost logic are unit-tested with
  the network call replaced; **it has not been run against the live API** by the author.
