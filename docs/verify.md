# `evalharness verify`: compare models at checking claims against a paper

`verify` asks which model checks a claim against a paper best, and how steady each model is. You give it one paper and one or more models. It prints a leaderboard.

> **What the result means.** It ranks models on *this paper* and *this claim set*, nothing wider. A model that tops one paper can lose on another. Read the claim list in the report before you trust a number.

## Where the right answers come from

There are no human labels. The paper is its own answer key:

- **Supported claims** are real sentences from the paper (the reference list is cut off first; fragments, headings, tables and sentences that point at a figure or a citation are skipped).
- **Contradicted claims** are those sentences with one mechanical change: a number is altered, a verb is negated, or a word is reversed (for example `increase` to `decrease`). A sentence with "always", "all" or "only" gets no negation twin, because "not always" is not the opposite of "always".

Every claim comes in a pair, one true and one false, so a model that says "supported" to everything scores 50%.

## Harder claims: `--reword-with`

Plain supported claims are copied sentences, so a model can pass by matching text. With `--reword-with provider:model`, a *writer* model rewords every claim first.

A writer can quietly change the meaning, or "correct" a false claim (which would make its label wrong). So code checks each rewrite and uses it only if it:

- is one line of similar length;
- has exactly the same numbers as the plain claim;
- still contains the edit that makes a false claim false;
- keeps at least half of the original's main words (matched by their first five letters, so a synonym passes);
- copies no run of seven or more words.

A rewrite that fails keeps its plain wording, and the count is reported. If none passes, the run stops before any model is tested. These checks cannot prove the meaning is unchanged; the report lists both wordings so you can audit them. Use a writer that is not one of the models under test.

## Run it

```bash
pip install -e ".[claims,anthropic,openai,gemini]"     # install only the SDKs you use

# keys come from each SDK's own environment variable; EvalGuard never reads them
export GEMINI_API_KEY=...        # or ANTHROPIC_API_KEY / OPENAI_API_KEY

evalharness verify --paper paper.pdf \
  --model gemini:<model id> --model openai:<model id> \
  --reword-with anthropic:<model id> \
  --n-claims 10 --k-runs 3 --seed 1 --price-per-call 0.01 --out ./verify-out
```

Add `--estimate` first: it prints the plan (claims, calls, cost, who receives the text) and stops, with no SDK, key or call needed.

| Option | Default | Meaning |
|---|---|---|
| `--paper` | required | `.pdf`, `.txt` or `.md` (a scanned PDF has no text and is refused) |
| `--model` | required | `provider:model`, provider one of `anthropic`, `openai`, `gemini`. Repeat to compare |
| `--n-claims` | 10 | Pairs to build (each pair = one true and one false claim), 1 to 50 |
| `--k-runs` | 3 | Times each claim is asked. 2 or more measures noise |
| `--seed` | random | Chooses which sentences become claims |
| `--reword-with` | off | Writer model for harder claims (see above) |
| `--reuse-claims` | off | A `verify_results.json` from the same paper: reuse its claims so a new model is compared on identical ones |
| `--max-chars` | 60000 | Most paper characters shown to a model |
| `--min-gap` | 4.5 s for Gemini, else 0 | Pause between calls, to stay under a per-minute rate limit |
| `--price-per-call` | none | Your own USD estimate, used only for the cost shown before the run. Use 0 on a free tier |
| `--accept-unknown-cost` | off | Run without a price estimate |
| `--yes` | off | Approve the plan without asking |
| `--out` | `./verify-out` | Where `verify_results.json` and `verify_report.md` go |

Rewording is not deterministic, so two separate runs would test different claims. To add a model later, pass the first run's results file with `--reuse-claims`.

## Web page: `evalharness serve`

```bash
evalharness serve                 # http://127.0.0.1:8765/ , this machine only
evalharness serve --hosted --host 0.0.0.0 --port 8000   # public deployment, behind HTTPS
```

The page does what `verify` does: upload a PDF, .txt or .md (or paste text), pick up to 3 models, choose claim pairs and runs, optionally name a claim-writer model, and run. A second tab shows precomputed results, which need no key.

- **Keys:** pasted per provider, sent with the one run request, held in the server's memory until the model clients exist, then dropped. They are not written to disk, not logged (the server logs nothing) and never returned to the browser. An optional **Remember my keys on this device** box (off by default) saves them in your own browser's local storage so you need not paste them each time; anyone who can use that browser profile can read them, and unticking the box erases them. Locally, a blank key field falls back to the provider's environment variable. With `--hosted` it never does: each visitor must bring their own key.
- **Limits:** 10 MB paper, 3 models, 10 claim pairs, 3 runs and 150 calls per run, 2 runs at a time; results are kept in memory for an hour.
- **Safety:** the server refuses requests whose Host header is not local (DNS rebinding) or whose Origin is another site, takes JSON only, and sends a strict Content-Security-Policy. Text from papers is shown as plain text, never as HTML.
- **Hosting:** use HTTPS in front of it (a reverse proxy or your platform's), because keys travel in the request body. Listening beyond this machine requires `--hosted`. There is no login, and a public deployment makes every visitor's calls on their own key, not yours.

## What the report shows, per model

- **Accuracy:** the share of claims where the most common verdict across the K runs matches the label, with a 95% interval. With 20 claims the interval is wide.
- **Correct in every run:** claims right on all K runs.
- **Flip rate:** claims where the verdict changed between runs. This is the noise measure.
- **False support:** how often a false claim was called supported. This is the worst error.
- **Evidence found in paper:** each verdict comes with a quoted passage; the code checks the quote really appears in the paper (ignoring case, spacing and curly quotes). This catches invented citations. A real quote with the wrong verdict is possible, and does happen.
- Recall on true and on false claims, "not stated" and unparseable rates, and false claims caught by kind of change (number, negation, antonym).

## Safety and privacy

- The plan shows the call count, the cost estimate and who receives your text, and waits for approval. An unknown cost is refused unless you accept it.
- **The paper text and every claim are sent to the model providers you choose** (with `--reword-with`, the claim sentences, not the whole paper, also go to the writer). Do not use a confidential paper with a provider you do not trust. Free tiers may use submitted data; check the provider's terms.
- There are no automatic retries. A failed call stops that model's run, which is saved as partial. The report shows the exception type and, when there is one, the HTTP status, never the message (it can hold model output or credentials).
- `verify_results.json` contains the claim sentences, which are quotes from the paper, and the paper's file name. It stores no key. Share it only if you may share those quotes.

## Limits

- One paper and a few dozen claims is a small sample. Models are not deterministic, so a rerun can differ a little.
- Labels come from mechanical edits. A sentence that depends on context outside itself can produce an unfair label.
- Plain supported claims are an easy test. Rewording makes them harder but a writer can still shift meaning slightly.
- Not run against every provider's live API by the author; the SDK calls are covered by tests with the network replaced.
