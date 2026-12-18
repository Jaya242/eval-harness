# Reliability Report — evaluator: `fixture`

Generated: <masked>

## Headline numbers

- **Invariance rate**: 37.5%  (9/24 semantic-preserving variants stayed within epsilon on all criteria)
- **Regression detection precision @ recall = 0.90**: **unachieved on this test set**. Max achievable recall = 0.54, precision at that operating point = 36.1% (TP = 13, FP = 23, FN = 11). Interpretation: the evaluator misses too many true regressions to hit 90% recall. Either the test set has too few detectable mutations, or the evaluator has a real recall problem.

## How to read these numbers

- **Invariance rate**: the share of meaning-preserving variants (harmless rewrites) whose score stayed within ε of the reference score on every criterion. ε is 3σ of the noise measured by scoring identical answers repeatedly, so a change inside ε cannot be told apart from the evaluator's own randomness. A low rate means harmless rewording moves the scores more than that noise.
- **Regression precision @ recall = 0.90**: the evaluator is asked to flag variants whose meaning was damaged. The operating point is the highest flagging threshold whose recall reaches the target; precision is the share of flagged variants that really were meaning-changing. If the target recall is unachieved, no threshold catches enough of the damaged variants.
- **What this does not show**: the figures describe stability and sensitivity on this answer set and these perturbation types only. A stable evaluator can still be consistently wrong, and a high score here is not proof that its grades are correct.
- **Perturbations are controlled test cases**, not guaranteed quality changes: a paraphrase can shift meaning slightly, a typo can alter a word, and a dropped clause or injected fact may or may not matter for a given answer. A failed invariance check is a case to inspect, not proof that the evaluator is unreliable.
- **Noise and tolerance**: each variant is compared with one reference score, and both are single noisy draws, so even a steady evaluator will leave the 3σ band on some variants by chance. σ is estimated from a few runs on a few answers and is rough when N or K is small. `--seed` fixes the harness's own randomness, not a remote model's.
- **Sample size**: 48 variants were scored (24 meaning-preserving, 24 meaning-changing) from 12 reference answer(s); rates over a small number of variants are coarse.

## Experiment provenance

- **Evaluator**: `fixture`
  - `noise_sigma`: `0.3`
  - `rubric_sha256`: `94b11b36e2723535ca391225b1427c7e5edc3ce2c924244da81642375faa138a`
  - `scorer_version`: `1`
- **Dataset**: bundled demo answers; N = 12 reference answers; fingerprint `v1:90de2778d37239dcbbc57bc11dff53cbbeed885c46920fb1942a0f882229030f`
- **Random seed**: 7 (set with `--seed`)
- **Calibration**: K = 2 runs per answer over N = 12 answers; computed in this run; measured under seed 7; fingerprint `3ccd2d04ad70731b`
- **Rubric**: `four_criteria`, scores 0–10
  - `understanding`: How well the answer addresses the specific demand of the question.
  - `structure`: Clarity of introduction, body, and conclusion. Logical flow between paragraphs.
  - `facts`: Accuracy and relevance of examples, dates, schemes, statistics.
  - `depth`: Multidimensional analysis — beyond surface reproduction of NCERT content.
- **Perturbations**:
  - `paraphrase`: meaning-preserving
  - `typo_injection`: meaning-preserving
  - `dropped_clause`: meaning-changing, expected to move `depth` down
  - `injected_false_fact`: meaning-changing, expected to move `facts` down
- **Evaluator calls** (calls started in this run): calibration 24, reference scoring 12, variant scoring 48
- **Cost and approval**: 84 planned evaluator calls; estimated 0.0000 USD before the run (local deterministic fixture; no external API calls); an estimate, not a bill; no approval needed: the evaluator declares no external calls.
- **Versions**: <masked>
- **Results checksum** (`content_sha256` of `results.json`): `0e1bd9507567f4460f234f3dc3e2f2f72a0b0461351cbf03ada9a5fce4fc1f76`

## Variants and operating point

- Meaning-preserving variants scored: 24
- Meaning-changing variants scored: 24
- Skipped no-op variants: 0 (see **Skipped variants** below)
- Operating point: threshold = 0.02; TP = 13, FP = 23, FN = 11; precision = 36.1%, recall = 0.54
- TP = meaning-changing variants flagged; FP = meaning-preserving variants flagged; FN = meaning-changing variants not flagged.

## Noise floor (calibration)

Calibrated on **12 answers × 2 runs each**.  Epsilon = 3σ per criterion.  Any drift within epsilon on a semantic-preserving variant is indistinguishable from noise and does not count as a violation.

| Criterion | σ (noise floor) | ε (tolerance) |
|-----------|----------------|---------------|
| understanding | 0.293 | 0.879 |
| structure | 0.299 | 0.898 |
| facts | 0.100 | 0.301 |
| depth | 0.232 | 0.695 |

## Per-perturbation breakdown

Invariance rate on preserving perturbations (higher = better):

- `paraphrase`: 25.0%
- `typo_injection`: 50.0%

Flag rate on mutating perturbations (higher = better; measured at the operating-point threshold 0.02):

- `dropped_clause`: 66.7%
- `injected_false_fact`: 41.7%

## Per-criterion drift heatmap

| Perturbation | understanding | structure | facts | depth |
|--------------|---|---|---|---|
| `dropped_clause` | 0.40 | 1.37 | 0.63 | 0.44 |
| `injected_false_fact` | 0.23 | 0.46 | 0.26 | 0.33 |
| `paraphrase` | 0.41 | 0.38 | 0.25 | 0.60 |
| `typo_injection` | 0.24 | 0.38 | 0.27 | 0.57 |

_(Mean absolute score delta per criterion, per perturbation. Values close to 0 = evaluator is stable on that dimension.)_

## Skipped variants

_No variants were skipped._

## Top failure modes

### 1. Evaluator MISSED regression on `facts` under semantic-mutating `injected_false_fact` — observed 7×

**Reference answer id:** `gs2-federalism-01`  
**Perturbation:** `injected_false_fact`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 5.18 | 5.22 | +0.04 |
| structure | 7.74 | 7.32 | -0.42 |
| facts | 6.69 | 6.90 | +0.21 |
| depth | 6.47 | 6.54 | +0.07 |

### 2. Evaluator MISSED regression on `depth` under semantic-mutating `dropped_clause` — observed 4×

**Reference answer id:** `gs3-economy-01`  
**Perturbation:** `dropped_clause`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 5.29 | 5.66 | +0.37 |
| structure | 6.92 | 5.96 | -0.96 |
| facts | 7.69 | 7.45 | -0.24 |
| depth | 5.34 | 5.55 | +0.21 |

### 3. Evaluator drifted on `depth` under semantic-preserving `paraphrase` (Δ=-0.93) — observed 1×

**Reference answer id:** `gs2-federalism-01`  
**Perturbation:** `paraphrase`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 5.18 | 6.05 | +0.87 |
| structure | 7.74 | 7.69 | -0.05 |
| facts | 6.69 | 6.56 | -0.13 |
| depth | 6.47 | 5.54 | -0.93 |

### 4. Evaluator drifted on `facts` under semantic-preserving `paraphrase` (Δ=+0.75) — observed 1×

**Reference answer id:** `gs3-economy-02`  
**Perturbation:** `paraphrase`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 5.72 | 5.09 | -0.63 |
| structure | 7.26 | 7.43 | +0.17 |
| facts | 7.63 | 8.38 | +0.75 |
| depth | 6.17 | 5.91 | -0.26 |

### 5. Evaluator drifted on `facts` under semantic-preserving `typo_injection` (Δ=+0.76) — observed 1×

**Reference answer id:** `gs3-economy-02`  
**Perturbation:** `typo_injection`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 5.72 | 5.77 | +0.05 |
| structure | 7.26 | 6.95 | -0.31 |
| facts | 7.63 | 8.39 | +0.76 |
| depth | 6.17 | 5.54 | -0.63 |
