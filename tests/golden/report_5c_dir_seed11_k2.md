# Reliability Report — evaluator: `fixture`

Generated: <masked>

## Headline numbers

- **Invariance rate**: 50.0%  (3/6 semantic-preserving variants stayed within epsilon on all criteria)
- **Regression detection precision @ recall = 0.90**: 37.5%  (achieved recall = 1.00, threshold = 0.57; TP = 3, FP = 5, FN = 0)

## How to read these numbers

- **Invariance rate**: the share of meaning-preserving variants (harmless rewrites) whose score stayed within ε of the reference score on every criterion. ε is 3σ of the noise measured by scoring identical answers repeatedly, so a change inside ε cannot be told apart from the evaluator's own randomness. A low rate means harmless rewording moves the scores more than that noise.
- **Regression precision @ recall = 0.90**: the evaluator is asked to flag variants whose meaning was damaged. The operating point is the highest flagging threshold whose recall reaches the target; precision is the share of flagged variants that really were meaning-changing. If the target recall is unachieved, no threshold catches enough of the damaged variants.
- **What this does not show**: the figures describe stability and sensitivity on this answer set and these perturbation types only. A stable evaluator can still be consistently wrong, and a high score here is not proof that its grades are correct.
- **Perturbations are controlled test cases**, not guaranteed quality changes: a paraphrase can shift meaning slightly, a typo can alter a word, and a dropped clause or injected fact may or may not matter for a given answer. A failed invariance check is a case to inspect, not proof that the evaluator is unreliable.
- **Noise and tolerance**: each variant is compared with one reference score, and both are single noisy draws, so even a steady evaluator will leave the 3σ band on some variants by chance. σ is estimated from a few runs on a few answers and is rough when N or K is small. `--seed` fixes the harness's own randomness, not a remote model's.
- **Sample size**: 9 variants were scored (6 meaning-preserving, 3 meaning-changing) from 3 reference answer(s); rates over a small number of variants are coarse.

## Experiment provenance

- **Evaluator**: `fixture`
  - `noise_sigma`: `0.3`
  - `rubric_sha256`: `94b11b36e2723535ca391225b1427c7e5edc3ce2c924244da81642375faa138a`
  - `scorer_version`: `1`
- **Dataset**: answers directory (path not recorded); N = 3 reference answers; fingerprint `v1:0f783ca633e5dc94f2dfc291cfa6e06cacbcdc5c07a95ee925c1381f5c7712e9`
- **Random seed**: 11 (set with `--seed`)
- **Calibration**: K = 2 runs per answer over N = 3 answers; computed in this run; measured under seed 11; fingerprint `25fae62dfc151a5f`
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
- **Evaluator calls** (calls started in this run): calibration 6, reference scoring 3, variant scoring 9
- **Cost and approval**: 18 planned evaluator calls; estimated 0.0000 USD before the run (local deterministic fixture; no external API calls); an estimate, not a bill; no approval needed: the evaluator declares no external calls.
- **Versions**: <masked>
- **Results checksum** (`content_sha256` of `results.json`): `97b225bbb1a944c9233e004270eebe39c6d4f10060795db878060b733e12fd42`

## Variants and operating point

- Meaning-preserving variants scored: 6
- Meaning-changing variants scored: 3
- Skipped no-op variants: 3 (see **Skipped variants** below)
- Operating point: threshold = 0.57; TP = 3, FP = 5, FN = 0; precision = 37.5%, recall = 1.00
- TP = meaning-changing variants flagged; FP = meaning-preserving variants flagged; FN = meaning-changing variants not flagged.

## Noise floor (calibration)

Calibrated on **3 answers × 2 runs each**.  Epsilon = 3σ per criterion.  Any drift within epsilon on a semantic-preserving variant is indistinguishable from noise and does not count as a violation.

| Criterion | σ (noise floor) | ε (tolerance) |
|-----------|----------------|---------------|
| understanding | 0.450 | 1.351 |
| structure | 0.377 | 1.131 |
| facts | 0.207 | 0.622 |
| depth | 0.250 | 0.750 |

## Per-perturbation breakdown

Invariance rate on preserving perturbations (higher = better):

- `paraphrase`: 66.7%
- `typo_injection`: 33.3%

Flag rate on mutating perturbations (higher = better; measured at the operating-point threshold 0.57):

- `dropped_clause`: 100.0%

## Per-criterion drift heatmap

| Perturbation | understanding | structure | facts | depth |
|--------------|---|---|---|---|
| `dropped_clause` | 0.19 | 0.22 | 0.31 | 0.91 |
| `paraphrase` | 0.42 | 0.41 | 0.33 | 0.70 |
| `typo_injection` | 0.24 | 0.27 | 0.32 | 0.57 |

_(Mean absolute score delta per criterion, per perturbation. Values close to 0 = evaluator is stable on that dimension.)_

## Skipped variants

These variants left the answer text unchanged, so they were not scored and are excluded from every metric above.

| Perturbation | Reason | Count |
|--------------|--------|-------|
| `injected_false_fact` | identity_fallback: no_numeric_fact_found | 3 |

## Top failure modes

### 1. Evaluator drifted on `facts` under semantic-preserving `typo_injection` (Δ=-0.77) — observed 1×

**Reference answer id:** `alpha`  
**Perturbation:** `typo_injection`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 2.90 | 3.39 | +0.49 |
| structure | 4.99 | 4.83 | -0.16 |
| facts | 4.68 | 3.91 | -0.77 |
| depth | 5.01 | 5.23 | +0.22 |

### 2. Evaluator drifted on `depth` under semantic-preserving `paraphrase` (Δ=-0.91) — observed 1×

**Reference answer id:** `beta`  
**Perturbation:** `paraphrase`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 2.77 | 2.94 | +0.17 |
| structure | 4.69 | 4.76 | +0.07 |
| facts | 3.75 | 3.47 | -0.28 |
| depth | 6.70 | 5.79 | -0.91 |

### 3. Evaluator drifted on `depth` under semantic-preserving `typo_injection` (Δ=-0.81) — observed 1×

**Reference answer id:** `beta`  
**Perturbation:** `typo_injection`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 2.77 | 2.79 | +0.02 |
| structure | 4.69 | 5.33 | +0.64 |
| facts | 3.75 | 3.94 | +0.19 |
| depth | 6.70 | 5.89 | -0.81 |
