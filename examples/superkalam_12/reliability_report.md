# Reliability Report — evaluator: `fixture`

Generated: 2026-07-06T20:19:23+00:00

## Headline numbers

- **Invariance rate**: 83.3%  (20/24 semantic-preserving variants stayed within epsilon on all criteria)
- **Regression detection precision @ recall = 0.90**: 48.9%  (achieved recall = 0.92, threshold = 0.00)

## Noise floor (calibration)

Calibrated on **12 answers × 5 runs each**.  Epsilon = 3σ per criterion.  Any drift within epsilon on a semantic-preserving variant is indistinguishable from noise and does not count as a violation.

| Criterion | σ (noise floor) | ε (tolerance) |
|-----------|----------------|---------------|
| understanding | 0.282 | 0.846 |
| structure | 0.235 | 0.706 |
| facts | 0.303 | 0.908 |
| depth | 0.308 | 0.924 |

## Per-perturbation breakdown

Invariance rate on preserving perturbations (higher = better):

- `paraphrase`: 75.0%
- `typo_injection`: 91.7%

Flag rate on mutating perturbations (higher = better; measured at the operating-point threshold 0.00):

- `dropped_clause`: 100.0%
- `injected_false_fact`: 100.0%

## Per-criterion drift heatmap

| Perturbation | understanding | structure | facts | depth |
|--------------|---|---|---|---|
| `dropped_clause` | 0.22 | 1.42 | 0.72 | 0.44 |
| `injected_false_fact` | 0.29 | 0.46 | 0.35 | 0.26 |
| `paraphrase` | 0.27 | 0.34 | 0.32 | 0.48 |
| `typo_injection` | 0.25 | 0.23 | 0.38 | 0.38 |

_(Mean absolute score delta per criterion, per perturbation. Values close to 0 = evaluator is stable on that dimension.)_

## Top failure modes

### 1. Evaluator drifted on `depth` under semantic-preserving `paraphrase` (Δ=-1.18) — observed 1×

**Reference answer id:** `gs2-federalism-02`  
**Perturbation:** `paraphrase`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 5.34 | 5.37 | +0.03 |
| structure | 7.44 | 7.55 | +0.11 |
| facts | 8.00 | 7.99 | -0.01 |
| depth | 6.03 | 4.85 | -1.18 |

### 2. Evaluator drifted on `depth` under semantic-preserving `paraphrase` (Δ=-1.28) — observed 1×

**Reference answer id:** `gs3-economy-01`  
**Perturbation:** `paraphrase`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 5.42 | 6.19 | +0.77 |
| structure | 6.99 | 7.55 | +0.56 |
| facts | 6.87 | 7.48 | +0.61 |
| depth | 6.11 | 4.83 | -1.28 |

### 3. Evaluator drifted on `facts` under semantic-preserving `typo_injection` (Δ=+1.24) — observed 1×

**Reference answer id:** `gs3-economy-01`  
**Perturbation:** `typo_injection`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 5.42 | 5.49 | +0.07 |
| structure | 6.99 | 7.43 | +0.44 |
| facts | 6.87 | 8.11 | +1.24 |
| depth | 6.11 | 5.68 | -0.43 |

### 4. Evaluator drifted on `structure` under semantic-preserving `paraphrase` (Δ=+0.76) — observed 1×

**Reference answer id:** `gs3-security-01`  
**Perturbation:** `paraphrase`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 5.27 | 5.47 | +0.20 |
| structure | 6.88 | 7.64 | +0.76 |
| facts | 8.98 | 8.72 | -0.26 |
| depth | 5.95 | 5.38 | -0.57 |
