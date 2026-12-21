# E6 — Pre-registered predictions and failure conditions for the final cases

Status: FROZEN 2026-12-18 (recorded in `results/frozen_settings.json`). Written before any file in
`data/final` has been opened.
Numerical predictions: `results/e6_predictions.csv` (`python -m src.e6_predictions`), computed from the
README's final parameters (r, s) = (0.04, 1.4) and (0.01, 2.8) only.
Tolerances are calibrated on development simulations at the bracketing separations
(s ∈ {1.2, 1.6} for 1.4; s ∈ {2.4, 3.0} for 2.8), with slack for the final files' n = 5,000.

Notation: a *cell* is (seed, schedule, N) for one sampler and one final case: 3 seeds × 4 schedules
(uniform, quadratic, logvar, prob_a0.75) × N ∈ {4, 8, 16, 32} = 48 cells. "Measured" is the paired
error against the RK4 anchor from the same terminal points (E4 anchor: classical RK4 on the quadratic grid,
512 steps = 2,048 score evaluations); SE is its paired standard error. Development calibration used the E3
anchor (RK4, log grid, 256 steps); both anchors are converged (0 flips against 2x finer RK4 on every case).

## Claim under test

Rare-region error at equal score-evaluation cost comes from how the solver moves probability mass across
the rare-region boundary: Euler under-contracts each component (width inflation, a lower bound on its
error), and DDIM / DPM-Solver++ errors are set by their final jump to the posterior mean. The frozen
probability-based grid (α = 0.75) is never worse than the log-variance grid at equal cost.

## Predictions

**P1. Euler over-represents the rare region (both cases).**
Pass: no cell has measured < 0 with z < −2.
Contradicts the claim if it fails: a sign reversal would rule out width inflation as Euler's mechanism.

**P2. The width prediction is accurate for Euler at (0.04, 1.4), and it is a lower bound.**
Pass: measured − pred_width ∈ [−0.010, +0.035] in at least 46 of 48 cells.
(Development: residual q01 = −0.009, q99 = +0.026; 93% positive.)

**P3. Failure boundary: at (0.01, 2.8) the width prediction is NOT adequate for Euler.**
Pass: measured > pred_width + 2·SE in at least half of the cells with N ≤ 16.
(pred_width is about 0 for every grid except uniform; development residual at s ≈ 2.8 is positive in
100% of cells, q05 = +0.003.) This is the stated limitation of the mechanism. If the width model turns
out to be adequate here, the limitation statement is wrong and must be reported as such.

**P4. The last-jump prediction explains DDIM and DPM-Solver++ (both cases).**
Pass: |measured − pred_last| ≤ 0.020 at (0.04, 1.4) and ≤ 0.010 at (0.01, 2.8), in at least 46 of 48
cells per sampler. (Development: max |residual| 0.026 / 0.009 at s ≈ 1.4, 0.0075 / 0.0047 at s ≈ 2.8.)

**P5. A condition where fast sampling is safe: DDIM and DPM-Solver++ at (0.01, 2.8).**
For quadratic, logvar and prob_a0.75 at N ≥ 8 (pred_last ≤ 1e-4 in absolute value), |measured| ≤ 0.002
(≤ 10 net flips of 5,000) in every cell. Uniform is excluded because its predicted error is not negligible
(−0.0024 at N = 8).

**P6. Allocation at equal cost (frozen α = 0.75 vs logvar).**
Primary statistic as frozen in E4: |Δ_α(0)| − |Δ_logvar(0)| against the exact P(0), pooled over 3 seeds and
N ∈ {4, …, 32}, with a 95% bootstrap CI over terminal indices.
- **P6a (core claim), all samplers, both cases:** not worse. The CI lower bound is ≤ 0. This contradicts
  the claim if it fails.
- **P6b, Euler at (0.04, 1.4):** improvement, with the CI upper bound < 0. This comes from development
  evidence (gains at s = 0.8 and 2.0). The width model predicts no gain (+0.0013 at N = 4), so this is a
  genuine test of whether the gain comes from step placement beyond v_eff (E3 band ablation). If P6b
  fails, the development gain does not transfer, and the report says so.
- **P6c, (0.01, 2.8), all samplers:** no detectable difference (CI includes 0). The predicted errors
  of the two grids differ by less than 1e-4. This is the predicted no-gain region.

**P7. Overall quality is not traded away (thresholds from E5 development results).**
Measures (E5, `src/quality.py`): energy distance and MMD (h = 0.35) to the first 20,000 reference points.
The *excess* is the distance minus the mean distance of 20 exact samples of the same size.
Development result: pooled over samplers, α = 0.75 vs logvar changes the mean excess by +1.3% (energy) and
+2.2% (MMD), with 95% CIs containing 0. Euler alone: +8.5% (energy), with the CI excluding 0. DDIM: −8.4%.
DPM-Solver++: −5.2%. Both differences are non-significant.
- **P7a (core), both cases:** pooled over samplers, seeds and N ∈ {4, …, 32}, α = 0.75's mean excess is at
  most 10% above logvar's, for energy and for MMD. If this fails, it contradicts the claim that the rare-region
  gain does not cost overall quality.
- **P7b (expected cost), Euler at (0.04, 1.4):** α = 0.75's mean energy excess is *higher* than logvar's.
  This is a known trade-off carried over from development and is reported as a cost, not hidden. If P7b
  fails (α = 0.75 is better), the development trade-off does not transfer.
- **P7c, sanity check:** the RK4 anchor's distances fall within the exact-sampling floor (below its 95th
  percentile) in all 6 final files. On development this held in 12/12 files for both measures.

## Reporting rules
- Every prediction is reported as pass or fail with its numbers, including failures. No setting is
  changed after `data/final` is opened.
- Cells with non-finite samples count as failures for P1, P2 and P4.
- Monte Carlo uncertainty: the paired SE for P1, P3 and P5; the bootstrap CI for P6; the noise floor for P7.
