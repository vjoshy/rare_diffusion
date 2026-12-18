# E10 errata

## 2026-12-18: P1 evaluation bug (found after the first read of `data/final`)

**What happened.** The first E10 run (commit `810c52a`, logged in `final_access.json` at 12:15:46) reported
P1 as failing in both final cases, with 48 of 48 cells flagged. The cause was a bug in the evaluation code,
not in the data or the rule. In the combined results table, the `finite` column has object dtype, because the
anchor rows have no value there. `~` applied to an object `True` evaluates to `-2`, which is truthy, so every
cell counted as "non-finite".

**Fix.** `src/e10_final.py` now casts the column to bool before applying the rule (commit `b18f6fa`, logged as a
`POST_READ` amendment in `frozen_settings.json`). No rule, threshold, prediction, setting or data was changed.

**Verification.** The rerun (12:21:28) reproduced the first run exactly. All 294 per-point hit arrays are
bit-identical, and the run table is identical after sorting rows (the parallel workers return files in a
different order). The only change in `final_predictions.csv` is P1: in both cases 0 of 48 cells violate the
rule (smallest Euler paired error +0.002), so P1 **passes**.

**Kept for the record.** `final_predictions_v1_bug.csv` and `final_summary_v1_bug.json` are the outputs as
first produced.

**Result after the fix.** 21 of 26 checks pass. Failures: P6b, P6c (Euler, DDIM) and P7a (s = 2.8, energy and
MMD). These are genuine outcomes and are unaffected by the fix.

## Figure change (not a result change)

`final_main.png` no longer overlays the preregistered prediction lines. The predictions themselves are unchanged in
`e6_predictions.csv` and are evaluated in `final_predictions.csv`.
