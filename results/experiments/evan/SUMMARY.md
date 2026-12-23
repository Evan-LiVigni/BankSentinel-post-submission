# Evan's experiments (stage 1)

All judged on the validation years (2011-2014) against version 2, with the same walk-forward rule. The 2008-2010 early check is shown for context. Test years (2015-2025) were not scored; that happens once, after the team picks version 3. Code: `src/evan_experiments.py`, `src/calibration.py`.

## 1. Run-risk index

**Formula (fixed before looking at any result):** uninsured deposit share x securities losses as a % of equity (AFS + HTM, losses only).
**Reason:** a run starts when depositors who are not insured fear losses, and bonds sold in a hurry turn paper losses into real ones. Each part alone is much safer.

| | Validation PR-AUC | vs v2 (95% CI) | 2008-2010 PR-AUC |
|---|---|---|---|
| Version 2 | 0.468 | | 0.330 |
| v2 + run-risk index | 0.459 | -0.009 (-0.037 to +0.022) | 0.338 |

No gain as a model feature: in 2000-2014 the index is 0 for the median bank, failing or not, because almost no bank had large bond losses and failed. The model cannot learn a pattern it has never seen.

**As a stand-alone warning, it does point at the 2023 run banks.** Where the index itself ranked them at their last report before failing (no model scored, nothing tuned on these banks):

| Bank | Report quarter | Uninsured share | Bond losses / equity | Riskiest % of banks that quarter |
|---|---|---|---|---|
| Silicon Valley Bank | 2022Q3 | 86.8% | 123.7% | top 1.4% |
| Signature Bank | 2022Q3 | 91.0% | 42.7% | top 6.2% |
| First Republic Bank | 2022Q4 | 67.7% | 30.0% | top 12.7% |

**Suggestion for the team:** keep it out of the model, but show it in the app as a separate "run-risk warning" next to the model score (for example, banks in the top 2% of the index that quarter). That threshold is a design choice, not something fitted to these banks.

## 2. Rate-rise exposure

**Formula:** long-term assets share (5+ years) x 1-year rise in the 5-year Treasury yield at the prediction date (FRED DGS5, `data/raw/fred_dgs5_quarter_end_20261215.csv`). **Reason:** long-term assets lose value when rates rise, roughly by how much is locked up times how far rates rose. Yields are public the same day and never revised.

| | Validation PR-AUC | vs v2 (95% CI) | 2008-2010 PR-AUC |
|---|---|---|---|
| v2 + rate-rise exposure | 0.467 | -0.001 (-0.031 to +0.031) | 0.340 |
| v2 + both new features | 0.450 | -0.019 (-0.036 to -0.002) | 0.344 |

No gain on validation; both together is slightly worse. Small gains in 2008-2010 are not enough to add them under our validation rule.

## 3. Calibration

Calibrators were fit walk-forward on version 2's earlier out-of-sample scores and judged on validation (Brier score and log loss, lower is better):

| Method | Brier | Log loss | Expected failures | Actual |
|---|---|---|---|---|
| **Raw model (no calibration)** | **0.00278** | **0.0099** | 526 | 446 |
| Platt, last 2 years | 0.00334 | 0.0136 | 1,000 | 446 |
| Isotonic, all years | 0.00332 | 0.0145 | 1,194 | 446 |
| Platt, all years | 0.00346 | 0.0153 | 1,303 | 446 |
| Level shift, last 2 years | 0.00427 | 0.0148 | 1,002 | 446 |

The raw probabilities were already close (18% more failures expected than happened). Every calibrator learned from the 2008-2010 crisis years and then badly over-predicted the calmer years after. **Decision: keep the raw probabilities.** The app should still lead with the risk band and rank, because the failure rate in calm years (2015-2025) is far below the validation years and the raw % may run high there; that can only be checked on the test, after version 3 is picked. Chart: `results/figures/calibration_validation.png`.

## Shared results table

`results/experiments/RESULTS.md` lists every experiment so far on the same validation rows. Add yours with `record()` from `src/results_table.py`.
