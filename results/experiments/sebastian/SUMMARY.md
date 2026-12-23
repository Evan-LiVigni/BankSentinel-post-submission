# Sebastian's experiments (stage 1): dropping features, weighting recent years, state unemployment and house prices

All results are judged on the validation years (2011-2014) against version 2. Every run uses the same walk-forward rule and the locked XGBoost settings (depth 5, 300 trees), and changes one thing only. The 2008-2010 early check is shown for context. The test years (2015-2025) were not scored; that happens once, after the team picks version 3. Every variant was fixed before any result was looked at. Code: `src/sebastian_experiments.py`.

As a check, re-running version 2 here reproduces the stored version 2 predictions exactly (largest difference 0.0), so any gap below comes from the change being tested, not from the setup.

## 1. Dropping features that barely matter

**Reason:** features the model hardly uses add noise and make the app's explanations longer.

**How the features were chosen:** for each validation year, the drop list was chosen using training rows only. The version 2 model was fit on that year's training rows and its mean |SHAP| was measured on those same rows. The k least-used features were removed and the model refit. No validation or test score was used to choose.

| | Validation PR-AUC | vs v2 (95% CI) | Banks caught (top 2%) | 2008-2010 PR-AUC |
|---|---|---|---|---|
| Version 2 (66 features) | 0.468 | | 97.9% | 0.330 |
| Drop 10 (56 left) | 0.450 | -0.018 (-0.050 to +0.021) | 97.3% | 0.336 |
| Drop 20 (46 left) | 0.455 | -0.013 (-0.046 to +0.020) | 96.6% | 0.347 |
| Drop 33 (33 left) | 0.423 | **-0.045 (-0.074 to -0.012)** | 97.3% | 0.362 |

Dropping 10 or 20 features made no clear difference. Dropping half was clearly worse. None of the three improves on version 2.

**Why we should not drop features this way anyway:** the "least-used in training" list includes the SVB-type signals:
- held-to-maturity bond losses (`htm_unrealized_to_equity`): dropped in all 4 years at every k
- uninsured deposit share: dropped in 2 of 4 years at k = 20, and in all 4 at k = 33
- long-term assets: dropped in 1 year at k = 20, and in 3 at k = 33

They look unimportant only because before 2011 almost no bank had large bond losses and then failed. Pruning by training importance removes exactly the features we need for a 2023-style run.

The features dropped in every year at k = 10 were mostly bank profile flags (savings charter, state member charter, mutual), plus HTM losses, net charge-offs, loans 90+ days past due and other borrowings. Full list: `dropped_features_validation.csv`. Importance for every year: `train_importance_by_year.csv`.

## 2. More weight on recent years

**Reason:** banking changes over time (rules, products, funding), so recent years may describe current failures better than 2000-2005.

**Method:** each training row gets weight 0.5^(age / half-life), where age is the number of years before the newest training quarter. Weights are rescaled to average 1.

| | Validation PR-AUC | vs v2 (95% CI) | Banks caught (top 2%) | 2008-2010 PR-AUC | vs v2, 2008-2010 (95% CI) |
|---|---|---|---|---|---|
| Version 2 (no weights) | 0.468 | | 97.9% | 0.330 | |
| Half-life 3 years | 0.464 | -0.004 (-0.042 to +0.028) | 97.9% | 0.391 | +0.061 (+0.047 to +0.076) |
| Half-life 5 years | 0.462 | -0.006 (-0.037 to +0.027) | 97.3% | 0.362 | +0.033 (+0.021 to +0.046) |
| Half-life 10 years | 0.461 | -0.007 (-0.036 to +0.023) | 97.3% | 0.352 | +0.023 (+0.012 to +0.033) |

None of the half-lives made a clear difference on validation, which is the deciding rule.

In the 2008-2010 check, recency weighting is clearly better. The likely reason is that the training years for 2008-2010 run through 2007, and weighting them pulls the model toward the 2005-2007 build-up, just before the crisis. This is context only. It does not meet our validation rule, and we cannot tell from this whether it would help in the calm 2015-2025 years.

**Probabilities:** expected failures (the sum of predicted probabilities) compared with actual failures, by validation year:

| | 2011 | 2012 | 2013 | 2014 | Total |
|---|---|---|---|---|---|
| Actual | 226 | 115 | 71 | 34 | 446 |
| Version 2 | 270 | 154 | 62 | 40 | 526 |
| Half-life 3 years | 304 | 116 | 59 | 33 | 512 |
| Half-life 5 years | 324 | 120 | 56 | 36 | 536 |
| Half-life 10 years | 334 | 123 | 58 | 36 | 551 |

Weighting raises the 2011 estimate, which is right after the crisis, and lowers 2012-2014. Totals and Brier scores (0.0028-0.0029) are about the same as version 2, so the worry that weighting would make probabilities run high did not show up overall.

## 3. State unemployment and house prices (FRED)

**Features:**
- the 1-year change in the state unemployment rate (BLS, `{ST}UR`), in percentage points
- the 1-year % change in the state house price index (FHFA, `{ST}STHPI`)

**Reasons** (written before any result was looked at):
- The economy turns before the loans do. Rising unemployment means borrowers stop paying, so it should warn earlier than the state medians of noncurrent loans and ROA already in the model, which only move once losses are booked.
- Falling house prices shrink the collateral behind real estate loans, which call reports do not measure at all. Most 2008-2012 failures were real-estate lenders in the states where prices fell hardest.

**Leakage control: values as they were known at each prediction date.** FRED revises these series: Georgia's unemployment rise to May 2009 was +3.8 points as published in June 2009, and +4.1 after revisions. So every value comes from ALFRED, FRED's archive of past releases, using the release in force at the prediction date. Both numbers in a 1-year change come from the same release.
- **Every scored row** (2008-2010 check and 2011-2014 validation) uses only numbers published by its prediction date.
- **Before the archive starts** (unemployment 2005-2007 by state, house prices May 2008), training rows use the earliest archived release. That release is cut off at the longest publication delay seen in the real-time data: 3 months for unemployment and 5 months for house prices (the previous quarter). These values include some revisions made before 2007/2008. All of them were published before the first validation model was trained (start of 2011), so validation is clean.
- **In the 2008-2010 check,** the 2008 model's training rows use the May 2008 house-price release, a few months after its training date. That is a small look-ahead, which is one more reason to treat that check as context only.
- **Coverage:** 99.8% of rows. Territories (PR, GU, VI, AS, FM) have no archived series and are left blank.

**Code and data:**
- `src/fred_features.py` builds `data/processed/fred_state_features.csv` from `data/raw/fred_state_vintages_20261217.csv.gz`. Every archived release of all 102 series is pulled with the FRED API. The manifest lists each series and its row count.
- `src/sebastian_fred_experiments.py` runs the comparison.

| | Validation PR-AUC | vs v2 (95% CI) | Banks caught (top 2%) | 2008-2010 PR-AUC | vs v2, 2008-2010 (95% CI) |
|---|---|---|---|---|---|
| Version 2 | 0.468 | | 97.9% | 0.330 | |
| + unemployment | 0.479 | +0.011 (-0.026 to +0.044) | 96.6% | 0.355 | +0.025 (+0.013 to +0.036) |
| + house prices | 0.446 | -0.022 (-0.054 to +0.014) | 97.3% | 0.366 | +0.037 (+0.026 to +0.050) |
| + both | 0.470 | +0.002 (-0.015 to +0.023) | 97.9% | 0.365 | +0.036 (+0.025 to +0.048) |

**On validation, none is a clear improvement:**
- Unemployment has the highest PR-AUC of any experiment so far (0.479), but its interval includes zero.
- House prices alone came out lower, also not significant.

**Why validation shows so little:** in the training years, failing banks were in states where unemployment had risen 1.9 points and house prices had fallen 4.1%, compared with +0.2 points and +4.4% for banks that did not fail. By 2011-2014 the local economy was recovering everywhere: unemployment fell a median 0.7 points in the states of both failing and surviving banks. The banks that still failed were working through losses from the earlier crash, so the current local economy no longer separated them.

**In the 2008-2010 check,** when the economy was turning, all three variants are clearly better (+0.025 to +0.037). This is context only, and has the small look-ahead noted above. It supports the reason behind the features: they help most when the local economy is turning. 2015-2025 had little of that outside 2020.

**Probabilities:** adding unemployment brings expected failures closer to actual on validation (466 vs 446 actual; version 2 gives 526). Brier is 0.0027 vs 0.0028.

## Recommendation for version 3

- **Keep version 2's 66 features and its unweighted training.** None of my experiments beats version 2 on validation under our rule.
- **Don't prune features.** It would remove the SVB-type signals. If the team wants a simpler app explanation, show only the top contributions in the app instead of dropping inputs from the model.
- **State unemployment is the closest call:** the best validation PR-AUC so far, clearly better in 2008-2010, and better-calibrated probabilities, but not significant on validation. If the team adds it anyway, that is a judgment call to state openly on the slides, not something the validation rule supports.
  - The app would also need a live FRED pull with an API key.
  - The latest release has no October 2025 state unemployment figure (the 2025 government shutdown), so the live quarter needs a fallback.

## Files

- `sebastian_results.csv`: every variant, validation and 2008-2010
- `expected_vs_actual_by_year.csv`: calibration check by year
- `dropped_features_validation.csv`: which features each drop variant removed, and in how many years
- `train_importance_by_year.csv`: training-row SHAP importance for each walk-forward year
- `fred_results.csv`, `fred_expected_vs_actual_by_year.csv`, `fred_coverage_by_partition.csv`, `fred_medians_by_outcome.csv`: FRED experiment
- Rows added to `results/experiments/RESULTS.md` with `record()`
