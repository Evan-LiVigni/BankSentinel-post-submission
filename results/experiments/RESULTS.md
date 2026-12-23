# Shared results table (validation 2011-2014 only)

Every row uses the same walk-forward rule and the same validation rows. "vs v2" is the PR-AUC difference from version 2 with a bank-level bootstrap 95% interval. Test years are not shown: they are scored once, after version 3 is picked. Add rows with `src/results_table.py` (`record()`).

| Owner | Experiment | What it is | ROC-AUC | PR-AUC | Recall top 2% | Banks caught | vs v2 (95% CI) | Verdict |
|---|---|---|---|---|---|---|---|---|
| Team | `v2_reference` | Version 2: locked XGBoost settings, 66 features (current app model) | 0.990 | 0.468 | 0.877 | 0.979 | +0.000 (+0.000 to +0.000) | reference |
| Team | `v1_locked` | Version 1: locked XGBoost, 58 features (official locked test) | 0.989 | 0.454 | 0.877 | 0.979 | -0.014 (-0.045 to +0.018) | no clear difference |
| Evan | `smote_check_smote_10pct` | SMOTE, failures topped up to 10% (58 features) | 0.986 | 0.366 | 0.827 | 0.952 | -0.102 (-0.139 to -0.062) | worse than v2 |
| Evan | `smote_check_smote_balanced` | SMOTE, 50/50 balance (58 features) | 0.986 | 0.347 | 0.800 | 0.932 | -0.122 (-0.166 to -0.077) | worse than v2 |
| Evan | `smote_check_class_weight` | Failures weighted up instead of SMOTE (58 features) | 0.985 | 0.425 | 0.854 | 0.945 | -0.043 (-0.088 to +0.004) | no clear difference |
| Evan | `smote_check_imputed_control` | Control: filled-in inputs, no SMOTE (58 features) | 0.990 | 0.465 | 0.892 | 0.973 | -0.003 (-0.037 to +0.032) | no clear difference |
| Evan | `v2_plus_run_risk` | v2 + run-risk index (uninsured share x securities losses / equity) | 0.989 | 0.459 | 0.883 | 0.979 | -0.009 (-0.037 to +0.022) | no clear difference |
| Evan | `v2_plus_rate_risk` | v2 + long-term assets x 1-yr rise in 5-yr Treasury yield | 0.989 | 0.467 | 0.874 | 0.973 | -0.001 (-0.031 to +0.031) | no clear difference |
| Evan | `v2_plus_both` | v2 + both of the above | 0.991 | 0.450 | 0.886 | 0.979 | -0.019 (-0.036 to -0.001) | worse than v2 |
| Evan | `v2_plus_benford` | v2 + two Benford digit scores (loan quality, broad), 8-quarter window | 0.990 | 0.465 | 0.868 | 0.979 | -0.003 (-0.022 to +0.018) | no clear difference |
| Evan | `v2_plus_unpaid_interest` | v2 + interest earned but not collected vs peers (FDIC 2017 fraud signal) | 0.990 | 0.457 | 0.874 | 0.966 | -0.011 (-0.041 to +0.021) | no clear difference |
| Evan | `v2_plus_unpaid_interest_adjusted` | v2 + uncollected interest vs banks with a similar loan mix | 0.991 | 0.460 | 0.872 | 0.966 | -0.008 (-0.040 to +0.025) | no clear difference |
| Evan | `v2_plus_abnormal_provision` | v2 + abnormal loan-loss provision (vs similar banks that quarter) | 0.988 | 0.463 | 0.872 | 0.973 | -0.006 (-0.036 to +0.027) | no clear difference |
| Evan | `v2_plus_bad_loans_vs_expected` | v2 + noncurrent loans vs what similar banks report ('too clean') | 0.989 | 0.468 | 0.881 | 0.973 | -0.000 (-0.033 to +0.031) | no clear difference |
| Evan | `v2_plus_all_three_fraud_signals` | v2 + all three fraud signals | 0.988 | 0.442 | 0.874 | 0.973 | -0.026 (-0.062 to +0.007) | no clear difference |
