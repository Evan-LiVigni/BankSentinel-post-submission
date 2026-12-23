# BankSentinel: Final Project Proposal

**Evan LiVigni · FINA 4390, Applied Machine Learning in Finance · December 2026**

## The problem

Wealth managers and broker-dealers sweep uninvested client cash into deposit accounts at a network of partner banks, and fintechs hold customer money at sponsor banks. If a partner bank fails, client cash can be frozen and balances above the $250,000 FDIC limit are at risk. The 2023 failures of Silicon Valley Bank, Signature Bank and First Republic made partner-bank monitoring a priority, but it is often a quarterly spreadsheet of a few ratios.

**Question:** using only public data, can machine learning flag banks that will fail within 12 months early enough, and accurately enough, to act on?

## Data (public, free, already collected)

* **FDIC BankFind Suite API** (no key): 765,951 quarterly call reports for 11,799 banks (1999Q4-2026Q3), 4,120 failure records and 27,839 institution records. Pulled December 14, 2026; row counts match the API totals.
* **Panel:** 755,607 bank-quarters, 58 CAMELS-style features (capital, asset quality, earnings, liquidity, interest-rate risk, loan concentration, growth, profile, state and national stress).
* **Target:** the bank fails within 12 months after its report becomes public (assumed one quarter after quarter end).

## Method

* Strict time order: train 2000-2010, tune 2011-2014, one locked test on 2015-2025. Each year's model only uses outcomes known at the time.
* Logistic regression, Random Forest and XGBoost, compared with two examiner benchmarks: a 3-ratio "CAMEL-lite" model and the Texas ratio.
* Model, settings and risk-band cut-offs were chosen on validation and locked before the test was run. 23 automated tests check for leakage.
* Tree-SHAP explains each bank's score.

## Results (locked test, 2015-2025, 39 failed banks)

| | XGBoost | CAMEL-lite (3 ratios) | Texas ratio |
|---|---|---|---|
| ROC-AUC | **0.945** | 0.897 | 0.828 |
| PR-AUC | **0.228** | 0.207 | 0.073 |
| Failed banks flagged in the riskiest 2% | **32 of 39** | 30 of 39 | 27 of 39 |
| Median warning | ~10 months | ~10 months | ~10 months |

* A bank in the riskiest 2% was **37 times** more likely to fail than average. The "Critical" band held 0.015% of bank-quarters and had a 41% one-year failure rate.
* **Honest caveat:** XGBoost beat the 3-ratio benchmark in validation (PR-AUC 0.454 vs 0.308), but on the calmer test period its edge is **not statistically significant** (95% CI -0.090 to +0.121).
* **Misses:** the 2023 deposit runs (SVB, Signature, First Republic), which quarterly data could not see; three fraud cases where the reported numbers were false; and one near-miss.

## Deliverable: a working app

A Flask web app calls the **FDIC API live**: search any bank, score its latest call report, see its risk band, peer percentile, top six drivers in plain English and six-quarter trends, plus a backtest tab with every 2015-2025 failure. It falls back to a bundled snapshot if the API is down.

## Why it fits the course

Imbalanced classification (0.06% base rate), regularized logistic regression, random forests and boosting, time-series validation, leakage control, SHAP explainability, API integration and deployment, and honest reporting against a simple benchmark.

## Ethics

Scores are estimates, not ratings. The report shows only aggregate counts for current banks (3 Critical, 4 High out of 4,254), not a named watchlist, and the app carries a disclaimer on every page.

**Status:** data, models, test results, app and report are complete; next would be adding market and deposit-flow data to catch run risk.
