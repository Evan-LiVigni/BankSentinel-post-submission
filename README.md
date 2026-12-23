# BankSentinel: bank failure early warning for cash sweep programs

**FINA 4390, Applied Machine Learning in Finance · Northeastern University · Fall 2026**

BankSentinel estimates the chance that a US bank fails within the next 12 months from its public FDIC call report, and shows why. It is built for wealth managers and broker-dealers that sweep client cash into deposit accounts at partner banks, and for fintechs that rely on a sponsor bank.

* **Data:** FDIC BankFind Suite API: 765,951 quarterly call reports (1999Q4-2026Q3) for 11,799 banks, 4,120 FDIC failure records, 27,839 institution records.
* **Target:** does the bank fail in the 12 months after its call report becomes usable (one quarter after the report date)?
* **Models:** Logistic regression, Random Forest, XGBoost, against two examiner-style benchmarks (a 3-ratio CAMEL-lite logistic and the Texas ratio).
* **Result:** on the locked 2015-2025 test, XGBoost flagged 32 of the 39 failed banks among the riskiest 2% of banks, a median of about 10 months ahead (ROC-AUC 0.945). A 3-ratio CAMEL-lite benchmark flagged 30; the PR-AUC gap is not statistically significant.
* **Business result:** with a probability cut-off chosen on 2011-2014 by stated costs (a missed failure about 100 times worse than a false alarm), the locked test flagged about 3 banks a quarter, 36% of which failed within a year, caught 19 of 39 failures and cut expected losses 47% against no watchlist (95% interval 32-62%). AUC is used only as a first screen; see "From AUC to a decision".
* **Version 2 (the app's model):** the same XGBoost settings plus 8 extra call-report features, each added for a stated reason. Validation PR-AUC 0.468 vs 0.454; on the 2015-2025 test (scored after the lock) it flagged 33 of 39 failed banks, PR-AUC 0.271 vs 0.228. Version 1 stays the official locked result.
* **Validation:** chronological. Train 2000-2010, tune 2011-2014, locked test 2015-2025 (39 failed banks, including Silicon Valley Bank, Signature Bank and First Republic).
* **App:** Flask web app that pulls a bank's latest call report live from the FDIC API, scores it and explains the score.

See `reports/BankSentinel_Professor_Proposal.md` (two-page summary) and `reports/BankSentinel_Technical_Report.md` (full results).

## Quick start

```
git clone https://github.com/Evan-LiVigni/BankSentinel.git
cd BankSentinel
pip install -r requirements.txt
python app/app.py                 # open http://127.0.0.1:5000
```

React dashboard (Jack): needs Node 20 or newer, then

```
cd dashboard && npm ci && npm run build && cd ..
python app/app.py                 # open http://127.0.0.1:5000/dashboard/
```

On Windows, double-click `start_demo.bat`: it sets up a private Python environment on the first run, starts the app and opens the dashboard (the built `dashboard/dist` is needed; build it once as above). On a Mac, port 5000 is often taken by AirPlay Receiver: `PORT=5001 python app/app.py`. See `dashboard/README.md` for the views and the API endpoints they use.

The app works without the raw data: the trained model and a snapshot of the latest quarter live in `app/artifacts/`. If the FDIC API cannot be reached, it falls back to that snapshot and labels the result "Offline snapshot".

The app tests run straight after cloning (`python -m pytest -q tests/test_app.py`; the one that compares the app with the research panel is skipped until the panel is built). The leakage tests need the modeling panel, so run `python src/build_panel.py` once first (it rejoins the raw archive and builds the panel).

To rebuild everything from the raw FDIC pull:

```
python run_pipeline.py            # slow on a laptop (Random Forest is the slow part); reuses cached steps
python -m pytest -q tests         # 32 tests: 26 leakage and timing, 6 app
```

## Layout

| Path | Contents |
|---|---|
| `data/raw/parts/` | Original FDIC API pull (CSV pages), split into 45 MB parts because GitHub caps files at 100 MB. `src/build_panel.py` rejoins them and checks the SHA-256 automatically |
| `data/raw/fdic_newfields_20261215.csv.gz` | The 6 extra call-report fields used by version 2 (RSLNLTOT, SCPLEDGE, ASSTLT, EQCDIV, LNEXAMT, UC), same API, every bank and quarter |
| `data/raw/fdic_raw_fix_20261214.tar.gz` | Clean re-pull of institutions and the five quarters with more than 10,000 banks, plus API test fixtures |
| `data/processed/banksentinel_panel.parquet` | Modeling panel: 755,607 bank-quarters, 66 features (58 in version 1), target, partitions (272 MB, so rebuilt from the raw archives by `python src/build_panel.py` rather than shipped) |
| `data/processed/data_dictionary.md` | Every column, formula and missing rate |
| `src/features.py` | Feature engineering, shared by the research pipeline and the app |
| `src/build_panel.py` | Raw pull to panel, target with publication lag |
| `src/train.py` | Validation 2011-2014 and the locked configuration |
| `src/evaluate.py` | Locked test 2015-2025, confidence intervals, case studies, figures |
| `src/version2.py` | Version 2 (66 features): walk-forward predictions, comparison with version 1, risk bands, `models/version2_config.json` |
| `src/final_model.py` | Production model (version 2) and app artifacts |
| `src/results_table.py` | Shared results table: `record()` adds an experiment, compared with version 2 on validation |
| `src/fraud_signals.py` | Fraud and hidden-loss signals from FDIC and accounting research: uncollected interest, abnormal provisions, too-clean bad loans (summary in `results/experiments/fraud_signals/SUMMARY.md`) |
| `src/benford.py` | Benford's law digit tests on call-report numbers as a fraud signal (summary in `results/experiments/benford/SUMMARY.md`) |
| `src/evan_experiments.py`, `src/calibration.py` | Run-risk index, rate-rise exposure and probability calibration (summary in `results/experiments/evan/SUMMARY.md`) |
| `src/feature_experiment.py`, `src/smote_experiment.py` | The checks behind version 2 and the SMOTE test (results in `results/experiments/`) |
| `src/tuning.py` | Visible tuning on validation: 15 XGBoost settings, 6 Random Forest settings, direction rules, an XGBoost + logistic blend (`results/experiments/tuning/`) |
| `src/decision_checks.py` | Business and data checks: missing data by input, watchlist size, what happened to flagged banks that did not fail within 12 months, failures caught by count vs. by assets |
| `src/presentation_figures.py` | The charts in the final presentation, drawn from saved results (`results/figures/deck/`) |
| `src/fred_features.py`, `src/sebastian_experiments.py`, `src/sebastian_fred_experiments.py` | Sebastian: state unemployment and house prices as they were known at each prediction date (ALFRED vintages), dropping weak features, weighting recent years (`results/experiments/sebastian/`) |
| `dashboard/` | Jack: React dashboard (overview, bank lookup, sweep portfolio, model performance, backtest) served by Flask at `/dashboard/` |
| `app/` | Flask app (`app.py`), FDIC API client, scoring, web page, `/api/performance` for the dashboard |
| `results/` | Tables, figures, predictions, `models/locked_config.json` |
| `tests/test_leakage.py` | Timing and leakage tests |
| `tests/test_app.py` | App tests that replay real FDIC API responses (`tests/fixtures/`), including the offline fallback and a check that the app's score matches the research panel |
| `reports/` | Technical report and professor proposal |

## Version 2: eight extra features, each with a reason

Added after the original model was locked. Each feature had to have a logical reason to predict failure and add something the first 58 did not already measure; otherwise it was left out.

| Feature | FDIC fields | Why it should matter |
|---|---|---|
| Restructured loans / loans | RSLNLTOT / LNLSGR | Loans whose terms were softened are not counted as late, so they hide problem loans |
| Unpledged securities / assets | (SC - SCPLEDGE) / ASSET | Pledged bonds cannot be sold in a run; unpledged bonds are the real cash cushion |
| Assets maturing in 5+ years / assets | ASSTLT / ASSET | Interest-rate risk before rates move (the setup behind SVB) |
| Dividends / equity (annualized) | EQCDIV / EQ | Capital paid out to owners can no longer absorb losses |
| Loans to executives / equity | LNEXAMT / EQ | Insider lending is a classic sign of insider abuse and fraud |
| Unused credit lines / assets | UC / ASSET | Customers draw their lines in bad times, draining cash |
| Change in borrowings share, 1 year | OTHBRF / ASSET, q vs q-4 | Banks losing deposits replace them with borrowed money |
| Change in uninsured deposit share, 1 year | DEPUNINS / DEP, q vs q-4 | Large uninsured depositors leave first |

Left out: listing-service deposits (blank for every bank before 2011, so nothing to learn from in training) and fields that repeat what is already measured (volatile liabilities, FHLB advances, loan yield, goodwill, large CDs, nonaccrual by loan type, trading accounts).

| XGBoost, same settings | Validation 2011-2014 PR-AUC | Test 2015-2025 PR-AUC | Failed banks flagged (test) | 2008-2010 check PR-AUC |
|---|---|---|---|---|
| Version 1, 58 features (locked) | 0.454 | 0.228 | 32 of 39 | 0.342 |
| Version 2, 66 features | 0.468 | 0.271 | 33 of 39 | 0.330 |

The validation gain (+0.014) is not statistically significant (95% CI -0.018 to +0.045). The test gain (+0.043, CI +0.002 to +0.087) was measured after the lock, so it is a sensitivity check, not a clean out-of-sample result. In the 2008-2010 check version 2 is slightly worse. Restructured-loan reporting changed with an accounting rule in 2023, so that feature is less comparable for 2023 onward.

## Shared results table (team)

Every model experiment goes in `results/experiments/RESULTS.md`, judged on the validation years only and compared with version 2 on the same rows. Add a row from your own script:

```python
from results_table import record   # run from src/
record("Issa", "xgb_wide_grid", "Wider XGBoost grid", val_preds)   # val_preds: CERT, q, fail_12m, days_to_failure, pred
```

The test years were never used to judge a row in this table.

## Version 3: the final model is version 2, unchanged

The rule was set before the experiments: a change replaces version 2 only if its validation PR-AUC gain has a 95% interval above zero. None did (`results/experiments/RESULTS.md`, and the chart `results/figures/deck/experiments_forest.png`):

| Idea (best variant shown) | Who | Validation PR-AUC vs. version 2 (95% interval) |
|---|---|---|
| Average of XGBoost and logistic regression | Team | +0.017 (-0.006 to +0.040) |
| State unemployment, as published at the time | Sebastian | +0.011 (-0.026 to +0.044) |
| XGBoost depth 6, 600 trees (best of 15 settings) | Team | +0.010 (-0.012 to +0.030) |
| State house prices with unemployment | Sebastian | +0.002 |
| Fraud and hidden-loss signals (best of 5) | Evan | 0.000 |
| Rate-rise exposure | Evan | -0.001 |
| Benford digit test | Evan | -0.003 |
| Weighting recent years more (best of 3) | Sebastian | -0.004 |
| Run-risk index | Evan | -0.009 |
| Dropping the least-used features (best of 3) | Sebastian | -0.013 |
| XGBoost forced to treat more capital or profit as safer | Team | -0.029 (worse) |
| Weighting failures more | Evan | -0.043 |
| Random forest settings (best of 3) | Team | -0.061 (worse) |
| SMOTE (best of 2) | Evan | -0.102 (worse) |
So version 3 is version 2, and no new test scoring was needed. The headline stays the version 1 locked test (32 of 39), the only result scored blind; version 2's test numbers (33 of 39) were measured after the lock and are reported as a sensitivity check.

## From AUC to a decision: a cut-off chosen by cost

Following the course note *From AUC to Decisions: Thresholds and Business Costs*, `src/business_costs.py` turns scores into the sweep program's decision: keep uninsured client cash out of a bank for the next quarter if its predicted 12-month failure probability is at or above a cut-off.

* **Costs (assumptions, per $1M of uninsured client cash at a bank).** Miss: the bank fails and was never flagged in the year before, losing 25% of the uninsured cash ($250,000; 10% and 50% also tested). False alarm: one quarter with the cash moved away from a bank that survives, about 0.5% a year of yield plus staff time ($2,500). Ratio about 100 to 1.
* **Cut-off chosen on validation (2011-2014) by total cost**, from the same menu for every model (the scores at its top 0.25% ... 10%). XGBoost, base case: 12.8%. A cut-off near the default 50% costs about three times as much.
* **Locked test 2015-2025 at that cut-off** (`results/tables/business_cost_test.csv`): about 3 flags a quarter, 36% of flags failed within a year, 19 of 39 failed banks caught a median of 8 months ahead, and total cost 47% below having no watchlist (bank-level bootstrap 95% interval 32% to 62%). Savings were 41% and 57% under the 10% and 50% loss assumptions.

| Model, base-case costs, each with its own validation cut-off | Test ROC-AUC | Failed banks caught | Flags a quarter | Saving vs. no watchlist (95% interval) |
|---|---|---|---|---|
| Logistic regression | 0.903 | 23 | 9.0 | 51% (35-65) |
| Random forest | 0.938 | 21 | 4.7 | 50% (35-65) |
| XGBoost (locked) | 0.945 | 19 | 2.8 | 47% (32-62) |
| CAMEL-lite, 3 ratios | 0.897 | 19 | 5.0 | 45% (29-60) |
| Texas ratio rule | 0.828 | 21 | 14.4 | 40% (25-55) |
| XGBoost version 2 (scored after the lock) | 0.937 | 21 | 2.9 | 52% (36-67) |

The highest ROC-AUC is not the lowest cost: logistic regression and random forest saved slightly more than XGBoost at their own cut-offs, by one or two failed banks, well inside the intervals. All beat the Texas ratio.

* **Revisit the cut-off** (`results/tables/business_cost_fixed_list.csv`). A fixed top-2% list (about 140 banks a quarter) caught 32 of 39 test failures, but in the quieter 2015-2025 years it would have cost 29% more than no list at base-case costs, because 98% of its flags were false alarms. A probability cut-off adapts as failures become rarer; a fixed-size list does not.

## Checks on our own choices

These answer the questions raised on earlier projects: is the metric tied to the decision, are the parameters arbitrary, and are the "false alarms" really false? Nothing here changes the model. All choices were made on validation; test numbers are shown only as evaluation of the locked model.

* **AUC is only a first screen.** On validation every model has ROC-AUC 0.98-0.99, yet only 17% of a top-2% list fails within a year: with 99.6% healthy bank-quarters, false alarms barely move ROC-AUC. PR-AUC is reported next to the base rate (0.0039 on validation, 0.0006 on test). Neither says which banks to act on or what a mistake costs; the cost analysis below does.
* **Watchlist size** (`results/tables/watchlist_size_validation.csv`). Validation 2011-2014: 0.5% of banks catches 73% of failing banks, 1% catches 89%, 2% catches 98%, 3% catches 99% for about 70 more banks a quarter. 2% is the knee.
* **Tuning** (`results/experiments/tuning/`). XGBoost depth 3-8 x 150-600 trees: validation PR-AUC 0.405-0.478; the locked setting (depth 5, 300 trees) scores 0.468, and settings with depth 4 or more and 300 or more trees all sit within about 0.01 of it. Random forest (depth 8 with 150 or 300 trees, depth 12 with 300 trees; slow on a laptop, so three settings) peaked at 0.407, clearly below XGBoost.
* **Label window** (`results/tables/flag_outcomes_beyond_12m.csv`). Banks flagged (top 2%) that did not fail within 12 months: within 2 years, 57% failed later, were merged away, or reported Tier 1 leverage below 4%, against 8% of unflagged banks (validation). Test years: 17% vs. 7%. Many 12-month "false positives" are banks a sweep program would still avoid.
* **Count vs. dollars** (`results/tables/test_caught_by_assets.csv`). On the test the model flagged 32 of 39 failed banks (82%) but only $14B of $566B in failed-bank assets (2%): Silicon Valley Bank, Signature and First Republic held $552B (97%). Excluding those three runs, 97% of failed assets were flagged. A separate run-risk rule is the recommended fix (`results/experiments/evan/SUMMARY.md`).
* **Production availability.** All 66 inputs come from the call report a bank has already filed. The app pulls the same fields from the FDIC API and `tests/test_app.py` checks its inputs and score against the research panel.

## Checks that did not help

* **SMOTE** (synthetic failed banks, applied only to training years): lowered validation PR-AUC to 0.35-0.37 from 0.454, and a control on the same filled-in data without SMOTE scored like the original, so SMOTE itself caused the drop. Weighting failures more heavily also did worse. Details: `results/experiments/smote/`.

## Data notes

* All data are public: FDIC BankFind Suite API (https://api.fdic.gov/banks/docs/), no key required.
* Call-report values are the FDIC's current (as-amended) figures, not the first-published versions.
* Savings institutions filed the OTS Thrift Financial Report until 2012, so five inputs (securities gains and losses, long-term assets, unpledged securities, farm loans) are blank for them before then. XGBoost uses the blanks directly; logistic regression gets the training median plus a missing flag. Year-on-year changes are blank for 2000 and a bank's first year. Full table: `results/tables/data_missing_by_feature.csv`.
* Banks under the community bank leverage ratio report their risk-based capital ratio as 0, so that ratio was dropped before the lock.
* The cloud sandbox could not reach api.fdic.gov, so the pull ran in a browser on the project computer (JavaScript `fetch` against the API, bundled into a tar.gz). `data/raw/*/manifest.json` lists every request and row count.

## Disclaimer

Educational project. Scores are statistical estimates from public data, not credit ratings, investment advice or a statement that any bank will fail.
