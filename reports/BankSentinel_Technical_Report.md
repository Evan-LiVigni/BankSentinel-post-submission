# BankSentinel: Technical Report

**Predicting US bank failures 12 months ahead from public FDIC call reports**

FINA 4390, Applied Machine Learning in Finance, Northeastern University. December 14, 2026.
Every number below comes from code in `src/` and files in `results/`.

---

## 1. Executive summary

BankSentinel scores every FDIC-insured bank each quarter for the chance that it fails within the next 12 months. It is aimed at **wealth managers and broker-dealers that sweep client cash into partner banks**, and at fintechs that depend on a sponsor bank.

* **Data:** 765,951 quarterly call reports (1999Q4-2026Q3) for 11,799 banks and 584 bank failures since 2000, all from the free FDIC BankFind Suite API.
* **Design:** strictly chronological. Train 2000-2010, tune 2011-2014, then a single locked test on 2015-2025 (220,753 bank-quarters, 39 failed banks). Each year's model only sees outcomes that were known at the time.
* **Result:** the locked primary model (XGBoost) flagged **32 of the 39 banks that failed** among the riskiest 2% of US banks before they failed, with a **median warning of about 10 months**. Its test ROC-AUC was **0.945**. A bank in the top 2% was **37 times** more likely to fail than the average bank.
* **Honest comparison:** a 3-ratio "CAMEL-lite" model (leverage, problem loans, ROA) caught 30 of 39. XGBoost's edge in test PR-AUC (+0.020) is **not statistically significant** (95% CI -0.090 to +0.121). The machine-learning gain is real in validation and in the 2008-2010 crisis check, but small on the calm 2015-2025 period.
* **What it misses:** 7 banks. Three were runs on uninsured deposits in 2023 (Silicon Valley Bank, Signature, First Republic) that quarterly data could not see coming. Three were fraud cases where the reported numbers were themselves false.
* **Product:** a Flask web app that pulls a bank's latest call report live from the FDIC API, scores it, explains the drivers in plain English and shows the out-of-sample backtest.
* **After the lock (section 14):** SMOTE made the model worse. A version 2 with 8 extra call-report features, each added for a stated reason, did slightly better on validation (not significant) and flagged 33 of 39 on the test, scored after the lock. The app now uses version 2; version 1 stays the official result.

**Verdict: viable and approvable.** The data are public and complete, the API integration is live, and the out-of-sample results are strong in absolute terms. The report is upfront that a simple examiner model is a close second.

---

## 2. The business problem

Cash sweep programs move uninvested client cash from brokerage and advisory accounts into deposit accounts at a network of partner banks. FDIC insurance covers $250,000 per depositor, per bank, per ownership category, so programs spread balances across banks. Their risk is the partner bank itself: a failure can freeze access to cash, push large balances above the insured limit, and create client and reputational problems for the adviser. The 2023 failures (Silicon Valley Bank, Signature Bank, First Republic) put partner-bank due diligence on every firm's agenda, and fintechs that rely on small "banking-as-a-service" sponsor banks face the same question.

Today this monitoring is often a quarterly spreadsheet of a few ratios, or a paid rating. BankSentinel offers a free, explainable, data-driven early-warning score from public data, with clear actions by risk band: monitor, review, cap balances above the insured limit, or replace the bank.

---

## 3. Data

| | Endpoint | Coverage | Rows |
|---|---|---|---|
| Call reports (63 fields per bank-quarter) | `https://api.fdic.gov/banks/financials` | 1999Q4-2026Q3, every FDIC-insured institution, including banks that later failed or merged | 765,951 |
| Failures | `/banks/failures` | 1934-Nov 2026 | 4,120 records (584 failures since 2000) |
| Institutions (names, closure dates) | `/banks/institutions` | all active and inactive | 27,839 |

* Pulled on December 14, 2026 with JavaScript `fetch` calls run in a browser on the project computer, because the cloud sandbox could not reach api.fdic.gov. `data/raw/*/manifest.json` lists every request; row counts match the API's reported totals exactly. The original archives are kept unmodified with their SHA-256 hashes.
* The API serves CSV in pages of 10,000 rows. In the five quarters with more than 10,000 banks (1999Q4-2000Q4) the joined pages lacked a newline at the seam, and the institutions pages came back with different column sets. Both were re-pulled as JSON with a fixed column list (`fdic_raw_fix_20261214.tar.gz`). The loader refuses any file with a malformed row.
* Amounts are in $ thousands; FDIC ratio fields are in percent. Values are the FDIC's current (as-amended) figures.
* "Failure" means an FDIC record with `RESTYPE = FAILURE` (open-bank assistance is excluded).

**Final panel:** 755,607 bank-quarters (2000Q1-2026Q3) for 11,799 banks. Of these, 726,671 rows are labeled and usable, and 21,620 recent rows (2025Q3-2026Q3) are unlabeled because their 12-month window has not ended. 7,316 rows were dropped because the bank had already failed or closed by the time the data could be used.

| Split (by report quarter) | Rows | Banks | Rows that fail within 12 months | Failed banks | Failure rate |
|---|---|---|---|---|---|
| Train 2000-2010 | 392,887 | 11,564 | 1,715 | 459 | 0.44% |
| Validation 2011-2014 | 113,031 | 7,609 | 446 | 146 | 0.39% |
| Test 2015-2025Q2 | 220,753 | 6,515 | 133 | 39 | 0.06% |

Column definitions, formulas and missing rates: `data/processed/data_dictionary.md`.

---

## 4. Target and timing

* One row per bank and report quarter q. A call report is filed about 30 days after quarter end and then published by the FDIC. To be safe, each row is treated as usable only at the **end of the following quarter** (the prediction date p).
* **Target `fail_12m` = 1 if the bank fails in (p, p + 12 months].** A bank that fails contributes up to four positive rows, one per quarter in its final year.
* Rows where the bank had already failed or closed by p are removed, since nobody could act on them.

---

## 5. Features (58, all from quarter q or earlier)

Grouped like the CAMELS framework that bank examiners use (full list in the data dictionary):

* **Capital (3):** equity / assets, tangible equity ratio, Tier 1 leverage ratio.
* **Asset quality (9):** problem (noncurrent) loans, nonperforming assets, loans 30-89 and 90+ days late, foreclosed real estate, net charge-offs, loan-loss provisions, loan-loss reserve, **Texas ratio** (bad assets / capital cushion).
* **Earnings (6):** ROA (year to date and latest quarter), pretax ROA, net interest margin, efficiency ratio, operating costs.
* **Liquidity and funding (8):** loans / deposits, core deposits, brokered deposits, **uninsured deposits**, cash, securities, other borrowings, cost of funds.
* **Interest-rate risk (2):** **unrealized gains or losses on available-for-sale and held-to-maturity securities, relative to equity**. This is the channel that hurt SVB.
* **Loan concentration (10):** construction, commercial real estate, multifamily, home mortgage, farm, business and consumer loans as a share of loans; CRE and construction loans relative to equity; loans / assets.
* **Growth over one year (7):** assets, loans, deposits; change in brokered share, problem loans, equity ratio and ROA.
* **Profile (9):** size, age, charter type, Subchapter S, community bank, mutual.
* **Local and national stress (4):** median problem-loan ratio and ROA of banks in the same state that quarter; failures in the state and nationwide in the year before p.

**Data issue found and fixed before anything was locked.** While testing the app, a healthy bank showed a total risk-based capital ratio of 0 "raising risk". From 2020, about 40% of banks use the community bank leverage ratio framework and report 0 for the risk-based ratios instead of leaving them blank (zero share: 0.3% in 2019, 36% in 2020, 43% in 2026). That ratio was removed as a model input, non-positive leverage ratios are treated as missing, and the panel was rebuilt before any model was locked.

---

## 6. Exploratory findings (training years only)

Figures: `results/figures/eda_*.png`; tables: `results/tables/eda_*.csv`.

* **Failures cluster in one wave:** 25 in 2008, 140 in 2009, 157 in 2010, 92 in 2011, then a handful a year. Georgia (80 failing banks in training), Florida (64) and Illinois (53) led.
* **Failing banks look different a year ahead.** In training, banks that failed within 12 months had a median equity ratio of 5.7% vs 9.9% for others, problem loans of 9.6% vs 0.6%, a Texas ratio of 128% vs 5%, ROA of -3.0% vs +1.0%, construction loans of 292% of equity vs 26%, and a median age of 22 years vs 77.
* **Decile plots** show failure rates rising sharply in the worst decile of capital, problem loans and Texas ratio, so a nonlinear model has something to add.
* Features are winsorized at training 1st/99th percentiles because several ratios have extreme tails (loans / deposits can exceed 500% for banks with almost no deposits).

---

## 7. Models and validation

* **Models:** Logistic regression (L2, standardized, missing-value flags), Random Forest (300 trees, balanced class weights), XGBoost.
* **Benchmarks:** **CAMEL-lite**, a logistic regression on just three examiner ratios (leverage ratio, problem loans, ROA), and the **Texas ratio** used on its own as a score.
* **Annual walk-forward refits:** to score year Y, a model trains only on rows whose 12-month outcome was already known (report quarter <= Q1 of year Y-1). Validation and test both use this rule.
* **Small grids, chosen on validation PR-AUC** (area under the precision-recall curve, the right summary when only 0.4% of rows are failures). Logistic C in {0.01, 0.1, 1}; Random Forest depth 8 or 12; XGBoost depth 3 or 5 and 300 or 600 trees.
* **Primary model** = family with the best validation PR-AUC. **Risk bands** come from its validation scores: Critical >= 99.5th percentile, High >= 98th, Watch >= 95th, else Low.
* Everything was written to `results/models/locked_config.json` (locked 2026-12-14 23:28 UTC) before any test prediction existed.
* **23 automated tests** check timing, target windows, partitions, the walk-forward rule for every year and that preprocessing sees only training rows. **5 more** replay real FDIC API responses through the app (live and offline modes).

**What the metrics mean:**
* **ROC-AUC:** the chance a failing bank is ranked above a healthy one.
* **PR-AUC:** how clean the top of the list is.
* **Recall at top 2%:** the share of failure bank-quarters caught if you flag the riskiest 2% of banks each quarter, about 106 banks per quarter in the test.
* **Banks caught:** the share of failed banks flagged in at least one quarter of their final year.

---

## 8. Results

### 8.1 Validation, 2011-2014 (146 failed banks)

| Model | ROC-AUC | PR-AUC | Recall at top 2% | Failed banks flagged | Median lead |
|---|---|---|---|---|---|
| **XGBoost (depth 5, 300 trees)** | 0.989 | **0.454** | 87.7% | 97.9% | 252 days |
| Logistic (C = 0.01) | 0.985 | 0.432 | 81.8% | 93.2% | 249 days |
| Random Forest (depth 12) | 0.990 | 0.400 | 85.7% | 95.9% | 225 days |
| Texas ratio alone | 0.976 | 0.321 | 79.8% | 91.1% | 216 days |
| CAMEL-lite (3 ratios) | 0.988 | 0.308 | 72.4% | 91.1% | 187 days |

XGBoost was locked as the primary model.

### 8.2 Locked test, 2015-2025 (39 failed banks)

95% confidence intervals come from a bank-level bootstrap (all quarters of a bank resampled together, 500 draws).

| Model | ROC-AUC | PR-AUC | Recall at top 1% / 2% / 5% | Failed banks flagged (top 2%) | Median lead |
|---|---|---|---|---|---|
| **XGBoost (primary)** | **0.945** (0.901-0.986) | **0.228** (0.137-0.366) | 69.9% / 74.4% / 77.4% | **32 of 39 (82%)** | 302 days |
| Logistic | 0.903 | 0.222 | 69.2% / 74.4% / 77.4% | 31 of 39 | 302 days |
| CAMEL-lite | 0.897 (0.820-0.964) | 0.207 (0.108-0.345) | 67.7% / 70.7% / 72.2% | 30 of 39 | 302 days |
| Random Forest | 0.938 | 0.203 | 67.7% / 72.2% / 72.9% | 30 of 39 | 302 days |
| Texas ratio alone | 0.828 | 0.073 | 63.2% / 64.7% / 69.2% | 27 of 39 | 304 days |

* **Against CAMEL-lite,** XGBoost's PR-AUC is +0.020 higher, 95% CI **-0.090 to +0.121**, so the difference is not statistically significant on 39 failures. The Texas ratio alone is significantly worse (-0.135, CI -0.250 to -0.051).
* **Precision in the top 2%** was 2.2%, versus a 0.06% base rate: **37 times** the average bank's risk.
* **By year** (`metrics_by_year.csv`), XGBoost caught every failure quarter in 2015, 2019, 2020 and 2025. It was weakest in 2021-2022 (2 and 15 failure quarters, mostly the 2023 run banks) and in 2024.

### 8.3 Risk bands on the test period (cut-offs fixed on validation)

| Band | Share of bank-quarters | 12-month failure rate | Share of all failure bank-quarters | Failed banks ever in band |
|---|---|---|---|---|
| Critical | 0.015% (34) | **41.2%** | 10.5% | 9 |
| High | 0.16% (354) | 15.0% | 39.8% | 21 |
| Watch | 0.85% (1,881) | 1.4% | 20.3% | 14 |
| Low | 99.0% (218,484) | 0.018% | 29.3% | 11 |

Critical and High together covered **0.18% of bank-quarters but half of all failure bank-quarters**. 25 of the 39 failed banks reached Critical or High at least once, and 31 reached Watch or worse.

### 8.4 Caught and missed (`test_failed_bank_case_studies.csv`)

* **Caught (32):** typical community-bank failures from bad loans and thin capital, for example First NBC Bank (LA, 2017), flagged about 10 months ahead and in the riskiest 0.02% by its last report, and Republic First Bank (PA, 2024), in the riskiest 0.3% in every quarter of its final year. All six 2026 failures inside the test window, including Nano Banc (CA, riskiest 1.3%, 12 months ahead), were flagged.
* **Missed: runs on uninsured deposits (3).** Silicon Valley Bank (best rank: riskiest 35%), Signature Bank (riskiest 5%) and First Republic (riskiest 53%). Their reported capital and loan quality were strong. The risk was a sudden run, and the model had never seen one in training: every earlier failure was a credit failure.
* **Missed: fraud (3).** Washington Federal Bank for Savings (IL, 2017) involved embezzlement hidden in falsified bank records. Enloe State Bank (TX, 2019) failed after its president and a senior vice president originated and concealed fraudulent loans for years. The First National Bank of Lindsay (OK, 2024) was closed after the OCC found false and deceptive records. When the reported numbers are false, no model reading them can see the problem.
* **Missed, near the line (1):** Pulaski Savings Bank (IL, 2025) peaked at the riskiest 3.1% (Watch band).

### 8.5 Extra check: the 2008-2010 crisis wave

The same walk-forward rule applied to 2008-2010 (each year's model saw only outcomes known by Q1 of the year before):

| Model | ROC-AUC | PR-AUC | Recall at top 2% |
|---|---|---|---|
| XGBoost | 0.946 | 0.342 | 52.0% |
| CAMEL-lite | 0.937 | 0.273 | 47.5% |
| Texas ratio | 0.940 | 0.430 | 56.2% |

In a sudden credit wave, the Texas ratio was the best single signal. Flagging the top 2% catches only half of failures when 3-4% of banks fail within a year.

### 8.6 Overfitting check

| PR-AUC | Training (in-sample) | Validation | Test |
|---|---|---|---|
| XGBoost | 0.935 | 0.454 | 0.228 |
| Logistic | 0.525 | 0.432 | 0.222 |
| CAMEL-lite | 0.369 | 0.308 | 0.207 |

XGBoost fits its training data almost perfectly, so in-sample numbers are meaningless for it. Every result reported here is out of sample. Part of the drop from validation to test is the setting rather than overfitting: test-period failures were rarer (0.06% vs 0.39%) and included a new failure type (deposit runs). All models, including the 3-ratio benchmark, fell by a similar amount.

### 8.7 What the model relies on (`feature_importance.png`)

Exact tree-SHAP contributions of each test-year XGBoost model, averaged over its test rows:

* **Top features:** Tier 1 leverage ratio, cost of funds, pretax ROA, securities / assets, typical ROA of banks in the same state, change in problem loans, unrealized losses on available-for-sale securities, loans 30-89 days late, nonperforming assets and the Texas ratio.
* **By group:** liquidity and funding (1.38), asset quality (1.22), loan concentration (1.08), capital (1.02), earnings (0.74), growth (0.64), local and national stress (0.56), profile (0.44), interest-rate risk (0.30).
* **The leverage ratio** ranked first or second in every test year.
* **Unrealized losses on available-for-sale securities** rose from 10th-23rd place before 2022 to 2nd-3rd in 2022-2025, after the rate hikes.
* **The Texas ratio** has the largest average push toward failure on the banks that actually failed (+1.18 log-odds).

These measure what the model uses, not what causes failure.

---

## 9. The application and API integration

* **Third-party API:** FDIC BankFind Suite (`https://api.fdic.gov/banks/`, free, no key). The app calls `/institutions` to search by name and `/financials` for the bank's last six call reports, then runs the same feature code used in research (`src/features.py`). An automated test replays a real API response and confirms the app's score matches the research panel row for the same bank and quarter. The app uses version 2 (section 14).
* **Screens:**
  * **Look up a bank:** probability, risk band, peer percentile, the six factors moving the score, six-quarter trends and key ratios vs the typical bank.
  * **Backtest:** every 2015-2025 failure with its out-of-sample rank and warning lead.
  * **How it works:** method and test metrics.
* **Offline mode:** if the API is unreachable, the app uses the bundled 2026Q3 snapshot and labels results "Offline snapshot".
* **Latest quarter (2026Q3), version 2:** of 4,254 banks scored, 3 are Critical, 5 High, 42 Watch and 4,204 Low (version 1: 3, 4, 53 and 4,194). The report deliberately does not list names; the app shows any single bank on request.
* **Run:** `pip install -r requirements.txt`, then `python app/app.py`, then open http://127.0.0.1:5000.

---

## 10. Limitations

* **Quarterly data are slow.** Runs that unfold in days (SVB) are invisible until the next call report. Market data such as stock prices, deposit flows or credit default swaps would be needed.
* **Fraud defeats any model built on reported numbers.**
* **Few test events:** 39 failed banks, so confidence intervals are wide and model differences are hard to prove.
* **Training is dominated by one credit wave (2008-2011),** which shapes what "risky" means to the model.
* **As-amended data:** banks sometimes restate call reports, so the history is not exactly what was first published.
* **Probabilities are only roughly calibrated** for a calm period (`test_calibration.png`). Use the bands and ranks rather than the exact percentage.
* **Not a rating:** the app states this on every page.

---

## 11. Next steps

1. Add market signals for listed banks (equity returns, volatility) and quarterly deposit outflows to catch run risk.
2. Add a "run-risk" sub-score built on uninsured deposits × unrealized losses / capital, reviewed against 2023 by hand, since the model never learned this pattern.
3. Exposure tool for sweep programs: enter balances by partner bank and see uninsured exposure weighted by risk band.
4. Calibrate probabilities to the current base rate (Platt or isotonic scaling on recent years).
5. Deploy the Flask app (PythonAnywhere or similar) and schedule a refresh when the FDIC publishes each quarter.

---

## 12. How the project uses course material

| Course topic | Where it appears |
|---|---|
| Classification and class imbalance | 0.06-0.44% failure rate; PR-AUC, recall at top k, banding |
| Logistic regression and regularization | L2 logistic and the CAMEL-lite benchmark |
| Decision trees, random forests, boosting | Random Forest and XGBoost |
| Cross-validation for time series and tuning | Annual walk-forward refits, small grids, locked selection |
| Avoiding leakage and modeling mistakes | Publication lag, not-at-risk rows, 23 automated tests, data-quality fixes |
| Explainability (SHAP) | Tree-SHAP drivers in the app and global importance |
| APIs and deployment | Live FDIC BankFind API, Flask app with offline fallback |
| Ethics and honest reporting | Prespecified rules, the benchmark that nearly ties, misses reported with causes, no named watchlist |

## 13. Reproducibility

```
pip install -r requirements.txt
python run_pipeline.py        # reuses cached steps; never overwrites the lock
python -m pytest -q tests     # 32 tests
```

## 14. After the lock: SMOTE and version 2

Both checks below came after the original model and test were locked. Variants were judged on validation (2011-2014), as in section 7; the 2015-2025 test was scored afterwards as a sensitivity check. 95% intervals are bank-level bootstraps (500 draws) of the PR-AUC difference on the same rows.

**SMOTE did not help.** SMOTE was applied only to each training window, never to validation or test rows. Because SMOTE cannot handle blank values, a control model on the same filled-in inputs without SMOTE was also run.

| XGBoost (locked settings) | Validation PR-AUC | Test PR-AUC | Failed banks flagged (test) |
|---|---|---|---|
| No resampling (locked) | 0.454 | 0.228 | 32 of 39 |
| Filled-in inputs, no SMOTE (control) | 0.465 | 0.222 | 31 of 39 |
| SMOTE to 10% failures | 0.366 | 0.164 | 29 of 39 |
| SMOTE to 50/50 | 0.347 | 0.146 | 30 of 39 |
| Failures weighted up instead | 0.425 | 0.152 | 31 of 39 |

SMOTE builds synthetic failures by blending real ones, which blurs the line between failing and healthy banks and pushes every probability up (Brier score rose from 0.003 to 0.006-0.010 on validation). The class imbalance was already handled through ranking metrics and banding; the model trained on 459 failing banks, and 39 is only the test count.

**Version 2 adds eight call-report features, each with a stated reason** (README, "Version 2"): restructured loans, unpledged securities, assets maturing in 5+ years, dividends, loans to executives, unused credit lines, and one-year changes in the borrowings share and the uninsured deposit share. Features without a clear, non-overlapping reason were left out, as was listing-service deposits (blank before 2011).

| XGBoost, same settings | Validation PR-AUC | Test PR-AUC | ROC-AUC (test) | Failed banks flagged (test) | 2008-2010 PR-AUC |
|---|---|---|---|---|---|
| Version 1, 58 features (locked) | 0.454 | 0.228 | 0.945 | 32 of 39 | 0.342 |
| Version 2, 66 features | 0.468 | 0.271 | 0.937 | 33 of 39 | 0.330 |

* Validation gain +0.014 (CI -0.018 to +0.045): not significant. Test gain +0.043 (CI +0.002 to +0.087), measured after the lock. In the 2008-2010 check version 2 is slightly worse (-0.013).
* Version 2 newly flagged Enloe State Bank (one of the fraud cases) and Pulaski Savings; Heartland Tri-State dropped just outside the top 2%. SVB, Signature and First Republic are still missed.
* Unpledged securities ranked 4th of 66 by tree-SHAP; unused credit lines and restructured loans ranked 13th and 16th; the two one-year change features added little.
* Restructured-loan reporting changed with an accounting rule in 2023 (fewer banks report any), so that feature is less comparable from 2023 on.
* Version 2 risk bands use the same rule on its own validation scores. On the test, Critical covered 0.021% of bank-quarters with a 51% one-year failure rate.

The app uses version 2 because it was at least as good on validation and better on the test, but version 1 remains the official locked out-of-sample result.

## 15. Before submission: team experiments, tuning and decision checks

**Rule.** Every experiment after version 2 was judged on validation (2011-2014) against version 2's predictions on the same rows, with a bank-level bootstrap interval (500 draws). A change would become version 3 only if the interval for its PR-AUC gain was above zero. The test years were not used for any of these decisions.

**Result: no change cleared the rule, so version 3 = version 2.** The full list is in `results/experiments/RESULTS.md`. The closest were an average of XGBoost and logistic regression (+0.017, interval -0.006 to +0.040), state unemployment as published at the time (+0.011, -0.026 to +0.044) and XGBoost with depth 6 and 600 trees (+0.010, -0.012 to +0.030). SMOTE, forcing monotone directions on XGBoost, and dropping a third of the features were clearly worse. With about 40 variants tried, the best one is expected to beat the reference by a little through chance alone, and gains this small are within that range.

**Tuning made visible** (`src/tuning.py`). XGBoost depth 3, 4, 5, 6, 8 by 150, 300, 600 trees scores 0.405-0.478 on validation; the locked depth 5 / 300 trees scores 0.468 and every setting with depth >= 4 and >= 300 trees is within about 0.01 of it, so the choice is not fragile. Random forest at depth 8 (150 and 300 trees) and depth 12 (300 trees) peaked at 0.407, clearly worse (interval -0.112 to -0.003). Forcing XGBoost to treat more capital or profit as lower risk (monotone constraints) cost 0.029, and an equal-weight blend of XGBoost and logistic regression gained 0.017 (-0.006 to +0.040).

**Watchlist size.** On validation a top-2% list (about 142 banks a quarter) holds 98% of failing banks, against 89% at 1% and 99% at 3% (212 banks). The 2% cut-off was fixed before the test.

**Label window.** A strict 12-month label counts a bank that fails in month 13 as a false positive. Of flagged banks that did not fail within 12 months, 57% failed within 24 months, merged away, or reported Tier 1 leverage below 4% within two years (validation), against 8% of unflagged banks; on the test years, 17% vs. 7%. The label understates how useful the flags are to a sweep program, and the 12-month window is kept because it matches a quarterly review cycle.

**Count vs. dollars.** On the locked test the model flagged 82% of failed banks but 2% of failed-bank assets, because Silicon Valley Bank, Signature and First Republic (97% of failed assets) failed from deposit runs with healthy-looking call reports. Excluding them, 97% of failed assets were flagged. The run-risk index (uninsured share x securities losses / equity) ranked SVB in the top 1.4% on its September 2022 report but lowered validation PR-AUC when added as a feature, since 2011-2014 had no runs; it is recommended as a separate rule.

**From AUC to a decision (course note on thresholds and business costs).** ROC-AUC and PR-AUC are now used only to screen models. The deployable rule is a probability cut-off chosen on validation by total cost, with stated assumptions per $1M of uninsured client cash: a miss (failure never flagged in the prior year) loses 25% ($250,000; 10% and 50% also run) and a false alarm (a quarter with cash moved from a bank that survives) costs $2,500. For XGBoost the cheapest validation cut-off is 12.8%; near the default 50% the cost is three times higher. On the locked test at that cut-off: about 3 flags a quarter, 36% precision, 19 of 39 failed banks caught (median 8 months ahead), total cost 47% below no watchlist (bank-level bootstrap 95% interval 32-62%). Logistic regression (51%) and random forest (50%) saved slightly more than XGBoost at their own cut-offs despite lower ROC-AUC, a gap of one or two banks inside the intervals; the Texas ratio saved 40%. A fixed top-2% list, which caught 32 of 39, would have cost 29% more than no list on the test at base-case costs because 98% of its flags were false alarms in the quieter years: the cut-off has to be revisited as prevalence changes, which a probability cut-off does automatically. Tables: `results/tables/business_cost_*.csv`.

**Data issues documented** (`results/tables/data_missing_by_feature.csv`): savings institutions filed the Thrift Financial Report until 2012, leaving five inputs blank for them; year-on-year changes are blank for 2000 and each bank's first year; CBLR banks report risk-based capital as 0.

**Team work merged for submission.** Sebastian's state-level data (ALFRED vintages, so only values published by each prediction date) and feature-pruning checks; Jack's React dashboard (`dashboard/`, served by Flask at `/dashboard/`), with an `/api/performance` endpoint reading the saved result tables. All 32 tests pass with both merged, and the dashboard builds with the pinned packages.

## Sources

* FDIC BankFind Suite API documentation: https://api.fdic.gov/banks/docs/
* FDIC OIG, In-Depth Review of the Failure of Enloe State Bank: https://www.fdicoig.gov/news/summary-announcements/depth-review-enloe-state-bank-cooper-texas-summary
* OCC News Release 2024-119, The First National Bank of Lindsay: https://www.occ.gov/news-issuances/news-releases/2024/nr-occ-2024-119.html
* U.S. Attorney's Office (N.D. Ill.), Washington Federal Bank for Savings investigation: https://www.justice.gov/usao-ndil/pr/federal-criminal-probe-failure-chicago-bank-adds-new-charges-and-four-former-employees
