# BankSentinel: bank failure early warning for cash sweep programs

**FINA 4390, Applied Machine Learning in Finance · Northeastern University · Fall 2026**

BankSentinel estimates the chance that a US bank fails within the next 12 months from its public FDIC call report, and shows why. It is built for wealth managers and broker-dealers that sweep client cash into deposit accounts at partner banks, and for fintechs that rely on a sponsor bank.

* **Data:** FDIC BankFind Suite API: 765,951 quarterly call reports (1999Q4-2026Q3) for 11,799 banks, 4,120 FDIC failure records, 27,839 institution records.
* **Target:** does the bank fail in the 12 months after its call report becomes usable (one quarter after the report date)?
* **Models:** Logistic regression, Random Forest, XGBoost, against two examiner-style benchmarks (a 3-ratio CAMEL-lite logistic and the Texas ratio).
* **Result:** on the locked 2015-2025 test, XGBoost flagged 32 of the 39 failed banks among the riskiest 2% of banks, a median of about 10 months ahead (ROC-AUC 0.945). A 3-ratio CAMEL-lite benchmark flagged 30; the PR-AUC gap is not statistically significant.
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
| `app/` | Flask app (`app.py`), FDIC API client, scoring, web page |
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

Test years are not scored until the team picks version 3.

## Checks that did not help

* **SMOTE** (synthetic failed banks, applied only to training years): lowered validation PR-AUC to 0.35-0.37 from 0.454, and a control on the same filled-in data without SMOTE scored like the original, so SMOTE itself caused the drop. Weighting failures more heavily also did worse. Details: `results/experiments/smote/`.

## Data notes

* All data are public: FDIC BankFind Suite API (https://api.fdic.gov/banks/docs/), no key required.
* Call-report values are the FDIC's current (as-amended) figures, not the first-published versions.
* The cloud sandbox could not reach api.fdic.gov, so the pull ran in a browser on the project computer (JavaScript `fetch` against the API, bundled into a tar.gz). `data/raw/*/manifest.json` lists every request and row count.

## Disclaimer

Educational project. Scores are statistical estimates from public data, not credit ratings, investment advice or a statement that any bank will fail.
