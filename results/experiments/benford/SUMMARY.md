# Benford's law as a fraud signal

Code: `src/benford.py`. Data: the bank's own call reports, plus 24 loan-quality fields pulled from the FDIC API on 2026-12-15 (`data/raw/fdic_loanquality_20261215.csv.gz`).

## How it was applied

Benford's law says the first digit of naturally occurring numbers is 1 about 30% of the time and 9 under 5%. Made-up numbers often break that pattern. Two scores per bank and quarter, each over the bank's own last 8 reports (nothing after the report quarter):

* **Loan-quality digits:** 30-89 days past due, 90+ days past due, nonaccrual and gross charge-offs for six loan types (24 numbers a quarter). This copies the FDIC's own study (O'Keefe and Yom, FDIC CFR working paper 2017-06), including its 8-quarter window and its minimum of 40 numbers. Reason: insiders hiding bad loans have to invent these numbers.
* **Broad digits:** 37 balance-sheet and income items. Reason: manipulated totals (Grammatikos and Papanikolaou, Journal of Financial Services Research, 2021).

Each score is the distance from Benford (mean absolute deviation) divided by the distance expected by chance for that many numbers, so higher means further off. Values repeat from quarter to quarter, so typical scores sit above 1; banks are compared with each other within a quarter.

## Results

**Call-report numbers follow Benford closely overall.** Pooled across all banks, the first-digit deviation was 0.0005-0.0032 every year, inside the "close conformity" range (below 0.006).

**Failing banks do not look different.** In the training and validation years, failing banks sat at the middle of the pack on both scores (median rank about 50-55% out of 100%), the same as healthy banks.

**Known fraud failures, at their last report before failing:**

| Bank | Period | Loan-quality digits: riskiest % of banks | Broad digits: riskiest % |
|---|---|---|---|
| Orion Bank (FL, 2009) | training | 75% (normal) | 49% (normal) |
| FirstCity Bank (GA, 2009) | training | 71% (normal) | 63% (normal) |
| Washington Federal (IL, 2017) | test | not scored (under 40 numbers: it reported almost no bad loans) | 9% |
| Enloe State Bank (TX, 2019) | test | **0.3%** | 23% |
| First National Bank of Lindsay (OK, 2024) | test | 37% | 12% |

Enloe's loan numbers were among the least Benford-like in the country, but the two training-period fraud banks looked normal, and so did Lindsay. One hit out of five is not a reliable detector. The test-period banks are shown only as a check: no model was scored on test years and nothing was tuned on them.

**In the model:** version 2 plus both scores had validation PR-AUC 0.465 vs 0.468 (difference -0.003, 95% CI -0.022 to +0.018): no gain, so it stays out. It did better in the 2008-2010 check (0.354 vs 0.330), which fits the 2021 paper's finding that manipulation rose during the crisis, but our rule decides on validation.

This matches the FDIC study, which found fraud banks did not fail Benford tests more often than other failed banks. Fraud at these banks happened in loan files and fake loans; the totals reported to regulators still looked like ordinary numbers.
