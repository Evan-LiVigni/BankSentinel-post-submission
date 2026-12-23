# BankSentinel panel data dictionary

One row = one FDIC-insured institution (CERT) at one call-report quarter, 2000Q1-2026Q3. Source: FDIC BankFind Suite API (financials, failures, institutions). Amounts in $ thousands; ratios in percent.

## Identifiers, timing and target

| Column | Meaning |
|---|---|
| `CERT` | FDIC certificate number (bank ID) |
| `REPDTE` | call report date (quarter end) |
| `q` | report quarter |
| `STALP` | state |
| `BKCLASS` | charter class |
| `ASSET` | total assets, $000 |
| `NAME` | institution name (FDIC institutions file) |
| `CITY` | city |
| `pred_date` | date the row can be used: end of the quarter after q |
| `window_end` | pred_date + 12 months |
| `fail_date` | FDIC failure date (RESTYPE = FAILURE), if any |
| `not_at_risk` | bank failed or closed on or before pred_date; excluded from modeling |
| `fail_12m` | TARGET: 1 if the bank fails in (pred_date, pred_date + 12 months]; -1 = not yet known |
| `days_to_failure` | days from pred_date to failure, for positive rows |
| `partition` | train (2000-2010), validation (2011-2014), test (2015-2025Q2), live_unlabeled (2025Q3-2026Q3) |

## Features: Capital

| Column | Plain name | Formula (FDIC field names) | Missing % (labeled rows) |
|---|---|---|---|
| `equity_to_assets` | Equity / assets | EQV (equity capital / total assets, %) | 0.0 |
| `tangible_equity_ratio` | Tangible equity ratio | 100*(EQ-INTAN)/(ASSET-INTAN) | 0.3 |
| `leverage_ratio` | Tier 1 leverage ratio | RBC1AAJ (Tier 1 leverage ratio, PCA); values <= 0 treated as not reported | 0.3 |

## Features: Asset quality

| Column | Plain name | Formula (FDIC field names) | Missing % (labeled rows) |
|---|---|---|---|
| `noncurrent_loans_ratio` | Problem (noncurrent) loans / loans | NCLNLSR | 0.0 |
| `nonperforming_assets_ratio` | Nonperforming assets / assets | NPERFV | 0.0 |
| `past_due_30_89_to_assets` | Loans 30-89 days late / assets | 100*P3ASSET/ASSET | 5.5 |
| `past_due_90_to_assets` | Loans 90+ days late / assets | 100*P9ASSET/ASSET | 0.0 |
| `oreo_to_assets` | Foreclosed real estate / assets | 100*ORE/ASSET | 0.3 |
| `net_chargeoff_ratio` | Net charge-offs / loans | NTLNLSR (YTD, annualized) | 0.0 |
| `provision_to_assets` | Loan-loss provisions / assets | ELNATRY | 0.3 |
| `reserve_to_loans` | Loan-loss reserve / loans | LNATRESR | 0.0 |
| `texas_ratio` | Texas ratio (bad assets / capital cushion) | 100*(NAASSET+P9ASSET+ORE)/(EQ-INTAN+LNATRESR/100*LNLSGR) | 0.3 |

## Features: Earnings

| Column | Plain name | Formula (FDIC field names) | Missing % (labeled rows) |
|---|---|---|---|
| `roa` | Return on assets (year to date) | ROA (YTD, annualized) | 0.0 |
| `roa_quarterly` | Return on assets (latest quarter) | ROAQ | 0.3 |
| `pretax_roa` | Pretax return on assets | ROAPTX | 0.0 |
| `net_interest_margin` | Net interest margin | NIMY | 0.0 |
| `efficiency_ratio` | Efficiency ratio (costs / revenue) | EEFFR | 0.0 |
| `noninterest_expense_to_assets` | Operating costs / assets | NONIXAY | 0.0 |

## Features: Liquidity & funding

| Column | Plain name | Formula (FDIC field names) | Missing % (labeled rows) |
|---|---|---|---|
| `loans_to_deposits` | Loans / deposits | LNLSDEPR | 0.0 |
| `core_deposits_to_assets` | Core deposits / assets | 100*COREDEP/ASSET | 0.1 |
| `brokered_to_deposits` | Brokered deposits / deposits | 100*BRO/DEP | 1.2 |
| `uninsured_to_deposits` | Uninsured deposits / deposits | 100*DEPUNINS/DEP | 1.0 |
| `cash_to_assets` | Cash / assets | 100*CHBAL/ASSET | 0.0 |
| `securities_to_assets` | Securities / assets | 100*SC/ASSET | 0.0 |
| `other_borrowings_to_assets` | Other borrowings / assets | 100*OTHBRF/ASSET | 0.0 |
| `cost_of_funds` | Cost of funds | INTEXPY | 0.0 |

## Features: Interest-rate risk

| Column | Plain name | Formula (FDIC field names) | Missing % (labeled rows) |
|---|---|---|---|
| `afs_unrealized_to_equity` | Unrealized gain or loss, available-for-sale securities / equity | 100*(SCAF-SCAA)/EQ | 6.0 |
| `htm_unrealized_to_equity` | Unrealized gain or loss, held-to-maturity securities / equity | 100*(SCHF-SCHA)/EQ | 6.0 |

## Features: Loan concentration

| Column | Plain name | Formula (FDIC field names) | Missing % (labeled rows) |
|---|---|---|---|
| `construction_to_loans` | Construction & land loans / loans | 100*LNRECONS/LNLSGR | 1.8 |
| `cre_nonres_to_loans` | Commercial real estate loans / loans | 100*LNRENRES/LNLSGR | 1.8 |
| `multifamily_to_loans` | Apartment (multifamily) loans / loans | 100*LNREMULT/LNLSGR | 1.8 |
| `residential_to_loans` | Home mortgages / loans | 100*LNRERES/LNLSGR | 1.8 |
| `ag_to_loans` | Farm loans / loans | 100*LNAG/LNLSGR | 7.5 |
| `ci_to_loans` | Business (C&I) loans / loans | 100*LNCI/LNLSGR | 1.7 |
| `consumer_to_loans` | Consumer loans / loans | 100*LNCON/LNLSGR | 2.0 |
| `cre_to_capital` | Commercial real estate loans / equity | 100*(LNRECONS+LNRENRES+LNREMULT)/EQ | 0.3 |
| `construction_to_capital` | Construction loans / equity | 100*LNRECONS/EQ | 0.3 |
| `loans_to_assets` | Loans / assets | 100*LNLSNET/ASSET | 0.0 |

## Features: Growth

| Column | Plain name | Formula (FDIC field names) | Missing % (labeled rows) |
|---|---|---|---|
| `asset_growth_yoy` | Asset growth, past year | 100*(ASSET_q/ASSET_q-4 - 1) | 5.0 |
| `loan_growth_yoy` | Loan growth, past year | 100*(LNLSGR_q/LNLSGR_q-4 - 1) | 6.5 |
| `deposit_growth_yoy` | Deposit growth, past year | 100*(DEP_q/DEP_q-4 - 1) | 5.9 |
| `brokered_change_yoy` | Change in brokered deposit share, past year | brokered_to_deposits_q - brokered_to_deposits_q-4 | 6.1 |
| `noncurrent_change_yoy` | Change in problem loans, past year | NCLNLSR_q - NCLNLSR_q-4 | 5.0 |
| `equity_ratio_change_yoy` | Change in equity ratio, past year | EQV_q - EQV_q-4 | 5.0 |
| `roa_change_yoy` | Change in ROA, past year | ROA_q - ROA_q-4 | 5.0 |

## Features: Bank profile

| Column | Plain name | Formula (FDIC field names) | Missing % (labeled rows) |
|---|---|---|---|
| `log_assets` | Bank size | ln(ASSET*1000) | 0.0 |
| `bank_age_years` | Bank age (years) | (quarter end - ESTYMD)/365.25 | 0.0 |
| `subchapter_s` | Subchapter S corporation | SUBCHAPS==1 | 0.0 |
| `community_bank` | Community bank | CB==1 | 0.0 |
| `mutual` | Mutual ownership | MUTUAL==1 | 0.0 |
| `charter_national` | National charter | BKCLASS=='N' | 0.0 |
| `charter_state_member` | State member charter | BKCLASS=='SM' | 0.0 |
| `charter_state_nonmember` | State non-member charter | BKCLASS=='NM' | 0.0 |
| `charter_savings` | Savings institution charter | BKCLASS in {SB, SA, SL} | 0.0 |

## Features: Local & national stress

| Column | Plain name | Formula (FDIC field names) | Missing % (labeled rows) |
|---|---|---|---|
| `state_median_noncurrent` | Typical problem-loan ratio of banks in the same state | median NCLNLSR of banks in the same state, same quarter | 0.0 |
| `state_median_roa` | Typical ROA of banks in the same state | median ROA of banks in the same state, same quarter | 0.0 |
| `state_failures_past_year` | Bank failures in the same state, past year | FDIC failures in the state with FAILDATE in (p-12m, p] | 0.0 |
| `national_failures_past_year` | US bank failures, past year | FDIC failures nationwide with FAILDATE in (p-12m, p] | 0.0 |

## Features: Version 2 additions (each with a stated reason, see README)

| Column | Plain name | Formula (FDIC field names) | Missing % (labeled rows) |
|---|---|---|---|
| `restructured_loans_to_loans` | Restructured (softened) loans / loans | 100 * RSLNLTOT / LNLSGR | 2.0 |
| `unpledged_securities_to_assets` | Unpledged securities / assets | 100 * max(SC - SCPLEDGE, 0) / ASSET | 5.7 |
| `long_term_assets_to_assets` | Assets maturing in 5+ years / assets | 100 * ASSTLT / ASSET | 6.0 |
| `dividends_to_equity` | Dividends paid / equity (annualized) | 100 * EQCDIV * 4 / (quarter number) / EQ (EQCDIV is year to date) | 0.3 |
| `insider_loans_to_equity` | Loans to executives / equity | 100 * LNEXAMT / EQ | 0.3 |
| `unused_commitments_to_assets` | Unused credit lines / assets | 100 * UC / ASSET | 0.0 |
| `other_borrowings_change_yoy` | Change in borrowings share, past year | 100 * (OTHBRF / ASSET) at q minus the same at q-4 (percentage points) | 5.0 |
| `uninsured_change_yoy` | Change in uninsured deposit share, past year | 100 * (DEPUNINS / DEP) at q minus the same at q-4 (percentage points) | 5.9 |

Computed but not used as a model input: `total_rbc_ratio` (RBCRWAJ), because about 40% of banks stop reporting it from 2020 (community bank leverage ratio filers).
