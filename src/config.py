"""BankSentinel configuration: paths, timing rules, splits and feature lists."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FDIC_RAW = RAW / "fdic_raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIG, TAB, PRED, MODELS = (RESULTS / d for d in ("figures", "tables", "predictions", "models"))
REPORTS = ROOT / "reports"
for _p in (RAW, INTERIM, PROCESSED, FIG, TAB, PRED, MODELS, REPORTS):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42
N_JOBS = 2

SOURCE = "FDIC BankFind Suite API (https://api.fdic.gov/banks/)"
RAW_ARCHIVE = "fdic_raw_20261214.tar.gz"          # main pull (CSV pages)
RAW_FIX_ARCHIVE = "fdic_raw_fix_20261214.tar.gz"  # clean re-pull: institutions + 5 quarters with >10,000 banks + API fixtures
FDIC_FIX = RAW / "fdic_raw_fix"
NEWFIELDS_ARCHIVE = RAW / "fdic_newfields_20261215.csv.gz"  # 6 extra call-report fields for version 2

# ------------------------------------------------------------------ timing
# A call report for quarter-end q is filed about 30 days later and published by
# the FDIC after processing. To be conservative we assume the numbers for
# quarter q can only be used at the END of the following quarter:
#     prediction date p = end of quarter (q + 1)
# The target asks whether the bank fails in the 12 months after p.
PUB_LAG_Q = 1
HORIZON_Q = 4
FIRST_Q = pd.Period("2000Q1", "Q")        # first feature quarter used (1999Q4 only feeds lags)
LAST_LABELED_Q = pd.Period("2025Q2", "Q")  # p = 2025-09-30, window ends 2026-09-30 (complete)
LIVE_Q = pd.Period("2026Q3", "Q")          # latest quarter in the pull; scored for the watchlist

# ------------------------------------------------------------------ splits
# Rows are assigned by report quarter q. A model refit at the start of year Y
# trains only on rows whose 12-month outcome was already known when the first
# row of year Y is scored: q_train <= (Y-1)Q1.
TRAIN_END_Y = 2010
VAL_YEARS = [2011, 2012, 2013, 2014]
TEST_YEARS = list(range(2015, 2026))      # 2025 = Q1..Q2 only (labels complete)
EARLY_YEARS = [2008, 2009, 2010]          # extra out-of-sample check (pre-validation)

BOOT_REPS = 1000

# ------------------------------------------------------------------ features
# total_rbc_ratio is computed but NOT used as a model input: from 2020 about 40% of banks
# (community bank leverage ratio filers) stop reporting it, a structural break the model
# never saw in training. Capital is covered by the three ratios below.
CAPITAL = ["equity_to_assets", "tangible_equity_ratio", "leverage_ratio"]
ASSET_QUALITY = ["noncurrent_loans_ratio", "nonperforming_assets_ratio", "past_due_30_89_to_assets",
                 "past_due_90_to_assets", "oreo_to_assets", "net_chargeoff_ratio",
                 "provision_to_assets", "reserve_to_loans", "texas_ratio"]
EARNINGS = ["roa", "roa_quarterly", "pretax_roa", "net_interest_margin", "efficiency_ratio",
            "noninterest_expense_to_assets"]
LIQUIDITY = ["loans_to_deposits", "core_deposits_to_assets", "brokered_to_deposits",
             "uninsured_to_deposits", "cash_to_assets", "securities_to_assets",
             "other_borrowings_to_assets", "cost_of_funds"]
RATE_RISK = ["afs_unrealized_to_equity", "htm_unrealized_to_equity"]
CONCENTRATION = ["construction_to_loans", "cre_nonres_to_loans", "multifamily_to_loans",
                 "residential_to_loans", "ag_to_loans", "ci_to_loans", "consumer_to_loans",
                 "cre_to_capital", "construction_to_capital", "loans_to_assets"]
GROWTH = ["asset_growth_yoy", "loan_growth_yoy", "deposit_growth_yoy",
          "brokered_change_yoy", "noncurrent_change_yoy", "equity_ratio_change_yoy",
          "roa_change_yoy"]
PROFILE = ["log_assets", "bank_age_years", "subchapter_s", "community_bank", "mutual",
           "charter_national", "charter_state_member", "charter_state_nonmember", "charter_savings"]
ENVIRONMENT = ["state_median_noncurrent", "state_median_roa", "state_failures_past_year",
               "national_failures_past_year"]

FEATURES = CAPITAL + ASSET_QUALITY + EARNINGS + LIQUIDITY + RATE_RISK + CONCENTRATION + GROWTH + PROFILE + ENVIRONMENT

# Version 2 (added after the original lock; each has a stated reason, see README):
EXTRA_V2 = [
    "restructured_loans_to_loans",     # softened loans are not counted as late: hidden problem loans
    "unpledged_securities_to_assets",  # pledged bonds cannot be sold in a run: the real cash cushion
    "long_term_assets_to_assets",      # assets locked up 5+ years: rate risk before losses show
    "dividends_to_equity",             # capital paid out can no longer absorb losses
    "insider_loans_to_equity",         # lending to the bank's own executives: insider abuse risk
    "unused_commitments_to_assets",    # customers draw credit lines in bad times, draining cash
    "other_borrowings_change_yoy",     # banks losing deposits replace them with borrowed money
    "uninsured_change_yoy",            # large uninsured depositors leave first
]
FEATURES_V2 = FEATURES + EXTRA_V2
FEATURE_GROUPS = {"Capital": CAPITAL, "Asset quality": ASSET_QUALITY, "Earnings": EARNINGS,
                  "Liquidity & funding": LIQUIDITY, "Interest-rate risk": RATE_RISK,
                  "Loan concentration": CONCENTRATION, "Growth": GROWTH, "Bank profile": PROFILE,
                  "Local & national stress": ENVIRONMENT}

# simple benchmark a bank examiner would recognize
BENCHMARK_FEATURES = ["leverage_ratio", "noncurrent_loans_ratio", "roa"]
