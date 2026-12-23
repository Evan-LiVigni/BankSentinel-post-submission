"""Write data/processed/data_dictionary.md describing every panel column."""
import pandas as pd

from config import EXTRA_V2, FEATURE_GROUPS, PROCESSED
from labels import LABELS

FORMULA = {
    "equity_to_assets": "EQV (equity capital / total assets, %)", "tangible_equity_ratio": "100*(EQ-INTAN)/(ASSET-INTAN)",
    "leverage_ratio": "RBC1AAJ (Tier 1 leverage ratio, PCA); values <= 0 treated as not reported",
    "noncurrent_loans_ratio": "NCLNLSR", "nonperforming_assets_ratio": "NPERFV",
    "past_due_30_89_to_assets": "100*P3ASSET/ASSET", "past_due_90_to_assets": "100*P9ASSET/ASSET",
    "oreo_to_assets": "100*ORE/ASSET", "net_chargeoff_ratio": "NTLNLSR (YTD, annualized)",
    "provision_to_assets": "ELNATRY", "reserve_to_loans": "LNATRESR",
    "texas_ratio": "100*(NAASSET+P9ASSET+ORE)/(EQ-INTAN+LNATRESR/100*LNLSGR)",
    "roa": "ROA (YTD, annualized)", "roa_quarterly": "ROAQ", "pretax_roa": "ROAPTX", "net_interest_margin": "NIMY",
    "efficiency_ratio": "EEFFR", "noninterest_expense_to_assets": "NONIXAY", "loans_to_deposits": "LNLSDEPR",
    "core_deposits_to_assets": "100*COREDEP/ASSET", "brokered_to_deposits": "100*BRO/DEP",
    "uninsured_to_deposits": "100*DEPUNINS/DEP", "cash_to_assets": "100*CHBAL/ASSET", "securities_to_assets": "100*SC/ASSET",
    "other_borrowings_to_assets": "100*OTHBRF/ASSET", "cost_of_funds": "INTEXPY",
    "afs_unrealized_to_equity": "100*(SCAF-SCAA)/EQ", "htm_unrealized_to_equity": "100*(SCHF-SCHA)/EQ",
    "construction_to_loans": "100*LNRECONS/LNLSGR", "cre_nonres_to_loans": "100*LNRENRES/LNLSGR",
    "multifamily_to_loans": "100*LNREMULT/LNLSGR", "residential_to_loans": "100*LNRERES/LNLSGR",
    "ag_to_loans": "100*LNAG/LNLSGR", "ci_to_loans": "100*LNCI/LNLSGR", "consumer_to_loans": "100*LNCON/LNLSGR",
    "cre_to_capital": "100*(LNRECONS+LNRENRES+LNREMULT)/EQ", "construction_to_capital": "100*LNRECONS/EQ",
    "loans_to_assets": "100*LNLSNET/ASSET", "asset_growth_yoy": "100*(ASSET_q/ASSET_q-4 - 1)",
    "loan_growth_yoy": "100*(LNLSGR_q/LNLSGR_q-4 - 1)", "deposit_growth_yoy": "100*(DEP_q/DEP_q-4 - 1)",
    "brokered_change_yoy": "brokered_to_deposits_q - brokered_to_deposits_q-4", "noncurrent_change_yoy": "NCLNLSR_q - NCLNLSR_q-4",
    "equity_ratio_change_yoy": "EQV_q - EQV_q-4", "roa_change_yoy": "ROA_q - ROA_q-4", "log_assets": "ln(ASSET*1000)",
    "bank_age_years": "(quarter end - ESTYMD)/365.25", "subchapter_s": "SUBCHAPS==1", "community_bank": "CB==1",
    "mutual": "MUTUAL==1", "charter_national": "BKCLASS=='N'", "charter_state_member": "BKCLASS=='SM'",
    "charter_state_nonmember": "BKCLASS=='NM'", "charter_savings": "BKCLASS in {SB, SA, SL}",
    "state_median_noncurrent": "median NCLNLSR of banks in the same state, same quarter",
    "state_median_roa": "median ROA of banks in the same state, same quarter",
    "state_failures_past_year": "FDIC failures in the state with FAILDATE in (p-12m, p]",
    "national_failures_past_year": "FDIC failures nationwide with FAILDATE in (p-12m, p]",
}
FORMULA.update({
    "restructured_loans_to_loans": "100 * RSLNLTOT / LNLSGR",
    "unpledged_securities_to_assets": "100 * max(SC - SCPLEDGE, 0) / ASSET",
    "long_term_assets_to_assets": "100 * ASSTLT / ASSET",
    "dividends_to_equity": "100 * EQCDIV * 4 / (quarter number) / EQ (EQCDIV is year to date)",
    "insider_loans_to_equity": "100 * LNEXAMT / EQ",
    "unused_commitments_to_assets": "100 * UC / ASSET",
    "other_borrowings_change_yoy": "100 * (OTHBRF / ASSET) at q minus the same at q-4 (percentage points)",
    "uninsured_change_yoy": "100 * (DEPUNINS / DEP) at q minus the same at q-4 (percentage points)",
})
META = [("CERT", "FDIC certificate number (bank ID)"), ("REPDTE", "call report date (quarter end)"),
        ("q", "report quarter"), ("STALP", "state"), ("BKCLASS", "charter class"), ("ASSET", "total assets, $000"),
        ("NAME", "institution name (FDIC institutions file)"), ("CITY", "city"),
        ("pred_date", "date the row can be used: end of the quarter after q"),
        ("window_end", "pred_date + 12 months"), ("fail_date", "FDIC failure date (RESTYPE = FAILURE), if any"),
        ("not_at_risk", "bank failed or closed on or before pred_date; excluded from modeling"),
        ("fail_12m", "TARGET: 1 if the bank fails in (pred_date, pred_date + 12 months]; -1 = not yet known"),
        ("days_to_failure", "days from pred_date to failure, for positive rows"),
        ("partition", "train (2000-2010), validation (2011-2014), test (2015-2025Q2), live_unlabeled (2025Q3-2026Q3)")]


def main():
    p = pd.read_parquet(PROCESSED / "banksentinel_panel.parquet")
    lab = p[(p.fail_12m >= 0) & ~p.not_at_risk]
    lines = ["# BankSentinel panel data dictionary", "",
             "One row = one FDIC-insured institution (CERT) at one call-report quarter, 2000Q1-2026Q3. "
             "Source: FDIC BankFind Suite API (financials, failures, institutions). Amounts in $ thousands; ratios in percent.", "",
             "## Identifiers, timing and target", "", "| Column | Meaning |", "|---|---|"]
    lines += [f"| `{c}` | {m} |" for c, m in META]
    for group, cols in {**FEATURE_GROUPS, "Version 2 additions (each with a stated reason, see README)": EXTRA_V2}.items():
        lines += ["", f"## Features: {group}", "", "| Column | Plain name | Formula (FDIC field names) | Missing % (labeled rows) |", "|---|---|---|---|"]
        for c in cols:
            lines.append(f"| `{c}` | {LABELS[c]} | {FORMULA[c]} | {100 * lab[c].isna().mean():.1f} |")
    lines += ["", "Computed but not used as a model input: `total_rbc_ratio` (RBCRWAJ), because about 40% of banks stop "
              "reporting it from 2020 (community bank leverage ratio filers)."]
    (PROCESSED / "data_dictionary.md").write_text("\n".join(lines) + "\n")
    print("data dictionary written")


if __name__ == "__main__":
    main()
