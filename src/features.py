"""Feature engineering shared by the research pipeline AND the live app.

Input: raw FDIC financial rows (one row per bank CERT per report date REPDTE),
amounts in $ thousands, FDIC ratio fields in percent. Every feature uses only
data reported for quarter q or earlier (q-4 for growth rates).
"""
import numpy as np
import pandas as pd

RAW_FIELDS = ["CERT", "REPDTE", "STALP", "BKCLASS", "SPECGRP", "CB", "SUBCHAPS", "MUTUAL", "REGAGNT",
              "ESTYMD", "NUMEMP", "ASSET", "LIAB", "DEP", "DEPDOM", "EQ", "EQTOT", "LNLSNET", "LNLSGR",
              "SC", "SCAA", "SCAF", "SCHA", "SCHF", "CHBAL", "FREPO", "COREDEP", "BRO", "DEPUNINS",
              "DEPINS", "OTHBRF", "ORE", "INTAN", "NAASSET", "P3ASSET", "P9ASSET", "LNRECONS",
              "LNRENRES", "LNREMULT", "LNRERES", "LNAG", "LNCI", "LNCON", "NETINC", "EQV", "RBC1AAJ",
              "RBCRWAJ", "IDT1RWAJR", "NCLNLSR", "NPERFV", "NTLNLSR", "ELNATRY", "LNATRESR",
              "LNRESNCR", "ROA", "ROAQ", "ROAPTX", "NIMY", "EEFFR", "LNLSDEPR", "IDLNCORR",
              "INTEXPY", "NONIXAY",
              # version 2 fields (pulled separately, see config.NEWFIELDS_ARCHIVE)
              "RSLNLTOT", "SCPLEDGE", "ASSTLT", "EQCDIV", "LNEXAMT", "UC"]
NUMERIC = [c for c in RAW_FIELDS if c not in ("CERT", "REPDTE", "STALP", "BKCLASS", "REGAGNT", "ESTYMD")]


def _div(a, b, scale=100.0):
    a = pd.to_numeric(a, errors="coerce")
    b = pd.to_numeric(b, errors="coerce")
    out = scale * a / b.where(b != 0)
    return out.replace([np.inf, -np.inf], np.nan)


def parse_date(s):
    """FDIC dates come as YYYYMMDD in CSV exports and MM/DD/YYYY in some JSON fields."""
    s = s.astype(str).str.replace(r"\.0$", "", regex=True)
    a = pd.to_datetime(s.where(s.str.fullmatch(r"\d{8}")), format="%Y%m%d", errors="coerce")
    b = pd.to_datetime(s.where(s.str.contains("/")), format="%m/%d/%Y", errors="coerce")
    return a.fillna(b)


def prepare_raw(df):
    """Type-clean raw rows and add the quarter key."""
    df = df.copy()
    df["CERT"] = pd.to_numeric(df["CERT"], errors="coerce").astype("Int64")
    df["REPDTE"] = df["REPDTE"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["q"] = pd.PeriodIndex(pd.to_datetime(df["REPDTE"], format="%Y%m%d"), freq="Q")
    for c in NUMERIC:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def bank_level_features(df):
    """Ratios from one quarter plus year-over-year changes (needs the q-4 row)."""
    df = df.copy()
    for c in RAW_FIELDS:  # a field missing from an API response becomes NaN instead of an error
        if c not in df:
            df[c] = np.nan
    f = pd.DataFrame(index=df.index)
    f["equity_to_assets"] = df["EQV"].fillna(_div(df["EQ"], df["ASSET"]))
    f["tangible_equity_ratio"] = _div(df["EQ"] - df["INTAN"].fillna(0), df["ASSET"] - df["INTAN"].fillna(0))
    # zero means "not reported" for these PCA ratios (e.g. banks using the community bank
    # leverage ratio framework since 2020 report no risk-based ratios), so treat <= 0 as missing
    f["leverage_ratio"] = df["RBC1AAJ"].where(df["RBC1AAJ"] > 0)
    f["total_rbc_ratio"] = df["RBCRWAJ"].where(df["RBCRWAJ"] > 0)

    f["noncurrent_loans_ratio"] = df["NCLNLSR"]
    f["nonperforming_assets_ratio"] = df["NPERFV"]
    f["past_due_30_89_to_assets"] = _div(df["P3ASSET"], df["ASSET"])
    f["past_due_90_to_assets"] = _div(df["P9ASSET"], df["ASSET"])
    f["oreo_to_assets"] = _div(df["ORE"], df["ASSET"])
    f["net_chargeoff_ratio"] = df["NTLNLSR"]
    f["provision_to_assets"] = df["ELNATRY"]
    f["reserve_to_loans"] = df["LNATRESR"]
    reserves = df["LNATRESR"] / 100.0 * df["LNLSGR"]
    troubled = df["NAASSET"].fillna(0) + df["P9ASSET"].fillna(0) + df["ORE"].fillna(0)
    f["texas_ratio"] = _div(troubled, df["EQ"] - df["INTAN"].fillna(0) + reserves.fillna(0))

    f["roa"] = df["ROA"]
    f["roa_quarterly"] = df["ROAQ"]
    f["pretax_roa"] = df["ROAPTX"]
    f["net_interest_margin"] = df["NIMY"]
    f["efficiency_ratio"] = df["EEFFR"]
    f["noninterest_expense_to_assets"] = df["NONIXAY"]

    f["loans_to_deposits"] = df["LNLSDEPR"]
    f["core_deposits_to_assets"] = _div(df["COREDEP"], df["ASSET"])
    f["brokered_to_deposits"] = _div(df["BRO"], df["DEP"])
    f["uninsured_to_deposits"] = _div(df["DEPUNINS"], df["DEP"])
    f["cash_to_assets"] = _div(df["CHBAL"], df["ASSET"])
    f["securities_to_assets"] = _div(df["SC"], df["ASSET"])
    f["other_borrowings_to_assets"] = _div(df["OTHBRF"], df["ASSET"])
    f["cost_of_funds"] = df["INTEXPY"]

    f["afs_unrealized_to_equity"] = _div(df["SCAF"] - df["SCAA"], df["EQ"])
    f["htm_unrealized_to_equity"] = _div(df["SCHF"] - df["SCHA"], df["EQ"])

    f["construction_to_loans"] = _div(df["LNRECONS"], df["LNLSGR"])
    f["cre_nonres_to_loans"] = _div(df["LNRENRES"], df["LNLSGR"])
    f["multifamily_to_loans"] = _div(df["LNREMULT"], df["LNLSGR"])
    f["residential_to_loans"] = _div(df["LNRERES"], df["LNLSGR"])
    f["ag_to_loans"] = _div(df["LNAG"], df["LNLSGR"])
    f["ci_to_loans"] = _div(df["LNCI"], df["LNLSGR"])
    f["consumer_to_loans"] = _div(df["LNCON"], df["LNLSGR"])
    f["cre_to_capital"] = _div(df["LNRECONS"].fillna(0) + df["LNRENRES"].fillna(0) + df["LNREMULT"].fillna(0), df["EQ"])
    f["construction_to_capital"] = _div(df["LNRECONS"], df["EQ"])
    f["loans_to_assets"] = _div(df["LNLSNET"], df["ASSET"])

    f["log_assets"] = np.log(df["ASSET"].clip(lower=1) * 1000.0)
    est = parse_date(df["ESTYMD"])
    qend = df["q"].dt.end_time
    f["bank_age_years"] = (qend - est).dt.days / 365.25
    f["subchapter_s"] = (df["SUBCHAPS"] == 1).astype(float)
    f["community_bank"] = (df["CB"] == 1).astype(float)
    f["mutual"] = (df["MUTUAL"] == 1).astype(float)
    bk = df["BKCLASS"].astype(str).str.upper()
    f["charter_national"] = (bk == "N").astype(float)
    f["charter_state_member"] = (bk == "SM").astype(float)
    f["charter_state_nonmember"] = (bk == "NM").astype(float)
    f["charter_savings"] = bk.isin(["SB", "SA", "SL"]).astype(float)

    # year-over-year changes: join the same bank's row from q-4
    key = df[["CERT", "q"]].copy()
    lagc = ["ASSET", "LNLSGR", "DEP", "BRO", "NCLNLSR", "EQV", "ROA", "OTHBRF", "DEPUNINS"]
    lag = df[["CERT", "q"] + lagc].copy()
    lag["q"] = lag["q"] + 4
    lag = lag.rename(columns={c: c + "_l4" for c in lagc})
    m = key.merge(lag, on=["CERT", "q"], how="left")
    m.index = df.index
    f["asset_growth_yoy"] = _div(df["ASSET"], m["ASSET_l4"]) - 100
    f["loan_growth_yoy"] = _div(df["LNLSGR"], m["LNLSGR_l4"]) - 100
    f["deposit_growth_yoy"] = _div(df["DEP"], m["DEP_l4"]) - 100
    f["brokered_change_yoy"] = f["brokered_to_deposits"] - _div(m["BRO_l4"], m["DEP_l4"])
    f["noncurrent_change_yoy"] = df["NCLNLSR"] - m["NCLNLSR_l4"]
    f["equity_ratio_change_yoy"] = df["EQV"] - m["EQV_l4"]
    f["roa_change_yoy"] = df["ROA"] - m["ROA_l4"]

    # version 2 features (see config.EXTRA_V2 for the reason behind each)
    f["restructured_loans_to_loans"] = _div(df["RSLNLTOT"], df["LNLSGR"])
    f["unpledged_securities_to_assets"] = _div((df["SC"] - df["SCPLEDGE"]).clip(lower=0), df["ASSET"])
    f["long_term_assets_to_assets"] = _div(df["ASSTLT"], df["ASSET"])
    f["dividends_to_equity"] = _div(df["EQCDIV"] * 4 / df["q"].dt.quarter, df["EQ"])  # EQCDIV is year to date
    f["insider_loans_to_equity"] = _div(df["LNEXAMT"], df["EQ"])
    f["unused_commitments_to_assets"] = _div(df["UC"], df["ASSET"])
    f["other_borrowings_change_yoy"] = _div(df["OTHBRF"], df["ASSET"]) - _div(m["OTHBRF_l4"], m["ASSET_l4"])
    f["uninsured_change_yoy"] = _div(df["DEPUNINS"], df["DEP"]) - _div(m["DEPUNINS_l4"], m["DEP_l4"])
    return f


def environment_table(raw, failures):
    """State and national stress measures per quarter (known at prediction date p).

    raw: prepared raw rows for ALL banks; failures: DataFrame(CERT, STALP, FAILDATE).
    """
    by_state = (raw.groupby(["q", "STALP"])
                   .agg(state_median_noncurrent=("NCLNLSR", "median"), state_median_roa=("ROA", "median"))
                   .reset_index())
    quarters = sorted(raw["q"].unique())
    states = sorted(raw["STALP"].dropna().unique())
    rows = []
    fd = failures.copy()
    for q in quarters:
        p_end = (q + 1).end_time.normalize()          # prediction date for quarter q
        start = p_end - pd.DateOffset(years=1)
        win = fd[(fd["FAILDATE"] > start) & (fd["FAILDATE"] <= p_end)]
        counts = win.groupby("STALP").size()
        for s in states:
            rows.append({"q": q, "STALP": s, "state_failures_past_year": int(counts.get(s, 0)),
                         "national_failures_past_year": int(len(win))})
    env = pd.DataFrame(rows).merge(by_state, on=["q", "STALP"], how="left")
    return env


def add_environment(raw, feats, env):
    k = raw[["q", "STALP"]].merge(env, on=["q", "STALP"], how="left")
    k.index = raw.index
    for c in ["state_median_noncurrent", "state_median_roa", "state_failures_past_year",
              "national_failures_past_year"]:
        feats[c] = k[c]
    return feats
