"""Fraud and hidden-loss signals from the research, tested like every other experiment.

Research basis:
* FDIC (O'Keefe and Yom, CFR working paper 2017-06): about 37% of 1989-2015 failed banks had insider
  abuse or fraud. Two years before failing, fraud banks reported a BETTER condition than other failing
  banks (lower nonperforming loans, more growth), and "income earned but not collected" was the strongest
  signal in 2007-2015. Their reading: fraud banks overstate income and under-report losses.
* Bank accounting research (Beatty and Liao 2014 and later): loan-loss provisions are modelled from
  observable credit risk; what is left over is "discretionary", and under-provisioning hides losses.

Three features, each computed from one quarter's reports (public by the prediction date p):
1. unpaid_interest_vs_peers: income earned but not collected (OAIENC) / assets, divided by the median
   bank's ratio that quarter. Reason: interest booked on loans that are not really paying (or are fake)
   is recorded as income but never arrives as cash, so it piles up. Dividing by the quarter's median
   removes the rate cycle, which moves every bank's accrued interest together.
2. abnormal_provision: the bank's loan-loss provision minus what banks with the same bad-loan trend,
   loan growth, size and loan mix provided that quarter (cross-sectional regression, residual).
   Reason: under-provisioning makes income and capital look better than they are.
1b. unpaid_interest_vs_expected: the same idea, compared only with banks that have a similar loan mix,
   size, margin and securities share (residual of the log ratio that quarter). Reason: farm loans often
   pay interest once a year, so farm lenders carry a lot of accrued interest legitimately.
3. bad_loans_vs_expected: noncurrent loans minus what banks with the same loan mix, growth, size,
   margin and state conditions reported that quarter (residual). Reason: a bank hiding problem loans
   reports fewer of them than similar banks; FDIC found exactly this at fraud banks.

Judged on validation (2011-2014) against version 2; known fraud failures checked descriptively
(training: Orion Bank, FirstCity Bank; test: shown only, no model scored on test years).
Run: python src/fraud_signals.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import EARLY_YEARS, FEATURES_V2, PRED, PROCESSED, VAL_YEARS  # noqa: E402
from modeling import Prep, make_model, metrics, score_rows, train_rows  # noqa: E402
from results_table import paired_diff, record  # noqa: E402
from benford import FRAUD_BANKS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "experiments" / "fraud_signals"
CACHE = OUT / "cache"
OAIENC_RAW = ROOT / "data" / "raw" / "fdic_oaienc_20261215.csv.gz"
RAWP = ROOT / "data" / "interim" / "financials_raw.parquet"
XGB = {"max_depth": 5, "n_estimators": 300}
MIX = ["residential_to_loans", "cre_nonres_to_loans", "construction_to_loans", "ci_to_loans", "consumer_to_loans",
       "ag_to_loans"]
PROV_X = ["noncurrent_change_yoy", "noncurrent_lag4", "loan_growth_yoy", "log_assets", "loans_to_assets"] + MIX
BAD_X = MIX + ["loan_growth_yoy", "log_assets", "loans_to_assets", "net_interest_margin", "state_median_noncurrent",
               "cre_to_capital"]
UNPAID_X = MIX + ["loans_to_assets", "log_assets", "net_interest_margin", "securities_to_assets"]
NEW = ["unpaid_interest_vs_peers", "unpaid_interest_vs_expected", "abnormal_provision", "bad_loans_vs_expected"]
SUSPICIOUS_HIGH = {"unpaid_interest_vs_peers": True, "unpaid_interest_vs_expected": True, "abnormal_provision": False,
                   "bad_loans_vs_expected": False}
VARIANTS = {"v2_plus_unpaid_interest": ["unpaid_interest_vs_peers"],
            "v2_plus_unpaid_interest_adjusted": ["unpaid_interest_vs_expected"], "v2_plus_abnormal_provision": ["abnormal_provision"],
            "v2_plus_bad_loans_vs_expected": ["bad_loans_vs_expected"], "v2_plus_all_three_fraud_signals": ["unpaid_interest_vs_peers", "abnormal_provision", "bad_loans_vs_expected"]}


def cs_residual(df, y, xs, min_rows=200):
    """Per quarter: OLS of y on xs across banks (each column winsorized 1/99 within the quarter); residual."""
    out = pd.Series(np.nan, index=df.index)
    for q, g in df.groupby("q"):
        g = g[[y] + xs].replace([np.inf, -np.inf], np.nan).dropna()
        if len(g) < min_rows:
            continue
        g = g.clip(g.quantile(0.01), g.quantile(0.99), axis=1)
        X = np.column_stack([np.ones(len(g))] + [g[c].to_numpy() for c in xs])
        beta, *_ = np.linalg.lstsq(X, g[y].to_numpy(), rcond=None)
        out.loc[g.index] = g[y].to_numpy() - X @ beta
    return out


def add_features(panel):
    p = panel.copy()
    ai = pd.read_csv(OAIENC_RAW, dtype={"REPDTE": str})
    ai["CERT"] = ai["CERT"].astype(int)
    ai["q"] = pd.PeriodIndex(pd.to_datetime(ai["REPDTE"], format="%Y%m%d"), freq="Q").astype(str)
    raw = pd.read_parquet(RAWP, columns=["CERT", "REPDTE", "ASSET"])
    raw["CERT"] = pd.to_numeric(raw["CERT"]).astype(int)
    raw["ASSET"] = pd.to_numeric(raw["ASSET"], errors="coerce")
    raw["q"] = pd.PeriodIndex(pd.to_datetime(raw["REPDTE"].astype(str), format="%Y%m%d"), freq="Q").astype(str)
    a = raw.merge(ai[["CERT", "q", "OAIENC"]], on=["CERT", "q"], how="left", validate="one_to_one")
    a["ratio"] = 100 * pd.to_numeric(a["OAIENC"], errors="coerce") / a["ASSET"].where(a["ASSET"] > 0)
    a["unpaid_interest_vs_peers"] = a["ratio"] / a.groupby("q")["ratio"].transform("median")
    p = p.merge(a[["CERT", "q", "unpaid_interest_vs_peers"]], on=["CERT", "q"], how="left", validate="one_to_one")
    p = p.merge(a[["CERT", "q", "ratio"]].rename(columns={"ratio": "unpaid_ratio"}), on=["CERT", "q"], how="left",
                validate="one_to_one")
    p["log_unpaid"] = np.log(p["unpaid_ratio"].where(p["unpaid_ratio"] > 0))
    p["unpaid_interest_vs_expected"] = cs_residual(p, "log_unpaid", UNPAID_X)
    p["noncurrent_lag4"] = p["noncurrent_loans_ratio"] - p["noncurrent_change_yoy"]
    p["abnormal_provision"] = cs_residual(p, "provision_to_assets", PROV_X)
    p["bad_loans_vs_expected"] = cs_residual(p, "noncurrent_loans_ratio", BAD_X)
    return p


def walk(panel, feats, years, partition, name, tag):
    fp = CACHE / f"{name}_{tag}.parquet"
    if fp.exists():
        return pd.read_parquet(fp)
    recs = []
    for yr in years:
        t0 = time.time()
        tr, te = train_rows(panel, yr), score_rows(panel, yr, partition)
        prep = Prep(feats, linear=False).fit(tr)
        m = make_model("XGBoost", XGB)
        m.fit(prep.transform(tr), tr["fail_12m"].to_numpy())
        recs.append(te[["CERT", "q", "fail_12m", "days_to_failure"]].assign(
            model=name, year=yr, pred=m.predict_proba(prep.transform(te))[:, 1]))
        print(name, tag, yr, round(time.time() - t0, 1), "s", flush=True)
    out = pd.concat(recs, ignore_index=True)
    out.to_parquet(fp, index=False)
    return out


def suspicious_pct(same, f, v):
    """Share of banks that quarter that look MORE suspicious than this value (lower = more unusual)."""
    s = same[f].dropna()
    return round(100 * float((s > v).mean() if SUSPICIOUS_HIGH[f] else (s < v).mean()), 1)


def fraud_check(p):
    rows = []
    for name, cert, fdate, period in FRAUD_BANKS:
        b = p[(p["CERT"] == cert) & (p["pred_date"] < pd.Timestamp(fdate))].sort_values("q")
        if b.empty:
            continue
        for label, last in (("last report", b.iloc[-1]), ("2 years before", b.iloc[-8] if len(b) >= 8 else None)):
            if last is None:
                continue
            same = p[(p["q"] == last["q"]) & ~p["not_at_risk"]]
            r = {"bank": name, "period": period, "when": label, "report_quarter": last["q"]}
            for f in NEW:
                r[f] = None if pd.isna(last[f]) else round(float(last[f]), 2)
                r[f + "_more_suspicious_pct"] = None if pd.isna(last[f]) else suspicious_pct(same, f, last[f])
            rows.append(r)
    return pd.DataFrame(rows)


def flag_check(p):
    """As a stand-alone red flag: the most unusual 1% of banks each quarter, and their 12-month failure rate
    (training and validation years only)."""
    lab = p[(p["fail_12m"] >= 0) & ~p["not_at_risk"] & p["partition"].isin(["train", "validation"])].copy()
    rows = [{"signal": "all banks", "flagged_rows": len(lab), "failure_rate_pct": round(100 * lab["fail_12m"].mean(), 3)}]
    for f in NEW:
        r = lab.groupby("q")[f].rank(pct=True, ascending=SUSPICIOUS_HIGH[f])
        flagged = lab[r >= 0.99]
        rows.append({"signal": f, "flagged_rows": len(flagged), "failure_rate_pct": round(100 * flagged["fail_12m"].mean(), 3)})
    return pd.DataFrame(rows)


def failing_vs_not(p):
    lab = p[(p["fail_12m"] >= 0) & ~p["not_at_risk"] & p["partition"].isin(["train", "validation"])]
    return lab.groupby(["partition", "fail_12m"])[NEW].median()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    p = add_features(pd.read_parquet(PROCESSED / "banksentinel_panel.parquet"))
    pd.set_option("display.width", 240)
    fv = failing_vs_not(p)
    fv.to_csv(OUT / "fraud_signals_failing_vs_not_train_val.csv")
    print(fv.round(3).to_string())
    fl = flag_check(p)
    fl.to_csv(OUT / "fraud_signals_top1pct_flag_failure_rates.csv", index=False)
    print(fl.to_string(index=False))
    fc = fraud_check(p)
    fc.to_csv(OUT / "fraud_signals_fraud_bank_check.csv", index=False)
    print(fc.to_string(index=False))
    base = {"validation": pd.read_parquet(PRED / "v2_validation_predictions.parquet"),
            "early_2008_2010": pd.read_parquet(PRED / "v2_early_2008_2010_predictions.parquet")}
    rows = []
    desc = {"v2_plus_unpaid_interest": "v2 + interest earned but not collected vs peers (FDIC 2017 fraud signal)",
            "v2_plus_unpaid_interest_adjusted": "v2 + uncollected interest vs banks with a similar loan mix",
            "v2_plus_abnormal_provision": "v2 + abnormal loan-loss provision (vs similar banks that quarter)",
            "v2_plus_bad_loans_vs_expected": "v2 + noncurrent loans vs what similar banks report ('too clean')",
            "v2_plus_all_three_fraud_signals": "v2 + all three fraud signals"}
    for name, extra in VARIANTS.items():
        for tag, years, part in [("validation", VAL_YEARS, "validation"), ("early_2008_2010", EARLY_YEARS, None)]:
            d = walk(p, FEATURES_V2 + extra, years, part, name, tag)
            m, df = metrics(d), paired_diff(d, base[tag])
            rows.append({"split": tag, "variant": name, "ROC_AUC": m["ROC_AUC"], "PR_AUC": m["PR_AUC"],
                         "banks_caught_top2pct": m["banks_caught_top2pct"], "PR_AUC_vs_v2": df["diff"],
                         "CI_low": df["ci_low"], "CI_high": df["ci_high"]})
            if tag == "validation":
                record("Evan", name, desc[name], d)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "fraud_signals_model_results.csv", index=False)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
