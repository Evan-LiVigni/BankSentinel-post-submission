"""Evan's model experiments (team plan, stage 1). Judged on validation (2011-2014) against version 2,
plus the 2008-2010 early check. The test years (2015-2025) are NOT scored here: they are scored once,
after the team picks version 3.

1. run_risk_index = uninsured deposit share x securities losses as a % of equity.
   Reason: a run starts when depositors who are not insured fear losses, and bonds sold in a hurry turn
   paper losses into real ones (what happened at SVB). Either part alone is not enough: uninsured
   deposits at a bank with no bond losses, or bond losses funded by insured deposits, are much safer.
2. rate_risk_exposure = long-term assets share x 1-year rise in the 5-year Treasury yield (pp).
   Reason: assets locked up for 5+ years lose value when rates rise, by roughly how much is locked up
   times how far rates rose. The 5-year yield matches the "5+ years" asset bucket. Treasury yields are
   public the same day and never revised, so the value at the prediction date p is safe to use.

The formula for each was fixed before any result was looked at. The SVB / Signature / First Republic
check below only reports where the run-risk index itself ranked those banks; no model is scored on
test years and nothing is tuned on them.
Run: python src/evan_experiments.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import EARLY_YEARS, FEATURES_V2, PRED, PROCESSED, VAL_YEARS  # noqa: E402
from modeling import Prep, make_model, metrics, score_rows, train_rows  # noqa: E402
from results_table import paired_diff  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "experiments" / "evan"
CACHE = OUT / "cache"
DGS5 = ROOT / "data" / "raw" / "fred_dgs5_quarter_end_20261215.csv"
XGB = {"max_depth": 5, "n_estimators": 300}
VARIANTS = {
    "v2_plus_run_risk": ["run_risk_index"],
    "v2_plus_rate_risk": ["rate_risk_exposure"],
    "v2_plus_both": ["run_risk_index", "rate_risk_exposure"],
}


def add_features(panel):
    p = panel.copy()
    loss = -(p["afs_unrealized_to_equity"].fillna(0) + p["htm_unrealized_to_equity"].fillna(0))
    both_missing = p["afs_unrealized_to_equity"].isna() & p["htm_unrealized_to_equity"].isna()
    p["run_risk_index"] = (p["uninsured_to_deposits"] / 100 * loss.clip(lower=0)).where(~both_missing)
    y = pd.read_csv(DGS5, comment="#")
    y5 = dict(zip(pd.PeriodIndex(y["quarter"], freq="Q"), y["dgs5"]))
    pq = pd.PeriodIndex(p["pred_date"], freq="Q")  # p is a quarter end; use the yield at that quarter's end
    now = pd.Series([y5.get(x, np.nan) for x in pq], index=p.index)
    then = pd.Series([y5.get(x - 4, np.nan) for x in pq], index=p.index)
    p["rate_change_5y_1yr"] = now - then
    p["rate_risk_exposure"] = p["long_term_assets_to_assets"] * p["rate_change_5y_1yr"] / 100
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


def run_bank_check(p):
    """Where did the (fixed) run-risk index rank the 2023 run failures, at their last usable report?"""
    banks = {24735: "Silicon Valley Bank", 57053: "Signature Bank", 59017: "First Republic Bank"}
    rows = []
    for cert, name in banks.items():
        b = p[(p["CERT"] == cert) & p["fail_date"].notna() & (p["pred_date"] < p["fail_date"])].sort_values("q")
        if b.empty:
            continue
        last = b.iloc[-1]
        same_q = p[(p["q"] == last["q"]) & ~p["not_at_risk"]]
        pct = 100 * (same_q["run_risk_index"] > last["run_risk_index"]).mean()
        rows.append({"bank": name, "report_quarter": last["q"], "uninsured_share_pct": round(last["uninsured_to_deposits"], 1),
                     "securities_loss_pct_of_equity": round(-(np.nan_to_num(last["afs_unrealized_to_equity"]) +
                                                              np.nan_to_num(last["htm_unrealized_to_equity"])), 1),
                     "run_risk_index": round(last["run_risk_index"], 1),
                     "riskiest_pct_of_banks_that_quarter": round(pct, 2),
                     "banks_that_quarter": int(len(same_q))})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    panel = add_features(pd.read_parquet(PROCESSED / "banksentinel_panel.parquet"))
    lab = panel[(panel["fail_12m"] >= 0) & ~panel["not_at_risk"] & panel["partition"].isin(["train", "validation"])]
    desc = lab.groupby(["partition", "fail_12m"])[["run_risk_index", "rate_risk_exposure"]].median()
    desc.to_csv(OUT / "new_feature_medians_by_outcome.csv")
    print(desc.round(3).to_string())

    base = {"validation": pd.read_parquet(PRED / "v2_validation_predictions.parquet"),
            "early_2008_2010": pd.read_parquet(PRED / "v2_early_2008_2010_predictions.parquet")}
    rows = []
    for name, extra in VARIANTS.items():
        for tag, years, part in [("validation", VAL_YEARS, "validation"), ("early_2008_2010", EARLY_YEARS, None)]:
            d = walk(panel, FEATURES_V2 + extra, years, part, name, tag)
            m = metrics(d)
            diff = paired_diff(d, base[tag])
            rows.append({"split": tag, "variant": name, "ROC_AUC": m["ROC_AUC"], "PR_AUC": m["PR_AUC"],
                         "recall_top2pct": m["recall_top2pct"], "banks_caught_top2pct": m["banks_caught_top2pct"],
                         "PR_AUC_vs_v2": diff["diff"], "CI_low": diff["ci_low"], "CI_high": diff["ci_high"]})
    for tag, d in base.items():
        m = metrics(d)
        rows.append({"split": tag, "variant": "version 2 (reference)", "ROC_AUC": m["ROC_AUC"], "PR_AUC": m["PR_AUC"],
                     "recall_top2pct": m["recall_top2pct"], "banks_caught_top2pct": m["banks_caught_top2pct"]})
    tab = pd.DataFrame(rows).sort_values(["split", "PR_AUC"], ascending=[False, False])
    tab.to_csv(OUT / "evan_feature_results.csv", index=False)
    chk = run_bank_check(panel)
    chk.to_csv(OUT / "run_risk_2023_bank_check.csv", index=False)
    pd.set_option("display.width", 220)
    print(tab.round(4).to_string(index=False))
    print(chk.to_string(index=False))


if __name__ == "__main__":
    main()
