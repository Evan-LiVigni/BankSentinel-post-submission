"""Sebastian's local-economy experiment (team plan, stage 1): state unemployment and house prices from FRED.
Judged on validation (2011-2014) against version 2, plus the 2008-2010 early check for context. The test
years (2015-2025) are NOT scored here: they are scored once, after the team picks version 3.

Features (built by src/fred_features.py, values as known at each prediction date; see its docstring):
  state_unemp_change_1y  1-year change in the state unemployment rate (percentage points)
  state_hpi_change_1y    1-year % change in the state house price index (FHFA)

Reasons (written before any result was looked at):
  * Rising unemployment means borrowers lose income and stop paying: consumer loans, small-business loans
    and mortgages go bad. The economy turns before the loans do, so this should warn earlier than the
    call-report loss measures, and earlier than the state medians of noncurrent loans and ROA already in
    the model, which only move once losses are booked.
  * Falling house prices shrink the collateral behind residential, construction and commercial real estate
    loans, so a default turns into a loss. Most 2008-2012 failures were real-estate lenders in states where
    prices fell hardest (GA, FL, IL, CA, NV, AZ). Call reports do not measure collateral values at all.

Variants (fixed in advance): v2 + unemployment, v2 + house prices, v2 + both. Locked XGBoost settings.
Run: python src/fred_features.py, then python src/sebastian_fred_experiments.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import EARLY_YEARS, FEATURES_V2, PRED, PROCESSED, VAL_YEARS  # noqa: E402
from fred_features import NAMES, add_fred  # noqa: E402
from modeling import Prep, make_model, metrics, score_rows, train_rows  # noqa: E402
from results_table import paired_diff, record  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "experiments" / "sebastian"
CACHE = OUT / "cache"
XGB = {"max_depth": 5, "n_estimators": 300}
UNEMP, HPI = NAMES["unemployment"], NAMES["hpi"]
VARIANTS = {
    "v2_plus_state_unemployment": ([UNEMP], "v2 + 1-yr change in state unemployment rate (FRED, as known at prediction date)"),
    "v2_plus_state_house_prices": ([HPI], "v2 + 1-yr % change in state house prices (FHFA via FRED, as known at prediction date)"),
    "v2_plus_state_macro": ([UNEMP, HPI], "v2 + both state unemployment and house-price changes"),
}
SPLITS = [("validation", VAL_YEARS, "validation"), ("early_2008_2010", EARLY_YEARS, None)]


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
            variant=name, year=yr, pred=m.predict_proba(prep.transform(te))[:, 1]))
        print(name, tag, yr, round(time.time() - t0), "s", flush=True)
    out = pd.concat(recs, ignore_index=True)
    out.to_parquet(fp, index=False)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    raw = pd.read_parquet(PROCESSED / "banksentinel_panel.parquet")
    panel = add_fred(raw)
    assert len(panel) == len(raw), "FRED join changed the number of rows"

    lab = panel[(panel["fail_12m"] >= 0) & ~panel["not_at_risk"]]
    cov = lab.groupby("partition")[[UNEMP, HPI]].apply(lambda x: x.notna().mean()).round(4)
    cov.to_csv(OUT / "fred_coverage_by_partition.csv")
    desc = lab[lab["partition"].isin(["train", "validation"])].groupby(["partition", "fail_12m"])[[UNEMP, HPI]].median()
    desc.to_csv(OUT / "fred_medians_by_outcome.csv")

    ref = {"validation": pd.read_parquet(PRED / "v2_validation_predictions.parquet"),
           "early_2008_2010": pd.read_parquet(PRED / "v2_early_2008_2010_predictions.parquet")}
    rows, calib = [], []
    for name, (extra, desc_txt) in VARIANTS.items():
        for tag, years, part in SPLITS:
            d = walk(panel, FEATURES_V2 + extra, years, part, name, tag)
            m = metrics(d)
            diff = paired_diff(d, ref[tag])
            rows.append({"split": tag, "variant": name, "ROC_AUC": m["ROC_AUC"], "PR_AUC": m["PR_AUC"],
                         "recall_top2pct": m["recall_top2pct"], "banks_caught_top2pct": m["banks_caught_top2pct"],
                         "median_lead_days": m["median_lead_days_top2pct"], "Brier": m["Brier"],
                         "PR_AUC_vs_v2": diff["diff"], "CI_low": diff["ci_low"], "CI_high": diff["ci_high"]})
            for yr, dy in d.groupby("year"):
                calib.append({"split": tag, "variant": name, "year": yr, "expected_failures": dy["pred"].sum(),
                              "actual_failures": int(dy["fail_12m"].sum())})
            if tag == "validation":
                record("Sebastian", name, desc_txt, d)
    for tag, d in ref.items():
        m = metrics(d)
        rows.append({"split": tag, "variant": "version 2 (reference)", "ROC_AUC": m["ROC_AUC"], "PR_AUC": m["PR_AUC"],
                     "recall_top2pct": m["recall_top2pct"], "banks_caught_top2pct": m["banks_caught_top2pct"],
                     "median_lead_days": m["median_lead_days_top2pct"], "Brier": m["Brier"]})
        for yr, dy in d.groupby("year"):
            calib.append({"split": tag, "variant": "version 2 (reference)", "year": yr,
                          "expected_failures": dy["pred"].sum(), "actual_failures": int(dy["fail_12m"].sum())})
    tab = pd.DataFrame(rows).sort_values(["split", "PR_AUC"], ascending=[False, False])
    tab.to_csv(OUT / "fred_results.csv", index=False)
    pd.DataFrame(calib).to_csv(OUT / "fred_expected_vs_actual_by_year.csv", index=False)
    pd.set_option("display.width", 220)
    print(cov.to_string())
    print(desc.round(2).to_string())
    print(tab.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
