"""Fit the app's model (version 2: locked XGBoost settings, 66 features) on every labeled quarter and
package it for the app. Version 1 (58 features) stays the official locked test; see version2.py.

Also scores the latest quarter in the pull (2026Q3) to give the app a peer
distribution and an offline fallback. Run after evaluate.py.
"""
import json

import joblib
import numpy as np
import pandas as pd

from build_panel import load_financials
from config import FEATURES_V2, LAST_LABELED_Q, LIVE_Q, MODELS, PROCESSED, TAB
from features import RAW_FIELDS, prepare_raw
from labels import LABELS
from modeling import Prep, make_model

APP_ART = MODELS.parents[1] / "app" / "artifacts"


def band_of(p, cuts):
    return "Critical" if p >= cuts["critical"] else "High" if p >= cuts["high"] else "Watch" if p >= cuts["watch"] else "Low"


def main():
    APP_ART.mkdir(parents=True, exist_ok=True)
    v1 = json.loads((MODELS / "locked_config.json").read_text())
    cfg = json.loads((MODELS / "version2_config.json").read_text())
    panel = pd.read_parquet(PROCESSED / "banksentinel_panel.parquet")
    q = pd.PeriodIndex(panel["q"], freq="Q")
    train = panel[(q <= LAST_LABELED_Q) & (panel["fail_12m"] >= 0) & ~panel["not_at_risk"]]
    live = panel[(q == LIVE_Q) & ~panel["not_at_risk"]].copy()
    prep = Prep(FEATURES_V2, linear=False).fit(train)
    model = make_model(cfg["model"], cfg["params"])
    model.fit(prep.transform(train), train["fail_12m"].to_numpy())
    pred = model.predict_proba(prep.transform(live))[:, 1]
    live["pred"] = pred
    cuts = cfg["risk_bands_probability_cutoffs"]
    live["band"] = [band_of(p, cuts) for p in pred]
    v1t = pd.read_csv(TAB / "test_metrics.csv")
    v1t = v1t[v1t.model == v1["primary"]["model"]].iloc[0]
    meta = {"model": cfg["model"], "version": 2, "params": cfg["params"], "features": FEATURES_V2, "labels": LABELS,
            "band_cutoffs": cuts, "trained_on_quarters": f"2000Q1-{LAST_LABELED_Q}",
            "training_rows": int(len(train)), "training_failures": int(train["fail_12m"].sum()),
            "latest_quarter_in_bundle": str(LIVE_Q),
            "test_metrics_2015_2025": cfg["test_metrics_2015_2025"], "test_failing_banks": cfg["test_failing_banks"],
            "test_note": "Version 2 was tested after the original lock; version 1 is the official locked test.",
            "v1_locked_test_metrics_2015_2025": {k: (None if pd.isna(v1t[k]) else float(v1t[k])) for k in
                                                 ["ROC_AUC", "PR_AUC", "recall_top2pct", "banks_caught_top2pct",
                                                  "median_lead_days_top2pct"]}}
    joblib.dump({"model": model, "prep": prep, "meta": meta}, APP_ART / "model.joblib")
    from export_portable_model import export   # same model in a format any OS / Python version can load
    export({"model": model, "prep": prep, "meta": meta}, APP_ART)
    (APP_ART / "model_meta.json").write_text(json.dumps(meta, indent=2))
    np.save(APP_ART / "live_score_distribution.npy", np.sort(live["pred"].to_numpy()))

    # environment table (state stress) for the most recent quarters, used for live scoring
    env = pd.read_parquet(PROCESSED / "environment_by_state_quarter.parquet")
    env["q"] = env["q"].astype(str)
    env[env["q"] >= "2025Q1"].to_csv(APP_ART / "environment_recent.csv", index=False)

    # peer medians of every feature at the latest quarter (for the comparison table)
    live[FEATURES_V2].median().rename("peer_median").to_csv(APP_ART / "peer_medians_latest.csv")

    # offline fallback: last 6 quarters of raw call-report fields for banks active in the latest quarter
    raw = prepare_raw(load_financials())
    keep = raw[raw["q"] >= LIVE_Q - 5]
    keep = keep[keep["CERT"].isin(live["CERT"])]
    keep[RAW_FIELDS].to_parquet(APP_ART / "offline_raw_last6q.parquet", index=False)
    names = live[["CERT", "NAME", "CITY", "STALP", "ASSET"]].copy()
    names.to_csv(APP_ART / "offline_bank_names.csv", index=False)

    # out-of-sample backtest cases (test-period failures) for the app's backtest tab
    cases = pd.read_csv(TAB / "v2_test_failed_bank_case_studies.csv")
    cases = cases[["NAME", "STALP", "fail_date", "best_rank_pct", "flagged_top2pct", "lead_days_first_top2pct"]]
    (APP_ART / "backtest_cases.json").write_text(cases.to_json(orient="records"))

    # aggregate view only (no named list in reports)
    summary = live.groupby("band").agg(banks=("CERT", "size"), assets_bn=("ASSET", lambda s: s.sum() / 1e6))
    summary.to_csv(TAB / "latest_quarter_band_summary.csv")
    print(summary)
    print(json.dumps(meta["test_metrics_2015_2025"], indent=2))


if __name__ == "__main__":
    main()
