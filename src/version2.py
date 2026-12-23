"""Version 2: the locked XGBoost settings with 8 extra call-report features (config.EXTRA_V2).

The 8 features were added after the original lock (results/models/locked_config.json), each for a
stated reason, and judged on validation (2011-2014) first. The locked version 1 test results stay the
official out-of-sample record; version 2 test numbers are reported as "tested after the lock".

Writes results/predictions/v2_*.parquet, results/tables/v2_*.csv and results/models/version2_config.json.
Run after build_panel.py:  python src/version2.py
"""
import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from config import EARLY_YEARS, FEATURES_V2, MODELS, PRED, PROCESSED, SEED, TAB, TEST_YEARS, VAL_YEARS
from evaluate import bands
from modeling import Prep, make_model, metrics, score_rows, train_rows

PARAMS = {"max_depth": 5, "n_estimators": 300}  # the locked version 1 XGBoost settings, unchanged


def walk(panel, years, partition, tag):
    cache = PRED / f"v2_{tag}_predictions.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    recs = []
    for y in years:
        tr, te = train_rows(panel, y), score_rows(panel, y, partition)
        prep = Prep(FEATURES_V2, linear=False).fit(tr)
        model = make_model("XGBoost", PARAMS)
        model.fit(prep.transform(tr), tr["fail_12m"].to_numpy())
        recs.append(te[["CERT", "q", "fail_12m", "days_to_failure", "NAME", "STALP"]].assign(
            model="XGBoost_v2", year=y, pred=model.predict_proba(prep.transform(te))[:, 1]))
        print(f"v2 {tag} {y} done", flush=True)
    df = pd.concat(recs, ignore_index=True)
    df.to_parquet(cache, index=False)
    return df


def paired(a, b, reps=500, seed=SEED):
    """Bank-level bootstrap of the PR-AUC difference a - b, plus a CI for a's own ROC/PR-AUC."""
    m = a.merge(b[["CERT", "q", "pred"]], on=["CERT", "q"], suffixes=("", "_b")).reset_index(drop=True)
    y, s1, s2 = m["fail_12m"].to_numpy(), m["pred"].to_numpy(), m["pred_b"].to_numpy()
    groups = list(m.groupby("CERT").indices.values())
    rng, d = np.random.default_rng(seed), []
    for _ in range(reps):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if y[idx].sum():
            ap = average_precision_score(y[idx], s1[idx])
            d.append((roc_auc_score(y[idx], s1[idx]), ap, ap - average_precision_score(y[idx], s2[idx])))
    d = np.array(d)
    q = lambda x: [round(float(np.quantile(x, 0.025)), 4), round(float(np.quantile(x, 0.975)), 4)]
    return {"ROC_AUC_CI": q(d[:, 0]), "PR_AUC_CI": q(d[:, 1]),
            "PR_AUC_diff": round(float(average_precision_score(y, s1) - average_precision_score(y, s2)), 4),
            "PR_AUC_diff_CI": q(d[:, 2])}


def case_studies(test, panel):
    g = test.copy()
    g["rank_pct"] = 100 * g.groupby("q")["pred"].rank(ascending=False, pct=True)
    fails = panel.drop_duplicates("CERT").set_index("CERT")["fail_date"]
    rows = []
    for cert, d in g[g.fail_12m == 1].groupby("CERT"):
        d = d.sort_values("q")
        hit = d["rank_pct"] <= 2
        rows.append({"CERT": int(cert), "NAME": d["NAME"].iloc[0], "STALP": d["STALP"].iloc[0],
                     "fail_date": str(fails.get(cert))[:10], "quarters_in_window": len(d),
                     "best_rank_pct": round(float(d["rank_pct"].min()), 2), "max_prob": round(float(d["pred"].max()), 4),
                     "rank_pct_by_quarter": "; ".join(f"{q}: top {r:.1f}%" for q, r in zip(d["q"], d["rank_pct"])),
                     "flagged_top2pct": bool(hit.any()),
                     "lead_days_first_top2pct": float(d.loc[hit, "days_to_failure"].max()) if hit.any() else np.nan})
    out = pd.DataFrame(rows).sort_values("fail_date")
    out.to_csv(TAB / "v2_test_failed_bank_case_studies.csv", index=False)
    return out


def main():
    panel = pd.read_parquet(PROCESSED / "banksentinel_panel.parquet")
    val = walk(panel, VAL_YEARS, "validation", "validation")
    test = walk(panel, TEST_YEARS, "test", "test")
    early = walk(panel, EARLY_YEARS, None, "early_2008_2010")

    v1_val = pd.read_parquet(PRED / "validation_predictions.parquet")
    v1_val = v1_val[(v1_val.model == "XGBoost") & (v1_val.cfg == 2)]  # locked settings (depth 5, 300 trees)
    v1_test = pd.read_parquet(PRED / "test_predictions.parquet")
    camel_test = v1_test[v1_test.model == "Benchmark_CAMEL_lite"]
    v1_test = v1_test[v1_test.model == "XGBoost"]
    v1_early = pd.read_parquet(PRED / "early_2008_2010_predictions.parquet")
    v1_early = v1_early[v1_early.model == "XGBoost"]

    keys = ["ROC_AUC", "PR_AUC", "Brier", "recall_top1pct", "recall_top2pct", "recall_top5pct", "precision_top2pct",
            "banks_caught_top2pct", "median_lead_days_top2pct", "failing_banks", "positives", "rows"]
    rows = []
    for split, a, b in [("validation", val, v1_val), ("test", test, v1_test), ("early_2008_2010", early, v1_early)]:
        for name, d in [("XGBoost_v2 (66 features)", a), ("XGBoost_v1_locked (58 features)", b)]:
            m = metrics(d)
            rows.append({"split": split, "model": name, **{k: m[k] for k in keys}})
        rows[-2].update({f"vs_v1_{k}": v for k, v in paired(a, b).items()})
    cmp = pd.DataFrame(rows)
    cv = paired(test, camel_test)
    cmp.loc[(cmp.split == "test") & cmp.model.str.startswith("XGBoost_v2"), "PR_AUC_minus_CAMEL_lite"] = cv["PR_AUC_diff"]
    cmp.loc[(cmp.split == "test") & cmp.model.str.startswith("XGBoost_v2"), "PR_AUC_minus_CAMEL_lite_CI"] = str(cv["PR_AUC_diff_CI"])
    cmp.to_csv(TAB / "v2_vs_v1_metrics.csv", index=False)

    pv = val["pred"]
    cuts = {"critical": float(pv.quantile(0.995)), "high": float(pv.quantile(0.98)), "watch": float(pv.quantile(0.95))}
    band_tab = bands(test, cuts)
    band_tab.to_csv(TAB / "v2_test_risk_bands.csv")
    cases = case_studies(test, panel)

    vt = cmp[(cmp.split == "validation") & cmp.model.str.startswith("XGBoost_v2")].iloc[0]
    tt = cmp[(cmp.split == "test") & cmp.model.str.startswith("XGBoost_v2")].iloc[0]
    cfg = {"version": 2, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "model": "XGBoost", "params": PARAMS, "features": FEATURES_V2,
           "added_features": FEATURES_V2[58:],
           "note": ("Added after the original lock (locked_config.json, 2026-12-14). Features were chosen by "
                    "stated reasons and judged on validation; the test was scored afterwards, so version 2 test "
                    "results are 'tested after the lock'. Version 1 remains the official locked test."),
           "risk_bands_probability_cutoffs": cuts,
           "validation_metrics": {k: float(vt[k]) for k in ("ROC_AUC", "PR_AUC", "recall_top2pct", "banks_caught_top2pct")},
           "test_metrics_2015_2025": {k: (None if pd.isna(tt[k]) else float(tt[k])) for k in
                                      ("ROC_AUC", "PR_AUC", "recall_top2pct", "banks_caught_top2pct", "median_lead_days_top2pct")},
           "test_failing_banks": int(tt["failing_banks"]),
           "validation_predictions_sha256": hashlib.sha256(
               pd.util.hash_pandas_object(val[["CERT", "q", "pred"]], index=False).values.tobytes()).hexdigest()}
    (MODELS / "version2_config.json").write_text(json.dumps(cfg, indent=2))
    pd.set_option("display.width", 220)
    print(cmp[["split", "model", "ROC_AUC", "PR_AUC", "recall_top2pct", "banks_caught_top2pct",
               "median_lead_days_top2pct", "vs_v1_PR_AUC_diff", "vs_v1_PR_AUC_diff_CI"]].round(4).to_string(index=False))
    print(band_tab.round(3).to_string())
    print(cases[["NAME", "fail_date", "best_rank_pct", "flagged_top2pct", "lead_days_first_top2pct"]].to_string(index=False))
    print(json.dumps(cuts))


if __name__ == "__main__":
    main()
