"""Sebastian's model experiments (team plan, stage 1). Judged on validation (2011-2014) against version 2,
plus the 2008-2010 early check for context. The test years (2015-2025) are NOT scored here: they are scored
once, after the team picks version 3.

Every variant below was fixed before any result was looked at. All use the locked XGBoost settings
(max_depth 5, 300 trees) and the version 2 features, and change one thing only.

1. Dropping features that barely matter (drop_bottom_10 / _20 / _33)
   Reason: features the model hardly uses add noise and make the app's explanations longer without
   adding warning signal. A smaller model is easier to explain and to keep running in the app.
   Leakage control: which features to drop is decided INSIDE each walk-forward year, from training rows
   only. For validation year Y the version 2 model is fit on the training rows (report quarter up to
   (Y-1)Q1), its mean |SHAP contribution| is measured on those same training rows (the same SHAP method as
   src/importance.py), the bottom k features are removed and the model is refit on the same rows.
   No validation or test score is used to choose features (results/experiments/new_features/
   importance_with_new_features.csv has validation and test columns, so it is deliberately NOT used).
   k = 10, 20 and 33 (33 = half of the 66 features).

2. More weight on recent years (recency_hl_3y / _5y / _10y)
   Reason: banking changes over time (rules, products, funding), so recent years may describe current
   failures better than 2000-2005.
   Method: each training row gets weight 0.5 ** (age / half-life), where age is the number of years
   between its report quarter and the newest training quarter. Weights are rescaled to average 1 so
   that min_child_weight means the same as in version 2. Half-lives of 3, 5 and 10 years.
   Known risk: for 2011-2014 the newest training years are the 2008-2010 crisis, so recency weighting
   mostly gives the crisis more weight. Expected vs actual failures are reported per year to check
   whether the raw probabilities run high.

Run: python src/sebastian_experiments.py   (needs data/processed/banksentinel_panel.parquet from
python src/build_panel.py). Fits are cached in results/experiments/sebastian/cache/ (ignored by git).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import EARLY_YEARS, FEATURE_GROUPS, EXTRA_V2, FEATURES_V2, PRED, PROCESSED, VAL_YEARS  # noqa: E402
from modeling import Prep, make_model, metrics, score_rows, train_rows  # noqa: E402
from results_table import paired_diff, record  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "experiments" / "sebastian"
CACHE = OUT / "cache"
XGB = {"max_depth": 5, "n_estimators": 300}
DROP_K = [10, 20, 33]
HALF_LIVES = [3, 5, 10]
SPLITS = [("validation", VAL_YEARS, "validation"), ("early_2008_2010", EARLY_YEARS, None)]
KEEP = ["CERT", "q", "fail_12m", "days_to_failure"]


def fit(tr, feats, weight=None):
    prep = Prep(feats, linear=False).fit(tr)
    m = make_model("XGBoost", XGB)
    m.fit(prep.transform(tr), tr["fail_12m"].to_numpy(), sample_weight=weight)
    return prep, m


def train_importance(prep, model, tr):
    """Mean |SHAP contribution| of each feature on the training rows (same method as src/importance.py)."""
    c = model.get_booster().predict(xgb.DMatrix(prep.transform(tr)), pred_contribs=True)[:, :-1]
    return pd.Series(np.abs(c).mean(0), index=prep.names()).sort_values()


def recency_weight(tr, half_life):
    q = pd.PeriodIndex(tr["q"], freq="Q")
    newest = q.max()
    age_years = np.array([(newest - x).n for x in q]) / 4.0
    w = 0.5 ** (age_years / half_life)
    return w / w.mean()


def run_year(panel, yr, partition):
    """All variants for one walk-forward year. Returns predictions per variant and the drop lists."""
    tr, te = train_rows(panel, yr), score_rows(panel, yr, partition)
    base = te[KEEP].assign(year=yr)
    preds, drops = {}, []
    prep, m = fit(tr, FEATURES_V2)
    preds["v2_rerun"] = base.assign(pred=m.predict_proba(prep.transform(te))[:, 1])
    imp = train_importance(prep, m, tr)
    for k in DROP_K:
        dropped = list(imp.index[:k])
        feats = [f for f in FEATURES_V2 if f not in dropped]
        p2, m2 = fit(tr, feats)
        preds[f"drop_bottom_{k}"] = base.assign(pred=m2.predict_proba(p2.transform(te))[:, 1])
        drops += [{"year": yr, "k": k, "feature": f, "train_importance": float(imp[f]),
                   "train_rank_from_bottom": i + 1} for i, f in enumerate(dropped)]
    for hl in HALF_LIVES:
        p3, m3 = fit(tr, FEATURES_V2, recency_weight(tr, hl))
        preds[f"recency_hl_{hl}y"] = base.assign(pred=m3.predict_proba(p3.transform(te))[:, 1])
    imp_tab = imp.rename("train_importance").reset_index().rename(columns={"index": "feature"}).assign(year=yr)
    return preds, pd.DataFrame(drops), imp_tab


def run_split(panel, tag, years, partition):
    fp = CACHE / f"{tag}.parquet"
    if fp.exists():
        return pd.read_parquet(fp), pd.read_parquet(CACHE / f"{tag}_drops.parquet"), pd.read_parquet(CACHE / f"{tag}_imp.parquet")
    P, D, I = [], [], []
    for yr in years:
        t0 = time.time()
        preds, drops, imp = run_year(panel, yr, partition)
        P += [d.assign(variant=v) for v, d in preds.items()]
        D.append(drops)
        I.append(imp)
        print(tag, yr, round(time.time() - t0), "s", flush=True)
    P, D, I = pd.concat(P, ignore_index=True), pd.concat(D, ignore_index=True), pd.concat(I, ignore_index=True)
    P.to_parquet(fp, index=False)
    D.to_parquet(CACHE / f"{tag}_drops.parquet", index=False)
    I.to_parquet(CACHE / f"{tag}_imp.parquet", index=False)
    return P, D, I


DESCRIPTIONS = {
    "drop_bottom_10": "v2 minus the 10 least-used features (chosen each year from training rows only)",
    "drop_bottom_20": "v2 minus the 20 least-used features (chosen each year from training rows only)",
    "drop_bottom_33": "v2 minus the 33 least-used features, half (chosen each year from training rows only)",
    "recency_hl_3y": "v2 with recent years weighted more, half-life 3 years",
    "recency_hl_5y": "v2 with recent years weighted more, half-life 5 years",
    "recency_hl_10y": "v2 with recent years weighted more, half-life 10 years",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(PROCESSED / "banksentinel_panel.parquet")
    ref = {"validation": pd.read_parquet(PRED / "v2_validation_predictions.parquet"),
           "early_2008_2010": pd.read_parquet(PRED / "v2_early_2008_2010_predictions.parquet")}
    rows, calib, all_drops, all_imp = [], [], [], []
    for tag, years, part in SPLITS:
        P, D, I = run_split(panel, tag, years, part)
        all_drops.append(D.assign(split=tag))
        all_imp.append(I.assign(split=tag))
        # sanity check: the re-run of version 2 must match the stored version 2 predictions
        chk = P[P.variant == "v2_rerun"].merge(ref[tag][["CERT", "q", "pred"]], on=["CERT", "q"])
        gap = float(np.abs(chk["pred_x"] - chk["pred_y"]).max())
        assert len(chk) == len(ref[tag]) and gap < 1e-6, f"v2 re-run does not match stored v2 ({tag}): {gap}"
        for v, d in P.groupby("variant"):
            m = metrics(d)
            diff = paired_diff(d, ref[tag]) if v != "v2_rerun" else {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}
            rows.append({"split": tag, "variant": v, "ROC_AUC": m["ROC_AUC"], "PR_AUC": m["PR_AUC"],
                         "recall_top2pct": m["recall_top2pct"], "banks_caught_top2pct": m["banks_caught_top2pct"],
                         "median_lead_days": m["median_lead_days_top2pct"], "Brier": m["Brier"],
                         "PR_AUC_vs_v2": diff["diff"], "CI_low": diff["ci_low"], "CI_high": diff["ci_high"]})
            for yr, dy in d.groupby("year"):
                calib.append({"split": tag, "variant": v, "year": yr, "expected_failures": dy["pred"].sum(),
                              "actual_failures": int(dy["fail_12m"].sum())})
            if tag == "validation" and v != "v2_rerun":
                record("Sebastian", v, DESCRIPTIONS[v], d)
    tab = pd.DataFrame(rows).sort_values(["split", "PR_AUC"], ascending=[False, False])
    tab.to_csv(OUT / "sebastian_results.csv", index=False)
    cal = pd.DataFrame(calib)
    cal.to_csv(OUT / "expected_vs_actual_by_year.csv", index=False)

    # which features were dropped, and how often (validation years)
    D = pd.concat(all_drops)
    grp = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs} | {f: "Version 2 extra" for f in EXTRA_V2}
    dv = D[D.split == "validation"]
    freq = (dv.groupby(["k", "feature"]).size().rename("years_dropped").reset_index()
              .assign(group=lambda x: x.feature.map(grp)).sort_values(["k", "years_dropped", "feature"], ascending=[True, False, True]))
    freq.to_csv(OUT / "dropped_features_validation.csv", index=False)
    I = pd.concat(all_imp)
    I.to_csv(OUT / "train_importance_by_year.csv", index=False)

    pd.set_option("display.width", 220)
    print(tab.round(4).to_string(index=False))
    print(cal.pivot_table(index=["split", "variant"], columns="year", values="expected_failures").round(0).to_string())
    print(cal[cal.variant == "v2_rerun"][["split", "year", "actual_failures"]].to_string(index=False))
    print(freq[freq.k == 10].to_string(index=False))


if __name__ == "__main__":
    main()
