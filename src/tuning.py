"""Visible tuning on the validation years (2011-2014), version 2 features (66).

The original lock used a small grid (XGBoost depth 3/5 x 300/600 trees; Random Forest depth 8/12).
This widens it so the choice is visible and checked, as the course asks:
  XGBoost:       depth 3, 4, 5, 6, 8  x  150, 300, 600 trees (learning rate 0.05)
  Random Forest: depth 8 x 150 and 300 trees, depth 12 x 300 trees (min leaf 20)
  Direction rules: XGBoost (depth 5, 300 trees) forced to treat more capital or profit as lower risk and more
                   bad loans as higher risk (monotone constraints), which keeps explanations sensible.
  Blend:         average of XGBoost and logistic regression probabilities (same 66 features).
Rule, fixed before running: a setting replaces version 2's (XGBoost depth 5, 300 trees) only if its
validation PR-AUC is clearly higher (bank-level bootstrap 95% interval above zero). The test years are not used.
Run: python src/tuning.py
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FEATURES_V2, FIG, PRED, PROCESSED, VAL_YEARS  # noqa: E402
from modeling import Prep, make_model, metrics, score_rows, train_rows  # noqa: E402
from results_table import paired_diff, record  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "experiments" / "tuning"
CACHE = OUT / "cache"
XGB_GRID = [{"max_depth": d, "n_estimators": n} for d in (3, 4, 5, 6, 8) for n in (150, 300, 600)]
RF_GRID = [{"max_depth": 8, "n_estimators": 150, "min_samples_leaf": 20},   # Random Forest is slow on a laptop,
           {"max_depth": 8, "n_estimators": 300, "min_samples_leaf": 20},   # so three settings; the original lock
           {"max_depth": 12, "n_estimators": 300, "min_samples_leaf": 20}]  # also tried depth 8 and 12 (58 inputs)
DIRECTION = {"equity_to_assets": -1, "tangible_equity_ratio": -1, "leverage_ratio": -1, "roa": -1, "pretax_roa": -1,
             "noncurrent_loans_ratio": 1, "nonperforming_assets_ratio": 1, "texas_ratio": 1, "past_due_30_89_to_assets": 1}


def tag(fam, p):
    return fam + "_" + "_".join(f"{k}{v}" for k, v in p.items() if k != "monotone_constraints")


def walk(panel, fam, params, name):
    fp = CACHE / f"{name}.parquet"
    if fp.exists():
        return pd.read_parquet(fp)
    recs, t0 = [], time.time()
    for yr in VAL_YEARS:
        tr, te = train_rows(panel, yr), score_rows(panel, yr, "validation")
        prep = Prep(FEATURES_V2, linear=(fam == "Logistic")).fit(tr)
        m = make_model(fam, params)
        m.fit(prep.transform(tr), tr["fail_12m"].to_numpy())
        recs.append(te[["CERT", "q", "fail_12m", "days_to_failure"]].assign(
            model=name, year=yr, pred=m.predict_proba(prep.transform(te))[:, 1]))
    out = pd.concat(recs, ignore_index=True)
    out.to_parquet(fp, index=False)
    print(name, round(time.time() - t0), "s", flush=True)
    return out


def row(name, d, v2):
    m, diff = metrics(d), paired_diff(d, v2)
    return {"setting": name, "PR_AUC": m["PR_AUC"], "ROC_AUC": m["ROC_AUC"], "recall_top2pct": m["recall_top2pct"],
            "banks_caught_top2pct": m["banks_caught_top2pct"], "PR_AUC_vs_v2": diff["diff"], "CI_low": diff["ci_low"],
            "CI_high": diff["ci_high"]}


def heatmap(df, rows, cols, title, path):
    piv = df.pivot(index=rows, columns=cols, values="PR_AUC")
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    im = ax.imshow(piv.to_numpy(), cmap="Blues", vmin=np.nanmin(piv.to_numpy()) - 0.01, vmax=np.nanmax(piv.to_numpy()))
    ax.set_xticks(range(len(piv.columns)), [str(c) for c in piv.columns])
    ax.set_yticks(range(len(piv.index)), [str(i) for i in piv.index])
    ax.set_xlabel("Number of trees")
    ax.set_ylabel("Tree depth")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=10,
                    color="white" if v > np.nanmean(piv.to_numpy()) else "#1b1f24")
    ax.set_title(title, fontsize=11)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Validation PR-AUC")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(PROCESSED / "banksentinel_panel.parquet")
    v2 = pd.read_parquet(PRED / "v2_validation_predictions.parquet")

    xrows = []
    for p in XGB_GRID:
        name = tag("XGBoost", p)
        d = v2 if p == {"max_depth": 5, "n_estimators": 300} else walk(panel, "XGBoost", p, name)
        xrows.append({**p, **row(name, d, v2)})
    xg = pd.DataFrame(xrows)
    xg.to_csv(OUT / "xgboost_grid_validation.csv", index=False)
    heatmap(xg, "max_depth", "n_estimators", "XGBoost: validation PR-AUC (version 2 = depth 5, 300 trees)",
            FIG / "tuning_xgboost_grid.png")

    mono = tuple(DIRECTION.get(f, 0) for f in FEATURES_V2)
    dm = walk(panel, "XGBoost", {"max_depth": 5, "n_estimators": 300, "monotone_constraints": mono}, "XGBoost_monotone")
    logit = walk(panel, "Logistic", {"C": 0.01}, "Logistic_C0.01_66features")
    blend = v2[["CERT", "q", "fail_12m", "days_to_failure", "year"]].merge(
        logit[["CERT", "q", "pred"]].rename(columns={"pred": "p_log"}), on=["CERT", "q"])
    blend["pred"] = (v2.set_index(["CERT", "q"]).loc[list(zip(blend.CERT, blend.q)), "pred"].to_numpy() + blend["p_log"]) / 2
    other = pd.DataFrame([row("XGBoost depth 5, 300 trees, direction rules", dm, v2),
                          row("Logistic regression (C=0.01), 66 features", logit, v2),
                          row("Blend: average of XGBoost and logistic", blend, v2)])
    other.to_csv(OUT / "other_settings_validation.csv", index=False)
    print(xg.round(4).to_string(index=False))
    print(other.round(4).to_string(index=False))

    rrows = []
    for p in RF_GRID:
        name = tag("RandomForest", p)
        d = walk(panel, "RandomForest", p, name)
        rrows.append({**p, **row(name, d, v2)})
    rf = pd.DataFrame(rrows)
    rf.to_csv(OUT / "random_forest_grid_validation.csv", index=False)
    heatmap(rf, "max_depth", "n_estimators", "Random Forest: validation PR-AUC (min leaf 20)", FIG / "tuning_random_forest_grid.png")
    print(rf.round(4).to_string(index=False))

    best_x = xg.sort_values("PR_AUC", ascending=False).iloc[0]
    best_r = rf.sort_values("PR_AUC", ascending=False).iloc[0]
    for label, d, desc in [
            (f"tuned_xgb_d{int(best_x.max_depth)}_n{int(best_x.n_estimators)}",
             v2 if (best_x.max_depth, best_x.n_estimators) == (5, 300) else pd.read_parquet(CACHE / f"{best_x.setting}.parquet"),
             f"Best of 15 XGBoost settings: depth {int(best_x.max_depth)}, {int(best_x.n_estimators)} trees"),
            (f"tuned_rf_d{int(best_r.max_depth)}_n{int(best_r.n_estimators)}", pd.read_parquet(CACHE / f"{best_r.setting}.parquet"),
             f"Best of 3 Random Forest settings: depth {int(best_r.max_depth)}, {int(best_r.n_estimators)} trees"),
            ("xgb_direction_rules", dm, "XGBoost with direction rules (more capital/profit never raises risk)"),
            ("blend_xgb_logistic", blend, "Average of XGBoost and logistic regression probabilities")]:
        if label != "tuned_xgb_d5_n300":
            record("Team", label, desc, d)


if __name__ == "__main__":
    main()
