"""Global feature importance for the primary XGBoost model.

Uses XGBoost's exact tree SHAP contributions (pred_contribs) of each locked
test-year model on its own test rows, averaged by absolute value.
Importance shows what the model relies on, not what causes failure.
"""
import glob

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from config import FEATURE_GROUPS, FIG, MODELS, TAB
from labels import LABELS
from modeling import score_rows
from train import load_panel


def main():
    panel = load_panel()
    rows = []
    for path in sorted(glob.glob(str(MODELS / "primary_XGBoost_*.joblib"))):
        year = int(path.split("_")[-1].split(".")[0])
        obj = joblib.load(path)
        te = score_rows(panel, year, "test")
        X = obj["prep"].transform(te)
        c = obj["model"].get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
        imp = pd.Series(np.abs(c).mean(0), index=obj["prep"].names())
        # contributions on the rows that went on to fail
        pos = te["fail_12m"].to_numpy() == 1
        imp_pos = pd.Series(c[pos].mean(0) if pos.any() else np.zeros(c.shape[1]), index=obj["prep"].names())
        rows.append(pd.DataFrame({"year": year, "feature": imp.index, "mean_abs": imp.values, "mean_on_failures": imp_pos.values}))
    df = pd.concat(rows)
    df.to_csv(TAB / "feature_importance_by_test_year.csv", index=False)
    g = df.groupby("feature")[["mean_abs", "mean_on_failures"]].mean().sort_values("mean_abs", ascending=False)
    g["label"] = [LABELS[f] for f in g.index]
    grp = {f: k for k, v in FEATURE_GROUPS.items() for f in v}
    g["group"] = [grp[f] for f in g.index]
    g.to_csv(TAB / "feature_importance_test.csv")
    by_group = g.groupby("group")["mean_abs"].sum().sort_values(ascending=False)
    by_group.to_csv(TAB / "feature_importance_by_group.csv")
    stab = df.pivot(index="feature", columns="year", values="mean_abs").rank(ascending=False)
    top = g.index[:10]
    stab.loc[top].to_csv(TAB / "feature_importance_rank_stability_top10.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.6, 1]})
    t = g.head(15).iloc[::-1]
    axes[0].barh(t["label"], t["mean_abs"], color="#c0392b")
    axes[0].set_xlabel("mean |contribution to log-odds of failure|")
    axes[0].set_title("Top 15 features, XGBoost, test years 2015-2025")
    b = by_group.iloc[::-1]
    axes[1].barh(b.index, b.values, color="#2c6fbb")
    axes[1].set_title("Importance by CAMELS-style group")
    fig.tight_layout()
    fig.savefig(FIG / "feature_importance.png")
    plt.close(fig)
    print(g.head(15)[["label", "group", "mean_abs", "mean_on_failures"]].round(3).to_string())
    print(by_group.round(3))
    print(stab.loc[top].round(0).to_string())


if __name__ == "__main__":
    main()
