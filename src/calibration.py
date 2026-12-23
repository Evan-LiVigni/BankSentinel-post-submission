"""Calibrate the model's probabilities so the % shown in the app is realistic.

The model is trained on years when failures were common (2000-2010 includes the crisis), so its raw
probabilities can be too high in calmer years. A calibrator maps raw scores to probabilities, using only
out-of-sample scores whose outcomes were already known at the time:
  for scoring year Y, fit on version 2's walk-forward scores with report quarter <= (Y-1)Q1.
Judged on validation (2011-2014). Calibrators that only stretch the scale (Platt) keep the ranking, so
recall, banks caught and risk bands do not change; they only fix the % values.

Methods compared:
  raw            no calibration
  platt_all      logistic fit on logit(score), all earlier out-of-sample years
  platt_recent   the same, only the latest 2 years of out-of-sample scores (follows changes in the failure rate)
  isotonic_all   step-wise monotone fit, all earlier years
  shift_recent   keep the slope, only shift the level so the latest 2 known years' predicted failure count
                 matches the actual count (follows the failure rate without re-learning the shape)
Run: python src/calibration.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FIG, PRED, VAL_YEARS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "experiments" / "evan"
EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


class Calibrator:
    def __init__(self, method):
        self.method = method

    def fit(self, score, y):
        if self.method.startswith("shift"):
            from scipy.optimize import brentq
            z = logit(score)
            self.shift = brentq(lambda b: (1 / (1 + np.exp(-(z + b)))).sum() - y.sum(), -10, 10)
        elif self.method.startswith("platt"):
            self.m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(score).reshape(-1, 1), y)
        elif self.method.startswith("isotonic"):
            self.m = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip").fit(score, y)
        return self

    def predict(self, score):
        if self.method == "raw":
            return np.asarray(score)
        if self.method.startswith("shift"):
            return 1 / (1 + np.exp(-(logit(score) + self.shift)))
        if self.method.startswith("platt"):
            return self.m.predict_proba(logit(score).reshape(-1, 1))[:, 1]
        return self.m.predict(score)


def pool():
    early = pd.read_parquet(PRED / "v2_early_2008_2010_predictions.parquet")
    val = pd.read_parquet(PRED / "v2_validation_predictions.parquet")
    d = pd.concat([early, val], ignore_index=True)[["CERT", "q", "year", "fail_12m", "pred"]]
    d["qp"] = pd.PeriodIndex(d["q"], freq="Q")
    return d, val


def calibrate_year(d, year, method):
    known = d[d["qp"] <= pd.Period(f"{year - 1}Q1")]
    if method.endswith("recent"):
        known = known[known["qp"] >= pd.Period(f"{year - 3}Q2")]
    target = d[d["year"] == year]
    if method == "raw":
        return target.assign(cal=target["pred"])
    c = Calibrator(method).fit(known["pred"].to_numpy(), known["fail_12m"].to_numpy())
    return target.assign(cal=c.predict(target["pred"].to_numpy()))


def summarize(x):
    y, p = x["fail_12m"].to_numpy(), np.clip(x["cal"].to_numpy(), EPS, 1 - EPS)
    order = np.argsort(p)
    bins = np.array_split(order, 10)  # deciles of predicted probability
    top = order[-int(len(order) * 0.02):]  # riskiest 2%
    ece = sum(len(b) / len(p) * abs(p[b].mean() - y[b].mean()) for b in bins)
    return {"Brier": brier_score_loss(y, p), "log_loss": log_loss(y, p, labels=[0, 1]), "PR_AUC": average_precision_score(y, p),
            "expected_failure_rows": p.sum(), "actual_failure_rows": int(y.sum()),
            "top2pct_predicted_rate": p[top].mean(), "top2pct_actual_rate": y[top].mean(), "ECE_deciles": ece}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d, val = pool()
    methods = ["raw", "platt_all", "platt_recent", "isotonic_all", "shift_recent"]
    rows, curves = [], {}
    for m in methods:
        res = pd.concat([calibrate_year(d, y, m) for y in VAL_YEARS])
        assert len(res) == len(val)
        s = summarize(res)
        rows.append({"method": m, **s})
        for y in VAL_YEARS:
            ry = res[res["year"] == y]
            rows.append({"method": m, "year": y, "expected_failure_rows": ry["cal"].sum(),
                         "actual_failure_rows": int(ry["fail_12m"].sum())})
        curves[m] = res
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "calibration_validation.csv", index=False)
    overall = tab[tab["year"].isna()].drop(columns="year")
    best = overall.sort_values("log_loss").iloc[0]["method"]
    (OUT / "calibration_choice.json").write_text(json.dumps({
        "chosen_by": "lowest validation log loss (2011-2014), walk-forward fits",
        "method": best, "note": "Apply to version 3's out-of-sample scores in the app after the team picks version 3."}, indent=2))

    alt = overall[overall["method"] != "raw"].sort_values("log_loss").iloc[0]["method"]
    by = tab[tab["year"].notna()]
    act = by[by["method"] == "raw"].set_index("year")["actual_failure_rows"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(VAL_YEARS))
    w = 0.27
    for i, (lab, vals, color) in enumerate([
            ("Actual failures", act.to_numpy(), "#1b1f24"),
            ("Raw model (expected)", by[by["method"] == "raw"].set_index("year")["expected_failure_rows"].to_numpy(), "#2f6db5"),
            (f"Best calibrator, {alt.replace('_', ' ')} (expected)",
             by[by["method"] == alt].set_index("year")["expected_failure_rows"].to_numpy(), "#a9b4c2")]):
        ax.bar(x + (i - 1) * w, vals, w * 0.92, label=lab, color=color)
    ax.set_xticks(x, [str(y) for y in VAL_YEARS])
    ax.set_ylabel("Bank-quarters that failed within 12 months")
    ax.set_title("Validation years: expected vs actual failures")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "calibration_validation.png", dpi=150)
    pd.set_option("display.width", 220)
    print(overall.round(5).to_string(index=False))
    print(tab[tab["year"].notna()].pivot(index="year", columns="method", values="expected_failure_rows").round(1)
          .join(tab[(tab["year"].notna()) & (tab["method"] == "raw")].set_index("year")["actual_failure_rows"]).to_string())
    print("chosen:", best)


if __name__ == "__main__":
    main()
