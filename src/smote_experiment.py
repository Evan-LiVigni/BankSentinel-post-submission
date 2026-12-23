"""Post-lock experiment: does SMOTE (or class weighting) help with the rare failure class?

Rules, so the test stays honest:
* SMOTE is applied ONLY to each walk-forward training set, never to validation or test rows.
* Variants are judged on validation (2011-2014), like the original model choice.
* The test (2015-2025) is scored too, but only as a sensitivity check. The locked model,
  its cut-offs and results/models/locked_config.json are not changed.
* SMOTE changes the probability scale, so the locked risk-band cut-offs do not apply;
  compare rankings (ROC-AUC, PR-AUC, recall in the top 2%, banks caught) and Brier score.

Run: python src/smote_experiment.py   (resumes from results/experiments/smote/cache/)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FEATURES, SEED, TEST_YEARS, VAL_YEARS  # noqa: E402
from modeling import Prep, make_model, metrics, score_rows, train_rows  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "experiments" / "smote"
CACHE = OUT / "cache"
PANEL = ROOT / "data" / "processed" / "banksentinel_panel.parquet"
PRED = ROOT / "results" / "predictions"

XGB_LOCKED = {"max_depth": 5, "n_estimators": 300}
LOGIT_LOCKED = {"C": 0.01}
VARIANTS = {
    # name: (model family, params, resampling)
    "XGBoost_SMOTE_10pct": ("XGBoost", XGB_LOCKED, 0.10),    # failures topped up to 10% of healthy rows
    "XGBoost_SMOTE_balanced": ("XGBoost", XGB_LOCKED, 1.0),  # failures topped up to 50/50
    "XGBoost_class_weight": ("XGBoost", XGB_LOCKED, "weight"),  # no synthetic rows: failures weighted up
    "XGBoost_imputed_control": ("XGBoost", XGB_LOCKED, None),  # same filled-in inputs as SMOTE, no resampling
    "Logistic_SMOTE_balanced": ("Logistic", LOGIT_LOCKED, 1.0),
}
BASELINES = {"XGBoost": 2, "Logistic": 0}  # cfg index of the locked settings in the saved validation file


def fit_score(train, test, family, params, resample):
    """Impute + flag + standardize (fit on train), resample train only, fit, score test."""
    prep = Prep(FEATURES, linear=True).fit(train)  # SMOTE needs complete, comparable columns
    X, y = prep.transform(train), train["fail_12m"].to_numpy()
    p = dict(params)
    if resample == "weight":
        p["scale_pos_weight"] = float((y == 0).sum() / max(1, (y == 1).sum()))
    elif resample:
        X, y = SMOTE(sampling_strategy=resample, k_neighbors=5, random_state=SEED).fit_resample(X, y)
    model = make_model(family, p)
    model.fit(X, y)
    return model.predict_proba(prep.transform(test))[:, 1], int(len(y)), int(y.sum())


def run():
    CACHE.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(PANEL)
    years = [(y, "validation") for y in VAL_YEARS] + [(y, "test") for y in TEST_YEARS]
    log = []
    for name, (family, params, resample) in VARIANTS.items():
        for year, part in years:
            f = CACHE / f"{name}_{year}.parquet"
            if f.exists():
                continue
            t0 = time.time()
            tr, te = train_rows(panel, year), score_rows(panel, year, part)
            pred, n_fit, n_pos = fit_score(tr, te, family, params, resample)
            out = te[["CERT", "q", "fail_12m", "days_to_failure"]].assign(model=name, year=year, split=part, pred=pred)
            out.to_parquet(f, index=False)
            log.append({"variant": name, "year": year, "train_rows_after_resampling": n_fit,
                        "failure_rows_after_resampling": n_pos, "seconds": round(time.time() - t0, 1)})
            print(log[-1], flush=True)
    if log:
        pd.DataFrame(log).to_csv(OUT / f"fit_log_{int(time.time())}.csv", index=False)


def baselines():
    val = pd.read_parquet(PRED / "validation_predictions.parquet")
    test = pd.read_parquet(PRED / "test_predictions.parquet")
    rows = []
    for fam, cfg in BASELINES.items():
        v = val[(val.model == fam) & (val.cfg == cfg)].assign(split="validation")
        t = test[test.model == fam].assign(split="test")
        rows.append(pd.concat([v, t])[["CERT", "q", "fail_12m", "days_to_failure", "year", "split", "pred"]]
                    .assign(model=f"{fam}_locked (no resampling)"))
    return pd.concat(rows)


def paired_ci(a, b, reps=500, seed=SEED):
    """Bank-level bootstrap of PR-AUC(a) - PR-AUC(b) on the same rows."""
    m = a.merge(b[["CERT", "q", "pred"]], on=["CERT", "q"], suffixes=("", "_b")).reset_index(drop=True)
    y, s1, s2 = m["fail_12m"].to_numpy(), m["pred"].to_numpy(), m["pred_b"].to_numpy()
    groups = list(m.groupby("CERT").indices.values())
    rng, d = np.random.default_rng(seed), []
    for _ in range(reps):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if y[idx].sum():
            d.append(average_precision_score(y[idx], s1[idx]) - average_precision_score(y[idx], s2[idx]))
    point = average_precision_score(y, s1) - average_precision_score(y, s2)
    return point, float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def summarize():
    new = pd.concat([pd.read_parquet(f) for f in sorted(CACHE.glob("*.parquet"))])
    allp = pd.concat([baselines(), new])
    rows = []
    for (split, model), g in allp.groupby(["split", "model"]):
        m = metrics(g)
        rows.append({"split": split, "model": model, **{k: m[k] for k in (
            "rows", "positives", "failing_banks", "ROC_AUC", "PR_AUC", "Brier", "recall_top2pct",
            "banks_caught_top2pct", "median_lead_days_top2pct")}})
    tab = pd.DataFrame(rows)
    order = {"validation": 0, "test": 1}
    tab = tab.sort_values(["split", "PR_AUC"], key=lambda s: s.map(order) if s.name == "split" else -s)
    tab.to_csv(OUT / "smote_comparison.csv", index=False)

    cis = []
    for split in ("validation", "test"):
        for name in VARIANTS:
            fam = VARIANTS[name][0]
            a = allp[(allp.split == split) & (allp.model == name)]
            b = allp[(allp.split == split) & (allp.model == f"{fam}_locked (no resampling)")]
            pt, lo, hi = paired_ci(a, b)
            cis.append({"split": split, "variant": name, "vs": f"{fam}_locked", "PR_AUC_diff": pt,
                        "CI_low": lo, "CI_high": hi})
    ci = pd.DataFrame(cis)
    ci.to_csv(OUT / "smote_vs_locked_pr_auc_ci.csv", index=False)
    pd.set_option("display.width", 220)
    print(tab.round(4).to_string(index=False))
    print(ci.round(4).to_string(index=False))


if __name__ == "__main__":
    if "--summary" not in sys.argv:
        run()
    summarize()
