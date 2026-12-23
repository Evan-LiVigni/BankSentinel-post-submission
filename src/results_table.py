"""The team's shared results table: one row per experiment, judged on VALIDATION (2011-2014) only.

How to add your experiment (example):
    from results_table import record
    record("Issa", "xgb_wide_grid", "Wider XGBoost grid (depth 3-7, lr 0.03-0.1)", val_preds)

val_preds needs the columns CERT, q, fail_12m, days_to_failure and pred, for every validation row,
produced with the walk-forward rule (modeling.train_rows / score_rows). record() compares it with
version 2 on exactly the same rows (bank-level bootstrap of the PR-AUC difference) and rewrites
results/experiments/results_table.csv and results/experiments/RESULTS.md. Do not add test-year
results here: the test years are scored once, after the team picks version 3.
"""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "results" / "experiments"
TABLE = EXP / "results_table.csv"
V2_VAL = ROOT / "results" / "predictions" / "v2_validation_predictions.parquet"
COLS = ["owner", "name", "description", "ROC_AUC", "PR_AUC", "recall_top2pct", "banks_caught_top2pct",
        "PR_AUC_vs_v2", "CI_low", "CI_high", "verdict", "date"]


def paired_diff(a, b, reps=500, seed=42):
    """PR-AUC(a) - PR-AUC(b) on the rows both scored, with a bank-level bootstrap 95% interval."""
    m = a[["CERT", "q", "fail_12m", "pred"]].merge(b[["CERT", "q", "pred"]], on=["CERT", "q"], suffixes=("", "_b"))
    y, s1, s2 = m["fail_12m"].to_numpy(), m["pred"].to_numpy(), m["pred_b"].to_numpy()
    groups = list(m.groupby("CERT").indices.values())
    rng, d = np.random.default_rng(seed), []
    for _ in range(reps):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if y[idx].sum():
            d.append(average_precision_score(y[idx], s1[idx]) - average_precision_score(y[idx], s2[idx]))
    return {"diff": float(average_precision_score(y, s1) - average_precision_score(y, s2)),
            "ci_low": float(np.quantile(d, 0.025)), "ci_high": float(np.quantile(d, 0.975)), "rows": len(m)}


def verdict(lo, hi):
    if lo == 0 and hi == 0:
        return "reference"
    if lo > 0:
        return "better than v2"
    if hi < 0:
        return "worse than v2"
    return "no clear difference"


def record(owner, name, description, val_preds):
    from modeling import metrics
    v2 = pd.read_parquet(V2_VAL)
    keys = set(map(tuple, v2[["CERT", "q"]].astype(str).to_numpy()))
    got = set(map(tuple, val_preds[["CERT", "q"]].astype(str).to_numpy()))
    assert keys <= got, "val_preds must cover every validation row (2011-2014) that version 2 scored"
    m = metrics(val_preds)
    d = paired_diff(val_preds, v2)
    row = {"owner": owner, "name": name, "description": description, "ROC_AUC": m["ROC_AUC"], "PR_AUC": m["PR_AUC"],
           "recall_top2pct": m["recall_top2pct"], "banks_caught_top2pct": m["banks_caught_top2pct"],
           "PR_AUC_vs_v2": d["diff"], "CI_low": d["ci_low"], "CI_high": d["ci_high"],
           "verdict": verdict(d["ci_low"], d["ci_high"]), "date": str(date.today())}
    add_rows([row])
    return row


def add_rows(rows):
    t = pd.read_csv(TABLE) if TABLE.exists() else pd.DataFrame(columns=COLS)
    new = pd.DataFrame(rows)[COLS]
    t = pd.concat([t[~t["name"].isin(new["name"])], new], ignore_index=True)
    t.to_csv(TABLE, index=False)
    write_markdown(t)


def write_markdown(t):
    f = lambda x, n=3: "" if pd.isna(x) else f"{x:.{n}f}"
    lines = ["# Shared results table (validation 2011-2014 only)", "",
             "Every row uses the same walk-forward rule and the same validation rows. \"vs v2\" is the PR-AUC "
             "difference from version 2 with a bank-level bootstrap 95% interval. Test years are not shown: they "
             "are scored once, after version 3 is picked. Add rows with `src/results_table.py` (`record()`).", "",
             "| Owner | Experiment | What it is | ROC-AUC | PR-AUC | Recall top 2% | Banks caught | vs v2 (95% CI) | Verdict |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        ci = "" if pd.isna(r["PR_AUC_vs_v2"]) else f"{r['PR_AUC_vs_v2']:+.3f} ({r['CI_low']:+.3f} to {r['CI_high']:+.3f})"
        lines.append(f"| {r['owner']} | `{r['name']}` | {r['description']} | {f(r['ROC_AUC'])} | {f(r['PR_AUC'])} | "
                     f"{f(r['recall_top2pct'])} | {f(r['banks_caught_top2pct'])} | {ci} | {r['verdict']} |")
    (EXP / "RESULTS.md").write_text("\n".join(lines) + "\n")
