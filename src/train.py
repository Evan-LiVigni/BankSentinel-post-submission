"""Development stage: tune on validation years 2011-2014 with annual refits,
then lock every choice in results/models/locked_config.json BEFORE the test."""
import hashlib
import json
import time
from datetime import datetime, timezone

import pandas as pd

from config import MODELS, PRED, PROCESSED, TAB, VAL_YEARS
from modeling import BENCHMARKS, GRID, fit_predict, metrics, score_rows, train_rows


def load_panel():
    return pd.read_parquet(PROCESSED / "banksentinel_panel.parquet")


def walk(panel, years, configs, partition):
    """configs: list of (model, cfg_index, params). Returns long prediction frame."""
    recs = []
    for Y in years:
        tr, te = train_rows(panel, Y), score_rows(panel, Y, partition)
        assert pd.PeriodIndex(tr["q"], freq="Q").max() <= pd.Period(f"{Y-1}Q1", "Q")
        base = te[["CERT", "q", "fail_12m", "days_to_failure"]].copy()
        for model, ci, params in configs:
            t0 = time.time()
            recs.append(base.assign(model=model, cfg=ci, year=Y, pred=fit_predict(tr, te, model, params)))
            print(f"  {Y} {model} cfg{ci}: {time.time() - t0:.0f}s (train {len(tr):,} rows, {int(tr.fail_12m.sum())} pos)", flush=True)
    return pd.concat(recs, ignore_index=True)


def main(force=False):
    panel = load_panel()
    cache = PRED / "validation_predictions.parquet"
    configs = [(m, i, p) for m, grid in GRID.items() for i, p in enumerate(grid)] + [(b, 0, {}) for b in BENCHMARKS]
    if cache.exists() and not force:
        dev = pd.read_parquet(cache)
    else:
        dev = walk(panel, VAL_YEARS, configs, "validation")
        dev.to_parquet(cache, index=False)
    rows = []
    for (m, c), g in dev.groupby(["model", "cfg"]):
        params = GRID[m][c] if m in GRID else {}
        rows.append({"model": m, "cfg": c, "params": json.dumps(params), **metrics(g)})
    res = pd.DataFrame(rows).sort_values("PR_AUC", ascending=False)
    res.to_csv(TAB / "validation_grid_results.csv", index=False)
    best = res[res.model.isin(GRID)].loc[lambda d: d.groupby("model")["PR_AUC"].idxmax()]
    primary = best.sort_values("PR_AUC", ascending=False).iloc[0]

    # risk-band cut-offs from the primary model's validation scores (percentile of all bank-quarters)
    pv = dev[(dev.model == primary.model) & (dev.cfg == primary.cfg)]["pred"]
    bands = {"critical": float(pv.quantile(0.995)), "high": float(pv.quantile(0.98)), "watch": float(pv.quantile(0.95))}

    path = MODELS / "locked_config.json"
    lock = {"locked_at_utc": datetime.now(timezone.utc).isoformat(),
            "selection_rule": "per model family, the hyperparameters with the highest pooled validation PR-AUC "
                              "(2011-2014, annual refits); primary model = family with the highest validation PR-AUC",
            "chosen": {r.model: json.loads(r.params) for r in best.itertuples()},
            "primary": {"model": primary.model, "params": json.loads(primary.params),
                        "validation_PR_AUC": float(primary.PR_AUC), "validation_ROC_AUC": float(primary.ROC_AUC)},
            "risk_bands_probability_cutoffs": bands,
            "risk_band_rule": "Critical >= validation 99.5th pct, High >= 98th, Watch >= 95th, else Low",
            "validation_predictions_sha256": hashlib.sha256(cache.read_bytes()).hexdigest()}
    if path.exists():
        old = json.loads(path.read_text())
        if all(old[k] == lock[k] for k in ("chosen", "primary", "validation_predictions_sha256")):
            print("existing lock verified unchanged:", old["locked_at_utc"])
            return old
        raise SystemExit("validation results changed; refusing to overwrite the existing lock")
    path.write_text(json.dumps(lock, indent=2))
    print(res[["model", "cfg", "params", "ROC_AUC", "PR_AUC", "recall_top2pct", "banks_caught_top2pct"]].round(4).to_string())
    print(json.dumps(lock, indent=2))
    return lock


if __name__ == "__main__":
    main()
