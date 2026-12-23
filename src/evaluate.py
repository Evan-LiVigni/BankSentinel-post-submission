"""Final test (2015-2025Q2) with the LOCKED configuration, plus an extra
out-of-time check on the 2008-2010 crisis wave, case studies and figures."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from config import EARLY_YEARS, FIG, MODELS, PRED, TAB, TEST_YEARS
from modeling import (BENCHMARKS, GRID, cluster_bootstrap, fit_predict, metrics, score_rows, topk_stats,
                      train_rows)
from train import load_panel

plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
COLORS = {"XGBoost": "#c0392b", "RandomForest": "#27ae60", "Logistic": "#2c6fbb",
          "Benchmark_CAMEL_lite": "#7f8c8d", "Benchmark_TexasRatio": "#e67e22"}


def lock():
    p = MODELS / "locked_config.json"
    if not p.exists():
        raise SystemExit("run train.py first: no locked config")
    return json.loads(p.read_text())


def run(panel, cfg, years, partition, tag, force=False):
    cache = PRED / f"{tag}_predictions.parquet"
    if cache.exists() and not force:
        return pd.read_parquet(cache)
    prim = cfg["primary"]["model"]
    recs = []
    for Y in years:
        tr, te = train_rows(panel, Y), score_rows(panel, Y, partition)
        base = te[["CERT", "q", "fail_12m", "days_to_failure", "NAME", "STALP"]].copy()
        for m in list(cfg["chosen"]) + BENCHMARKS:
            params = cfg["chosen"].get(m, {})
            keep = (m == prim and tag == "test")
            out = fit_predict(tr, te, m, params, return_model=keep)
            pred = out[0] if keep else out
            if keep:
                joblib.dump(out[1], MODELS / f"primary_{m}_{Y}.joblib")
            recs.append(base.assign(model=m, year=Y, pred=pred))
        print(f"{tag} {Y} done", flush=True)
    df = pd.concat(recs, ignore_index=True)
    df.to_parquet(cache, index=False)
    return df


def ci_table(test, cfg, reps=500, seed=42):
    """Cluster bootstrap by bank: resample banks (all their quarters) with replacement.
    Top-2% flags are computed once on the full cross-section of each quarter."""
    rows = []
    bench = test[test.model == "Benchmark_CAMEL_lite"][["CERT", "q", "pred"]].rename(columns={"pred": "bench"})
    rng = np.random.default_rng(seed)
    for m, g in test.groupby("model"):
        base = metrics(g)
        gg = g.merge(bench, on=["CERT", "q"]).reset_index(drop=True)
        gg["flag"] = gg.groupby("q")["pred"].rank(ascending=False, method="first") <= \
            np.ceil(0.02 * gg.groupby("q")["pred"].transform("size"))
        y, s, b, fl = (gg[c].to_numpy() for c in ("fail_12m", "pred", "bench", "flag"))
        groups = list(gg.groupby("CERT").indices.values())
        draws = []
        r2 = np.random.default_rng(seed)
        for _ in range(reps):
            idx = np.concatenate([groups[i] for i in r2.integers(0, len(groups), len(groups))])
            yy = y[idx]
            if yy.sum() == 0:
                continue
            ap = average_precision_score(yy, s[idx])
            draws.append((roc_auc_score(yy, s[idx]), ap, ap - average_precision_score(yy, b[idx]),
                          fl[idx][yy == 1].mean()))
        d = np.array(draws)
        q = lambda a: [round(float(np.quantile(a, 0.025)), 4), round(float(np.quantile(a, 0.975)), 4)]
        rows.append({"model": m, **base, "ROC_AUC_CI": q(d[:, 0]), "PR_AUC_CI": q(d[:, 1]),
                     "recall_top2pct_CI": q(d[:, 3]),
                     "PR_AUC_minus_CAMEL_lite": base["PR_AUC"] - average_precision_score(y, b),
                     "PR_AUC_minus_CAMEL_lite_CI": q(d[:, 2]),
                     "p_PR_AUC_not_above_CAMEL_lite": float(np.mean(d[:, 2] <= 0)), "bootstrap_reps": len(d)})
    out = pd.DataFrame(rows).sort_values("PR_AUC", ascending=False)
    out.to_csv(TAB / "test_metrics.csv", index=False)
    return out


def bands(df, cuts):
    def band(p):
        return np.where(p >= cuts["critical"], "Critical", np.where(p >= cuts["high"], "High",
                        np.where(p >= cuts["watch"], "Watch", "Low")))
    d = df.assign(band=band(df["pred"]))
    t = d.groupby("band").agg(bank_quarters=("CERT", "size"), failure_rows=("fail_12m", "sum"),
                              failing_banks=("CERT", lambda s: d.loc[s.index][d.loc[s.index, "fail_12m"] == 1]["CERT"].nunique()))
    t["share_of_bank_quarters_pct"] = 100 * t["bank_quarters"] / t["bank_quarters"].sum()
    t["failure_rate_pct"] = 100 * t["failure_rows"] / t["bank_quarters"]
    t["share_of_failure_rows_pct"] = 100 * t["failure_rows"] / t["failure_rows"].sum()
    return t.reindex(["Critical", "High", "Watch", "Low"])


def case_studies(test, panel, cfg):
    prim = cfg["primary"]["model"]
    g = test[test.model == prim].copy()
    g["rank_pct"] = 100 * g.groupby("q")["pred"].rank(ascending=False, pct=True)
    pos = g[g.fail_12m == 1]
    fails = panel.drop_duplicates("CERT").set_index("CERT")["fail_date"]
    rows = []
    for cert, d in pos.groupby("CERT"):
        d = d.sort_values("q")
        rows.append({"CERT": int(cert), "NAME": d["NAME"].iloc[0], "STALP": d["STALP"].iloc[0],
                     "fail_date": str(fails.get(cert))[:10],
                     "quarters_in_window": len(d),
                     "best_rank_pct": round(float(d["rank_pct"].min()), 2),
                     "max_prob": round(float(d["pred"].max()), 4),
                     "rank_pct_by_quarter": "; ".join(f"{q}: top {r:.1f}%" for q, r in zip(d["q"], d["rank_pct"])),
                     "flagged_top2pct": bool((d["rank_pct"] <= 2).any()),
                     "lead_days_first_top2pct": float(d.loc[d["rank_pct"] <= 2, "days_to_failure"].max()) if (d["rank_pct"] <= 2).any() else np.nan})
    out = pd.DataFrame(rows).sort_values("fail_date")
    out.to_csv(TAB / "test_failed_bank_case_studies.csv", index=False)
    return out


def figures(test, early, cfg, band_tab):
    prim = cfg["primary"]["model"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for m, g in test.groupby("model"):
        y, s = g["fail_12m"], g["pred"]
        fpr, tpr, _ = roc_curve(y, s)
        axes[0].plot(fpr, tpr, color=COLORS[m], lw=2 if m == prim else 1, label=f"{m} ({roc_auc_score(y, s):.3f})")
        pr, rc, _ = precision_recall_curve(y, s)
        axes[1].plot(rc, pr, color=COLORS[m], lw=2 if m == prim else 1, label=f"{m} ({average_precision_score(y, s):.3f})")
        ks = np.array([0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10])
        axes[2].plot(ks * 100, [topk_stats(g, k)["recall"] * 100 for k in ks], marker="o", ms=3, color=COLORS[m],
                     lw=2 if m == prim else 1, label=m)
    axes[0].plot([0, 1], [0, 1], color="black", lw=0.5)
    axes[0].set_title("ROC curve, test 2015-2025 (AUC)")
    axes[0].set_xlabel("false positive rate")
    axes[0].set_ylabel("true positive rate")
    axes[1].set_title("Precision-recall, test (PR-AUC)")
    axes[1].set_xlabel("recall")
    axes[1].set_ylabel("precision")
    axes[1].set_xlim(0, 1)
    axes[2].set_title("Share of failures caught when flagging the riskiest X% each quarter")
    axes[2].set_xlabel("% of banks flagged per quarter")
    axes[2].set_ylabel("% of failure bank-quarters caught")
    for a in axes:
        a.legend(fontsize=7)
    fig.savefig(FIG / "test_roc_pr_recall_at_k.png")
    plt.close(fig)

    g = test[test.model == prim]
    fig, ax = plt.subplots(figsize=(5, 4.3))
    pt, pp = calibration_curve(g["fail_12m"], g["pred"], n_bins=10, strategy="quantile")
    ax.loglog(pp, pt, marker="o", color=COLORS[prim], label=prim)
    lim = [max(1e-5, min(pp.min(), pt[pt > 0].min() if (pt > 0).any() else 1e-5)), 1]
    ax.plot(lim, lim, color="black", lw=0.5)
    ax.set_xlabel("predicted probability (log)")
    ax.set_ylabel("observed failure rate (log)")
    ax.set_title("Calibration of the primary model, test")
    fig.savefig(FIG / "test_calibration.png")
    plt.close(fig)

    yr = []
    for (m, Y), gg in pd.concat([early.assign(period="2008-10"), test.assign(period="test")]).groupby(["model", "year"]):
        if gg["fail_12m"].sum() > 0:
            yr.append({"model": m, "year": Y, "ROC_AUC": roc_auc_score(gg.fail_12m, gg.pred),
                       "recall_top2pct": topk_stats(gg, 0.02)["recall"], "positives": int(gg.fail_12m.sum())})
    yr = pd.DataFrame(yr)
    yr.to_csv(TAB / "metrics_by_year.csv", index=False)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for m, d in yr.groupby("model"):
        ax.plot(d["year"], d["recall_top2pct"] * 100, marker="o", ms=3, color=COLORS[m], lw=2 if m == prim else 1, label=m)
    ax.set_ylabel("% of failure bank-quarters in top 2%")
    ax.set_title("Recall when flagging the riskiest 2% each quarter, by year (2008-10 extra check, 2015-25 test)")
    ax.legend(fontsize=7)
    fig.savefig(FIG / "recall_top2pct_by_year.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    bt = band_tab
    ax.bar(bt.index, bt["failure_rate_pct"], color=["#c0392b", "#e67e22", "#f1c40f", "#27ae60"])
    for i, (r, s) in enumerate(zip(bt["failure_rate_pct"], bt["share_of_failure_rows_pct"])):
        ax.text(i, r, f"{r:.2f}% fail\n{s:.0f}% of all failures", ha="center", va="bottom", fontsize=7)
    ax.set_ylabel("12-month failure rate (%)")
    ax.set_title("Test-period outcomes by risk band (band cut-offs fixed on validation)")
    fig.savefig(FIG / "test_risk_bands.png")
    plt.close(fig)


def insample(panel, cfg):
    tr = train_rows(panel, 2011)
    rows = []
    for m in list(cfg["chosen"]) + ["Benchmark_CAMEL_lite"]:
        p = fit_predict(tr, tr, m, cfg["chosen"].get(m, {}))
        d = tr[["CERT", "q", "fail_12m", "days_to_failure"]].assign(pred=p)
        rows.append({"model": m, "split": "train_in_sample", **metrics(d)})
    return pd.DataFrame(rows)


def main(force=False):
    cfg = lock()
    panel = load_panel()
    test = run(panel, cfg, TEST_YEARS, "test", "test", force)
    early = run(panel, cfg, EARLY_YEARS, "train", "early_2008_2010", force)
    tab = ci_table(test, cfg)
    val = pd.read_csv(TAB / "validation_grid_results.csv")
    split_rows = [insample(panel, cfg)]
    for m in list(cfg["chosen"]) + BENCHMARKS:
        v = val[(val.model == m) & (val.params == json.dumps(cfg["chosen"].get(m, {})))].iloc[0].to_dict()
        split_rows.append(pd.DataFrame([{**{k: v[k] for k in v if k not in ("cfg", "params")}, "split": "validation_2011_2014"}]))
        split_rows.append(pd.DataFrame([{"model": m, "split": "early_2008_2010", **metrics(early[early.model == m])}]))
        split_rows.append(pd.DataFrame([{"model": m, "split": "test_2015_2025", **metrics(test[test.model == m])}]))
    splits = pd.concat(split_rows, ignore_index=True)
    splits.to_csv(TAB / "metrics_all_splits.csv", index=False)
    bt = bands(test[test.model == cfg["primary"]["model"]], cfg["risk_bands_probability_cutoffs"])
    bt.to_csv(TAB / "test_risk_bands.csv")
    cases = case_studies(test, panel, cfg)
    figures(test, early, cfg, bt)
    print(tab[["model", "ROC_AUC", "ROC_AUC_CI", "PR_AUC", "PR_AUC_CI", "recall_top2pct", "banks_caught_top2pct",
               "median_lead_days_top2pct", "PR_AUC_minus_CAMEL_lite", "PR_AUC_minus_CAMEL_lite_CI"]].to_string())
    print(bt.round(3).to_string())
    print(splits[["model", "split", "ROC_AUC", "PR_AUC", "recall_top2pct"]].round(3).to_string())
    print(cases[["NAME", "STALP", "fail_date", "best_rank_pct", "flagged_top2pct", "lead_days_first_top2pct"]].to_string())


if __name__ == "__main__":
    main()
