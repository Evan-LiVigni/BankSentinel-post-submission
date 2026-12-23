"""Checks that tie the model to the business decision, and a fuller look at the data.
Written in response to course feedback on earlier projects:
  * describe the data and its problems, with pictures
  * justify choices that look arbitrary (why a top-2% watchlist? why a 12-month label?)
  * make sure the metric describes the decision, not just the model
Nothing here changes the model. Watchlist size is judged on the validation years only. The label and
asset checks also report the test years, as evaluation of the already-locked model, never to pick anything.

Outputs (results/tables, results/figures):
  data_missing_by_feature.csv         share of rows missing each feature, by split, and why
  data_failed_vs_survived.png         four ratios for banks that failed within 12 months vs. the rest (2000-2014)
  data_failures_by_year.png           failed banks per year, coloured by split
  watchlist_size_validation.csv/.png  failing banks caught vs. watchlist size, 2011-2014
  flag_outcomes_beyond_12m.csv        what happened next to banks flagged that did NOT fail within 12 months
  test_caught_by_assets.csv           failed banks caught, counted by bank and by assets
Run: python src/decision_checks.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FEATURES_V2, FIG, PRED, PROCESSED, TAB as TABLES  # noqa: E402
from labels import LABELS  # noqa: E402

BLUE, GREY, GREEN, RED, ORANGE = "#1f6feb", "#8c959f", "#1a7f37", "#cf222e", "#bc4c00"
DATA_END = pd.Timestamp("2026-09-30")      # last call report in the panel
THRIFT = "savings institutions filed the OTS Thrift Financial Report until 2012, which lacks this item"
WHY_MISSING = {  # checked by year and charter class in the panel (see README, data issues)
    "past_due_30_89_to_assets": "not in the FDIC data for 2000",
    "htm_unrealized_to_equity": THRIFT, "afs_unrealized_to_equity": THRIFT,
    "long_term_assets_to_assets": THRIFT, "unpledged_securities_to_assets": THRIFT,
    "ag_to_loans": THRIFT + "; also blank for some non-bank charters",
}


def flag_top(d, frac):
    n = d.groupby("q")["pred"].transform("size")
    return d.groupby("q")["pred"].rank(ascending=False, method="first") <= np.ceil(frac * n)


def missing_table(panel):
    rows = []
    for f in FEATURES_V2:
        r = {"feature": f, "label": LABELS.get(f, f)}
        for part in ("train", "validation", "test"):
            r[f"missing_{part}_pct"] = 100 * panel.loc[panel.partition == part, f].isna().mean()
        r["why"] = WHY_MISSING.get(f, "needs a report from a year earlier (all of 2000 and a bank's first year)"
                                   if f.endswith("_yoy") else "")
        rows.append(r)
    t = pd.DataFrame(rows).sort_values("missing_train_pct", ascending=False)
    t.to_csv(TABLES / "data_missing_by_feature.csv", index=False)
    return t


def fig_failed_vs_survived(panel):
    d = panel[panel.partition.isin(["train", "validation"])]
    feats = ["leverage_ratio", "noncurrent_loans_ratio", "roa", "brokered_to_deposits"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    for ax, f in zip(axes, feats):
        groups = [d.loc[d.fail_12m == 0, f].dropna(), d.loc[d.fail_12m == 1, f].dropna()]
        lo, hi = d[f].quantile([0.01, 0.99])
        groups = [g.clip(lo, hi) for g in groups]
        bp = ax.boxplot(groups, tick_labels=["Did not fail", "Failed within\n12 months"], showfliers=False,
                        patch_artist=True, widths=0.55, medianprops={"color": "#1b1f24"})
        for patch, c in zip(bp["boxes"], [GREY, RED]):
            patch.set_facecolor(c)
            patch.set_alpha(0.55)
        ax.set_title(LABELS.get(f, f) + " (%)", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    fig.suptitle("Banks that failed looked different a year ahead (training and validation years, 2000-2014)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "data_failed_vs_survived.png", dpi=160)
    plt.close(fig)


def fig_failures_by_year(panel):
    f = panel.dropna(subset=["fail_date"]).drop_duplicates("CERT")
    f = f[(f.fail_date >= "2000-07-01") & (f.fail_date <= DATA_END)]
    # each failure goes to the split whose prediction rows carry its label (fail_12m = 1)
    order = {"train": 0, "validation": 1, "test": 2}
    lab = panel[panel.fail_12m == 1].groupby("CERT")["partition"].agg(lambda s: max(s, key=order.get))
    f = f.assign(split=f.CERT.map(lab).fillna("train"), year=f.fail_date.dt.year)
    by_split = f.pivot_table(index="year", columns="split", values="CERT", aggfunc="count").reindex(
        range(2000, 2027)).fillna(0)
    by = by_split.sum(axis=1).astype(int)
    fig, ax = plt.subplots(figsize=(10, 3.4))
    bottom = np.zeros(len(by_split))
    for sp, c in (("train", GREY), ("validation", BLUE), ("test", GREEN)):
        if sp in by_split:
            ax.bar(by_split.index, by_split[sp], bottom=bottom, color=c)
            bottom += by_split[sp].to_numpy()
    for y, v in by.items():
        if v:
            ax.text(y, v + 2, str(v), ha="center", fontsize=8)
    ax.set_ylim(0, by.max() * 1.15)
    ax.set_ylabel("Banks that failed")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks(range(2000, 2027, 2))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (GREY, BLUE, GREEN)]
    ax.legend(handles, ["Training (labels from 2000-2010 reports)", "Validation (2011-2014)", "Test (2015-2025)"], frameon=False, fontsize=9)
    ax.set_title("US bank failures by year (FDIC). Failures cluster in 2009-2012; the test years have very few.", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "data_failures_by_year.png", dpi=160)
    plt.close(fig)
    return by


def watchlist_size(val):
    rows = []
    for frac in (0.005, 0.01, 0.02, 0.03, 0.05, 0.10):
        d = val.assign(flag=flag_top(val, frac))
        pos = d[d.fail_12m == 1]
        caught = pos.groupby("CERT")["flag"].any()
        rows.append({"watchlist_pct": 100 * frac,
                     "banks_on_list_per_quarter": d.groupby("q")["flag"].sum().mean(),
                     "failing_banks_caught_pct": 100 * caught.mean(),
                     "precision_pct": 100 * d.loc[d.flag, "fail_12m"].mean()})
    t = pd.DataFrame(rows)
    t.to_csv(TABLES / "watchlist_size_validation.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(t.watchlist_pct, t.failing_banks_caught_pct, marker="o", color=BLUE)
    for _, r in t.iterrows():
        ax.annotate(f"{r.failing_banks_caught_pct:.0f}%", (r.watchlist_pct, r.failing_banks_caught_pct),
                    textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
    ax.axvline(2, color=GREY, ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xticks(t.watchlist_pct, [f"{x:g}%" for x in t.watchlist_pct])
    ax.set_xlabel("Watchlist size (share of banks flagged each quarter)")
    ax.set_ylabel("Failing banks caught (%)")
    ax.set_ylim(min(60, t.failing_banks_caught_pct.min() - 5), 103)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Validation 2011-2014: past 2%, a bigger list adds little", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "watchlist_size_validation.png", dpi=160)
    plt.close(fig)
    return t


def outcomes_beyond_12m(preds, panel, split):
    """For flagged rows that did not fail within 12 months: did trouble follow anyway?"""
    d = preds.assign(flag=flag_top(preds, 0.02))
    info = panel[["CERT", "q", "pred_date", "fail_date", "ENDEFYMD", "leverage_ratio"]]
    d = d.merge(info, on=["CERT", "q"], how="left")
    d = d[d.pred_date + pd.DateOffset(months=24) <= DATA_END]   # full two-year follow-up only
    # lowest leverage ratio the bank reported in the next 8 quarters
    lev = panel[["CERT", "q", "leverage_ratio"]].copy()
    lev["qn"] = pd.PeriodIndex(lev["q"], freq="Q").astype("int64")
    lev = lev.sort_values(["CERT", "qn"])
    fut = []
    for k in range(1, 9):
        s = lev[["CERT", "qn", "leverage_ratio"]].copy()
        s["qn"] -= k
        fut.append(s.rename(columns={"leverage_ratio": f"lev{k}"}))
    m = lev[["CERT", "qn"]]
    for s in fut:
        m = m.merge(s, on=["CERT", "qn"], how="left")
    m["min_lev_next_8q"] = m[[f"lev{k}" for k in range(1, 9)]].min(axis=1)
    d["qn"] = pd.PeriodIndex(d["q"], freq="Q").astype("int64")
    d = d.merge(m[["CERT", "qn", "min_lev_next_8q"]], on=["CERT", "qn"], how="left")
    gap = (d.fail_date - d.pred_date).dt.days
    exit_gap = (d.ENDEFYMD - d.pred_date).dt.days
    d["failed_12_24m"] = (gap > 365) & (gap <= 730)
    d["merged_away_24m"] = d.fail_date.isna() & (exit_gap > 0) & (exit_gap <= 730)
    d["undercapitalized_8q"] = d.min_lev_next_8q < 4
    d["any_trouble"] = d.failed_12_24m | d.merged_away_24m | d.undercapitalized_8q
    rows = []
    for name, g in [("flagged, did not fail within 12m", d[d.flag & (d.fail_12m == 0)]),
                    ("not flagged, did not fail within 12m", d[~d.flag & (d.fail_12m == 0)])]:
        rows.append({"split": split, "group": name, "bank_quarters": len(g), "banks": g.CERT.nunique(),
                     "failed_13_to_24m_pct": 100 * g.failed_12_24m.mean(),
                     "merged_away_within_24m_pct": 100 * g.merged_away_24m.mean(),
                     "leverage_below_4pct_within_2y_pct": 100 * g.undercapitalized_8q.mean(),
                     "any_of_these_pct": 100 * g.any_trouble.mean()})
    return rows


def caught_by_assets(preds, panel, label):
    d = preds.assign(flag=flag_top(preds, 0.02))
    pos = d[d.fail_12m == 1]
    caught = pos.groupby("CERT")["flag"].any()
    # assets from the bank's last call report before failing (the full panel, including not-at-risk rows)
    last = panel[panel.CERT.isin(caught.index)].sort_values("q").groupby("CERT")[["ASSET", "NAME"]].last()
    t = last.join(caught.rename("caught"))
    return {"model": label, "failed_banks": len(t), "caught": int(t.caught.sum()),
            "caught_by_count_pct": 100 * t.caught.mean(),
            "failed_bank_assets_bn": t.ASSET.sum() / 1e6,
            "caught_assets_bn": t.loc[t.caught, "ASSET"].sum() / 1e6,
            "caught_by_assets_pct": 100 * t.loc[t.caught, "ASSET"].sum() / t.ASSET.sum(),
            "caught_excluding_2023_runs_by_assets_pct": 100 * t.loc[t.caught, "ASSET"].sum() /
            t.loc[~t.NAME.str.contains("Silicon Valley|Signature|First Republic", case=False), "ASSET"].sum(),
            "missed": "; ".join(t.loc[~t.caught, "NAME"].tolist())}


def main():
    panel = pd.read_parquet(PROCESSED / "banksentinel_panel.parquet")
    panel = panel[~panel.not_at_risk] if "not_at_risk" in panel else panel
    miss = missing_table(panel)
    fig_failed_vs_survived(panel)
    by_year = fig_failures_by_year(panel)
    val = pd.read_parquet(PRED / "v2_validation_predictions.parquet")
    wl = watchlist_size(val)

    v1_test = pd.read_parquet(PRED / "test_predictions.parquet")
    v1_test = v1_test[v1_test.model == "XGBoost"]
    v1_val = pd.read_parquet(PRED / "validation_predictions.parquet")
    v1_val = v1_val[v1_val.model == "XGBoost"] if "model" in v1_val else v1_val
    v2_test = pd.read_parquet(PRED / "v2_test_predictions.parquet")
    beyond = pd.DataFrame(outcomes_beyond_12m(val, panel, "validation 2011-2014 (v2)") +
                          outcomes_beyond_12m(v1_test, panel, "test 2015-2024 (v1 locked)"))
    beyond.to_csv(TABLES / "flag_outcomes_beyond_12m.csv", index=False)
    full = pd.read_parquet(PROCESSED / "banksentinel_panel.parquet", columns=["CERT", "q", "ASSET", "NAME"])
    assets = pd.DataFrame([caught_by_assets(v1_test, full, "v1 locked"), caught_by_assets(v2_test, full, "v2")])
    assets.to_csv(TABLES / "test_caught_by_assets.csv", index=False)

    pd.set_option("display.width", 200)
    print(miss.head(12).round(1).to_string(index=False))
    print(by_year.to_dict())
    print(wl.round(2).to_string(index=False))
    print(beyond.round(2).to_string(index=False))
    print(assets.drop(columns="missed").round(2).to_string(index=False))
    print(assets.missed.tolist())
    json.dump({"failures_by_year": {int(k): int(v) for k, v in by_year.items()}},
              open(TABLES / "data_failures_by_year.json", "w"), indent=1)


if __name__ == "__main__":
    main()
