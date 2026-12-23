"""Exploratory analysis. Anything that uses the failure label uses TRAINING rows only (2000-2010)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FEATURES, FIG, PROCESSED, TAB

plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    p = pd.read_parquet(PROCESSED / "banksentinel_panel.parquet")
    fails = pd.read_csv(PROCESSED / "fdic_failures_all.csv", parse_dates=["FAILDATE"])
    fails = fails[fails["RESTYPE"].str.upper() == "FAILURE"]

    # 1. failures and bank counts over time (no labels involved)
    fy = fails[fails.FAILDATE.dt.year >= 2000].groupby(fails.FAILDATE.dt.year).size()
    banks = p.groupby(p["q"].str[:4])["CERT"].nunique()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    years = range(2000, 2027)
    ax.bar(years, [fy.get(y, 0) for y in years], color="#c0392b")
    ax.set_ylabel("bank failures")
    ax2 = ax.twinx()
    ax2.plot([int(y) for y in banks.index], banks.values, color="#2c6fbb")
    ax2.set_ylabel("insured institutions filing (blue)")
    ax.axvspan(1999.5, 2010.5, color="#eeeeee", zorder=0)
    ax.axvspan(2010.5, 2014.5, color="#fdebd0", zorder=0)
    ax.text(2001, ax.get_ylim()[1] * 0.9, "train", fontsize=8)
    ax.text(2011, ax.get_ylim()[1] * 0.9, "validation", fontsize=8)
    ax.text(2016, ax.get_ylim()[1] * 0.9, "test", fontsize=8)
    ax.set_title("US bank failures per year and number of insured institutions, 2000-2026")
    fig.savefig(FIG / "eda_failures_by_year.png")
    plt.close(fig)

    tr = p[(p.partition == "train") & ~p.not_at_risk]
    # 2. failed vs survived medians (training)
    comp = pd.DataFrame({"median_failing_within_12m": tr[tr.fail_12m == 1][FEATURES].median(),
                         "median_others": tr[tr.fail_12m == 0][FEATURES].median(),
                         "missing_pct": 100 * tr[FEATURES].isna().mean()})
    comp.to_csv(TAB / "eda_failed_vs_others_train.csv")

    # 3. failure rate by decile of key ratios (training)
    keys = [("leverage_ratio", "Tier 1 leverage ratio (%)"), ("noncurrent_loans_ratio", "Noncurrent loans (%)"),
            ("texas_ratio", "Texas ratio (%)"), ("construction_to_capital", "Construction loans / equity (%)"),
            ("roa", "Return on assets (%)"), ("bank_age_years", "Bank age (years)")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    for ax, (c, lab) in zip(axes.ravel(), keys):
        d = tr[[c, "fail_12m"]].dropna()
        d["bin"] = pd.qcut(d[c], 10, duplicates="drop")
        r = d.groupby("bin", observed=True)["fail_12m"].mean() * 100
        ax.bar(range(len(r)), r.values, color="#2c6fbb")
        ax.set_xticks(range(len(r)), [f"{i.mid:.1f}" for i in r.index], rotation=45, fontsize=7)
        ax.set_title(lab, fontsize=9)
        ax.set_ylabel("% failing within 12m")
    fig.suptitle("Training period (2000-2010): 12-month failure rate by decile of each ratio")
    fig.tight_layout()
    fig.savefig(FIG / "eda_failure_rate_by_decile.png")
    plt.close(fig)

    # 4. correlation of features (training)
    c = tr[FEATURES].corr(method="spearman")
    c.to_csv(TAB / "eda_feature_correlation_train.csv")
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(c)), c.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(len(c)), c.columns, fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.7)
    ax.set_title("Spearman correlation between features (training period)")
    fig.savefig(FIG / "eda_feature_correlation.png")
    plt.close(fig)

    # 5. failures by state (training labels)
    st = tr[tr.fail_12m == 1].drop_duplicates("CERT").groupby("STALP").size().sort_values(ascending=False).head(15)
    st.to_csv(TAB / "eda_failing_banks_by_state_train.csv")
    print(comp.assign(ratio=comp.median_failing_within_12m / comp.median_others.replace(0, np.nan)).round(2).to_string())
    print(st)


if __name__ == "__main__":
    main()
