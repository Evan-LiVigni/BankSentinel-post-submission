"""Charts for the final presentation, drawn from the saved results (no model is refit here).
Sized for a 1920x1080 slide: each figure's inches x 100 = its width on the slide in px, saved at 2x.
Run after decision_checks.py and tuning.py:  python src/presentation_figures.py
Writes results/figures/deck/*.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FIG, PROCESSED, TAB  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = FIG / "deck"
INK, SOFT, PAPER, GRID = "#14213D", "#4A5568", "#F6F4EF", "#D9D6CE"
BLUE, ORANGE, GREY = "#2563EB", "#C2410C", "#9AA3AF"
plt.rcParams.update({"font.family": "Inter", "font.size": 18, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID, "figure.facecolor": PAPER,
                     "axes.facecolor": PAPER, "savefig.facecolor": PAPER})


def clean(ax, grid_axis="y"):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0, labelsize=18)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=1)
        ax.set_axisbelow(True)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


def failures_by_year(panel):
    f = panel.dropna(subset=["fail_date"]).drop_duplicates("CERT")
    f = f[(f.fail_date >= "2000-07-01") & (f.fail_date <= "2026-09-30")]
    order = {"train": 0, "validation": 1, "test": 2}
    lab = panel[panel.fail_12m == 1].groupby("CERT")["partition"].agg(lambda s: max(s, key=order.get))
    f = f.assign(split=f.CERT.map(lab).fillna("train"), year=f.fail_date.dt.year)
    t = f.pivot_table(index="year", columns="split", values="CERT", aggfunc="count").reindex(range(2000, 2027)).fillna(0)
    fig, ax = plt.subplots(figsize=(16.6, 5.4))
    bottom = np.zeros(len(t))
    for sp, c, lbl in (("train", GREY, "Training"), ("validation", BLUE, "Validation"), ("test", ORANGE, "Test")):
        ax.bar(t.index, t[sp], bottom=bottom, color=c, width=0.78, label=lbl)
        bottom += t[sp].to_numpy()
    for y, v in zip(t.index, bottom):
        if v:
            ax.text(y, v + 3, f"{int(v)}", ha="center", fontsize=17, color=INK)
    ax.set_ylim(0, bottom.max() * 1.14)
    ax.set_xticks(range(2000, 2027, 2))
    ax.set_yticks([])
    clean(ax, None)
    ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, fontsize=18, loc="upper right")
    fig.tight_layout()
    save(fig, "failures_by_year.png")
    return t.sum()


def failed_vs_survived(panel, grid=False):
    d = panel[panel.partition.isin(["train", "validation"])]
    feats = [("leverage_ratio", "Tier 1 leverage ratio, %"), ("noncurrent_loans_ratio", "Problem loans, % of loans"),
             ("roa", "Return on assets, %"), ("brokered_to_deposits", "Brokered deposits, %")]
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2)) if grid else plt.subplots(1, 4, figsize=(16.6, 5.0))
    for ax, (f, title) in zip(np.ravel(axes), feats):
        groups = [d.loc[d.fail_12m == y, f].dropna() for y in (0, 1)]  # no clipping: medians are the real ones
        bp = ax.boxplot(groups, tick_labels=["Survived", "Failed\nwithin 1 yr"], showfliers=False, patch_artist=True,
                        widths=0.55, medianprops={"color": INK, "lw": 2}, whiskerprops={"color": SOFT},
                        capprops={"color": SOFT}, boxprops={"edgecolor": PAPER})
        for patch, c in zip(bp["boxes"], [GREY, ORANGE]):
            patch.set_facecolor(c)
        for i, g in enumerate(groups):
            ax.text(i + 1.33, g.median(), f"{g.median():.1f}", va="center", fontsize=17, color=INK)
        ax.set_title(title, fontsize=18, color=INK, loc="left")
        clean(ax)
    fig.tight_layout(w_pad=2.5, h_pad=1.5)
    save(fig, "failed_vs_survived_grid.png" if grid else "failed_vs_survived.png")


def watchlist():
    t = pd.read_csv(TAB / "watchlist_size_validation.csv")
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    x = np.arange(len(t))
    ax.plot(x, t.failing_banks_caught_pct, color=BLUE, lw=3, marker="o", ms=11, mec=PAPER, mew=2)
    for i, r in t.iterrows():
        first = i == 0
        ax.text(i + (0.15 if first else 0), r.failing_banks_caught_pct + (-1.6 if first else 2.4),
                f"{r.failing_banks_caught_pct:.0f}%", ha="left" if first else "center", fontsize=18)
    ax.axvline(2, color=ORANGE, lw=2, ls="--")
    ax.set_xticks(x, [f"{v:g}%\n{n:.0f}" for v, n in zip(t.watchlist_pct, t.banks_on_list_per_quarter)])
    ax.set_xlabel("Watchlist size: share of banks, and banks per quarter", fontsize=18)
    ax.set_ylim(68, 106)
    ax.set_yticks([70, 80, 90, 100], ["70%", "80%", "90%", "100%"])
    ax.set_xlim(-0.5, len(t) - 0.5)
    clean(ax)
    fig.tight_layout()
    save(fig, "watchlist_size.png")
    return t


def risk_bands():
    t = pd.read_csv(TAB / "test_risk_bands.csv")
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    shades = ["#7C2D12", ORANGE, "#F59E6B", "#FBD5BD"]
    ax.bar(t.band, t.failure_rate_pct, color=shades, width=0.62)
    for i, r in t.iterrows():
        v = r.failure_rate_pct
        ax.text(i, v * 1.25, f"{v:.2f}%" if v < 1 else f"{v:.1f}%" if v < 10 else f"{v:.0f}%", ha="center", fontsize=19)
    ax.set_yscale("log")
    ax.set_ylim(0.008, 150)
    ax.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01%", "0.1%", "1%", "10%", "100%"])
    ax.set_ylabel("Failed within 12 months", fontsize=18)
    ax.set_xticks(range(4), [f"{b}\n{s:.2f}%" if s < 1 else f"{b}\n{s:.0f}%"
                             for b, s in zip(t.band, t.share_of_bank_quarters_pct)], fontsize=18)
    ax.set_xlabel("Risk band, and its share of test bank-quarters", fontsize=18)
    clean(ax)
    fig.tight_layout()
    save(fig, "risk_bands_test.png")


NICE = {  # plain names for the results table rows (version 1 is the reference's ancestor, not an idea)
    "smote_check_smote_10pct": ("SMOTE synthetic failures", "best of 2"),
    "smote_check_class_weight": ("Weight failures more", ""),
    "v2_plus_run_risk": ("Run-risk index", ""),
    "v2_plus_rate_risk": ("Rate-rise exposure", ""),
    "v2_plus_benford": ("Benford digit test", ""),
    "v2_plus_bad_loans_vs_expected": ("Fraud / hidden-loss signals", "best of 5"),
    "drop_bottom_20": ("Fewer inputs", "best of 3"),
    "recency_hl_3y": ("Weight recent years more", "best of 3"),
    "v2_plus_state_unemployment": ("State unemployment", ""),
    "v2_plus_state_macro": ("State house prices", "best of 2"),
}


def experiments():
    t = pd.read_csv(ROOT / "results" / "experiments" / "results_table.csv")
    rows = [(NICE[n][0], NICE[n][1], r) for n in NICE for _, r in t[t.name == n].iterrows()]
    tune = {r["name"]: r for _, r in t[t.owner == "Team"].iterrows()}
    for key, label in (("tuned_xgb", "XGBoost depth and trees"), ("tuned_rf", "Random forest settings"),
                       ("xgb_direction_rules", "Direction rules on XGBoost"), ("blend_xgb_logistic", "Blend with logistic")):
        hit = [v for k, v in tune.items() if k.startswith(key)]
        if hit:
            note = "best of 15" if key == "tuned_xgb" else "best of 3" if key == "tuned_rf" else ""
            rows.append((label, note, hit[0]))
    rows = sorted(rows, key=lambda x: x[2].PR_AUC_vs_v2)
    h = 0.4 * len(rows) + 1.1
    fig, ax = plt.subplots(figsize=(10.4, h))
    for i, (lbl, note, r) in enumerate(rows):
        c = ORANGE if r.CI_high < 0 else BLUE
        ax.plot([r.CI_low, r.CI_high], [i, i], color=c, lw=2.5, solid_capstyle="round")
        ax.plot(r.PR_AUC_vs_v2, i, "o", color=c, ms=10, mec=PAPER, mew=2)
    ax.set_yticks(range(len(rows)), [lbl + (f" ({note})" if note else "") for lbl, note, _ in rows])
    ax.tick_params(axis="y", labelsize=17, labelcolor=INK)
    ax.axvline(0, color=INK, lw=1.5)
    ax.set_xlim(-0.16, 0.06)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks([-0.15, -0.1, -0.05, 0, 0.05], ["-0.15", "-0.10", "-0.05", "0", "+0.05"])
    ax.set_xlabel("PR-AUC change vs. version 2, 2011-2014", fontsize=17)
    clean(ax, "x")
    fig.tight_layout()
    save(fig, "experiments_forest.png")
    return len(rows)


def tuning_heatmap():
    p = ROOT / "results" / "experiments" / "tuning" / "xgboost_grid_validation.csv"
    if not p.exists():
        return None
    g = pd.read_csv(p).pivot(index="max_depth", columns="n_estimators", values="PR_AUC")
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    vals = g.to_numpy()
    im = ax.imshow(vals, cmap="Blues", vmin=vals.min() - 0.03, vmax=vals.max() + 0.005, aspect="auto")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            chosen = g.index[i] == 5 and g.columns[j] == 300
            r, gg, b, _ = im.cmap(im.norm(vals[i, j]))
            lum = 0.2126 * r ** 2.2 + 0.7152 * gg ** 2.2 + 0.0722 * b ** 2.2   # pick the readable text colour
            ax.text(j, i, f"{vals[i, j]:.3f}" + ("\nchosen" if chosen else ""), ha="center", va="center",
                    fontsize=18, color=INK if lum > 0.3 else "#FFFFFF", fontweight="bold" if chosen else "normal")
    ax.set_xticks(range(len(g.columns)), [f"{c} trees" for c in g.columns])
    ax.set_yticks(range(len(g.index)), [f"depth {d}" for d in g.index])
    ax.tick_params(length=0, labelsize=18)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    save(fig, "tuning_xgboost.png")
    return g


def cost_curve():
    """Validation total cost by cut-off for XGBoost under the three loss assumptions (business_costs.py)."""
    t = pd.read_csv(TAB / "business_cost_validation.csv")
    t = t[t.model == "XGBoost"]
    fig, ax = plt.subplots(figsize=(9.4, 5.9))
    styles = {"10% loss": (GREY, "10% loss on uninsured cash"), "25% loss (base)": (BLUE, "25% loss (base case)"),
              "50% loss": (ORANGE, "50% loss")}
    for sc, (c, lbl) in styles.items():
        d = t[t.scenario == sc].sort_values("cutoff")
        ax.plot(d.cutoff * 100, d.total_cost / 1e6, color=c, lw=3 if "base" in sc else 2.2, marker="o", ms=7,
                mec=PAPER, mew=1.5, label=lbl)
        b = d.loc[d.total_cost.idxmin()]
        ax.plot(b.cutoff * 100, b.total_cost / 1e6, "o", ms=16, mfc="none", mec=c, mew=2.5)
        if "base" in sc:
            ax.annotate(f"lowest cost: cut-off {b.cutoff * 100:.0f}%", (b.cutoff * 100, b.total_cost / 1e6),
                        xytext=(0.9, 1.4), fontsize=17, color=INK,
                        arrowprops={"arrowstyle": "-", "color": SOFT, "lw": 1.2})
    hi = t[(t.scenario == "25% loss (base)")].sort_values("cutoff").iloc[-1]
    ax.annotate(f"near the default 50%:\n${hi.total_cost / 1e6:.0f}M", (hi.cutoff * 100, hi.total_cost / 1e6),
                xytext=(7, 22), fontsize=17, color=INK, ha="center",
                arrowprops={"arrowstyle": "-", "color": SOFT, "lw": 1.2})
    ax.set_xscale("log")
    ticks = [0.1, 0.3, 1, 3, 10, 30]
    ax.set_xticks(ticks, [f"{v:g}%" for v in ticks])
    ax.set_xlabel("Cut-off: predicted chance of failing within a year", fontsize=18)
    ax.set_ylabel("Total cost, 2011-2014 ($ millions)", fontsize=18)
    ax.set_ylim(0, 32)
    ax.legend(frameon=False, fontsize=17, loc="upper center")
    clean(ax)
    fig.tight_layout()
    save(fig, "cost_curve.png")


def main():
    panel = pd.read_parquet(PROCESSED / "banksentinel_panel.parquet")
    panel = panel[~panel.not_at_risk]
    print(failures_by_year(panel))
    failed_vs_survived(panel)
    failed_vs_survived(panel, grid=True)
    print(watchlist())
    risk_bands()
    print("experiment rows", experiments())
    print(tuning_heatmap())
    cost_curve()


if __name__ == "__main__":
    main()
