"""From scores to a decision: a cut-off chosen by business cost, not by AUC.
Follows the course note "From AUC to Decisions: Thresholds and Business Costs" (Prof. Krishnan, Dec 2026):
  1. screen models with ROC-AUC and PR-AUC next to the prevalence (train.py, evaluate.py)
  2. write down what each mistake costs (below)
  3. choose the cut-off on validation (2011-2014) by total cost, never on the test
  4. report recall, precision and total cost at that cut-off on the locked test (2015-2025)
  5. revisit: a fixed-size list chosen in one period is compared with a probability cut-off

The decision: a cash sweep program keeps uninsured client cash out of a bank for the next quarter when the bank's
predicted 12-month failure probability is at or above the cut-off.

Costs, per $1 million of uninsured client cash at a bank. These are ASSUMPTIONS, stated so they can be changed:
  false alarm = one quarter of keeping cash away from a bank that does not fail within 12 months:
                0.5% a year of yield given up at the replacement bank ($1,250 a quarter) plus about $1,250 of
                staff time to review the bank and move the cash  ->  $2,500
  miss        = a bank fails and was never at or above the cut-off in the 12 months before: the program loses part
                of the uninsured cash. Loss assumptions: 10%, 25% (base case), 50%  ->  $100k, $250k, $500k
  A failure caught in time costs nothing extra: the cash is assumed to move within the quarter of the first flag.
Only the ratio matters for the choice of cut-off (40, 100 and 200 to 1).

Candidate cut-offs are the probabilities at the top 0.25% ... 10% of each model's validation scores, so every
model, the Texas ratio included, gets the same menu.
Outputs: results/tables/business_cost_validation.csv, business_cost_test.csv, business_cost_fixed_list.csv
Run: python src/business_costs.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import PRED, TAB  # noqa: E402

FALSE_ALARM = 2_500
MISS = {"10% loss": 100_000, "25% loss (base)": 250_000, "50% loss": 500_000}
BASE = "25% loss (base)"
SIZES = [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 7.5, 10]          # % of validation bank-quarters above the cut-off
LOCKED_CFG = {"XGBoost": 2, "Logistic": 0, "RandomForest": 1, "Benchmark_CAMEL_lite": 0, "Benchmark_TexasRatio": 0}
NAMES = {"XGBoost": "XGBoost (ours)", "Logistic": "Logistic regression", "RandomForest": "Random forest",
         "Benchmark_CAMEL_lite": "CAMEL-lite, 3 ratios", "Benchmark_TexasRatio": "Texas ratio rule",
         "XGBoost_v2": "XGBoost version 2 (app)"}
REPS, SEED = 1000, 42


def load(kind):
    """Locked-setting predictions for every model, plus version 2."""
    v1 = pd.read_parquet(PRED / f"{kind}_predictions.parquet")
    if "cfg" in v1:   # validation holds every grid setting; keep the locked one per model
        v1 = pd.concat([v1[(v1.model == m) & (v1.cfg == c)] for m, c in LOCKED_CFG.items()])
    v2 = pd.read_parquet(PRED / f"v2_{kind}_predictions.parquet")
    return pd.concat([v1, v2], ignore_index=True)


def per_bank(d, flag):
    """One row per bank: failed within a labelled window, caught in time, false-alarm quarters."""
    pos = d.fail_12m == 1
    g = pd.DataFrame({"CERT": d.CERT, "pos": pos, "tp": flag & pos, "fa": flag & ~pos})
    return g.groupby("CERT").agg(failing=("pos", "any"), caught=("tp", "any"), fa=("fa", "sum"))


def summarize(b, flagged, rows, quarters):
    fail = b[b.failing]
    tp_rows = flagged - int(b.fa.sum())
    return {"failing_banks": len(fail), "caught": int(fail.caught.sum()), "missed": int((~fail.caught).sum()),
            "false_alarm_quarters": int(b.fa.sum()), "flags_per_quarter": flagged / quarters,
            "recall_banks_pct": 100 * fail.caught.mean(), "precision_pct": 100 * tp_rows / max(flagged, 1),
            "flagged_share_pct": 100 * flagged / rows}


def evaluate(d, flag):
    return summarize(per_bank(d, flag), int(flag.sum()), len(d), d.q.nunique())


def cost(o, miss):
    return o["missed"] * miss + o["false_alarm_quarters"] * FALSE_ALARM


def boot_saving(b, miss, reps=REPS, seed=SEED):
    """Bank-level bootstrap of the saving versus no watchlist (failing and other banks resampled separately)."""
    rng = np.random.default_rng(seed)
    f, o = b[b.failing], b[~b.failing]
    fm, ffa, ofa = (~f.caught).to_numpy(int), f.fa.to_numpy(), o.fa.to_numpy()
    out = []
    for _ in range(reps):
        i, j = rng.integers(0, len(f), len(f)), rng.integers(0, len(o), len(o))
        c = fm[i].sum() * miss + (ffa[i].sum() + ofa[j].sum()) * FALSE_ALARM
        out.append(100 * (1 - c / (len(f) * miss)))
    return np.percentile(out, [2.5, 97.5])


def main():
    val, test = load("validation"), load("test")
    vrows, trows = [], []
    for m in val.model.unique():
        v = val[val.model == m]
        none_v = v.loc[v.fail_12m == 1, "CERT"].nunique()
        for pct in SIZES:
            cut = float(np.quantile(v.pred, 1 - pct / 100))
            ov = evaluate(v, v.pred >= cut)
            for sc, miss in MISS.items():
                vrows.append({"model": m, "name": NAMES[m], "scenario": sc, "validation_top_pct": pct, "cutoff": cut, **ov,
                              "total_cost": cost(ov, miss), "cost_no_watchlist": none_v * miss})
    vt = pd.DataFrame(vrows)
    vt.to_csv(TAB / "business_cost_validation.csv", index=False)

    best = vt.loc[vt.groupby(["model", "scenario"])["total_cost"].idxmin()]
    for _, r in best.iterrows():
        t = test[test.model == r.model]
        flag = t.pred >= r.cutoff
        b = per_bank(t, flag)
        o = summarize(b, int(flag.sum()), len(t), t.q.nunique())
        miss = MISS[r.scenario]
        none = o["failing_banks"] * miss
        lo, hi = boot_saving(b, miss)
        trows.append({"model": r.model, "name": r["name"], "scenario": r.scenario, "cutoff_chosen_on_validation": r.cutoff,
                      "validation_top_pct": r.validation_top_pct, **o, "test_cost": cost(o, miss),
                      "test_cost_no_watchlist": none, "saving_pct": 100 * (1 - cost(o, miss) / none),
                      "saving_ci_low": lo, "saving_ci_high": hi})
    tt = pd.DataFrame(trows).sort_values(["scenario", "test_cost"])
    tt.to_csv(TAB / "business_cost_test.csv", index=False)

    # step 5: a fixed-share list (top 2% every quarter) set in 2011-2014 does not adapt when failures become rarer
    fixed = []
    for m in ["XGBoost", "XGBoost_v2"]:
        for name, d in (("validation 2011-2014", val[val.model == m]), ("test 2015-2025", test[test.model == m])):
            n = d.groupby("q")["pred"].transform("size")
            flag = d.groupby("q")["pred"].rank(ascending=False, method="first") <= np.ceil(0.02 * n)
            o = evaluate(d, flag)
            none = o["failing_banks"] * MISS[BASE]
            fixed.append({"model": m, "period": name, "rule": "top 2% every quarter", **o, "cost_base": cost(o, MISS[BASE]),
                          "cost_no_watchlist_base": none, "saving_base_pct": 100 * (1 - cost(o, MISS[BASE]) / none)})
    pd.DataFrame(fixed).to_csv(TAB / "business_cost_fixed_list.csv", index=False)

    pd.set_option("display.width", 250)
    x = vt[(vt.model == "XGBoost") & (vt.scenario == BASE)]
    print(x[["validation_top_pct", "cutoff", "caught", "missed", "false_alarm_quarters", "precision_pct",
             "total_cost", "cost_no_watchlist"]].round(3).to_string(index=False))
    print(tt[["name", "scenario", "cutoff_chosen_on_validation", "flags_per_quarter", "caught", "missed",
              "false_alarm_quarters", "precision_pct", "test_cost", "test_cost_no_watchlist", "saving_pct",
              "saving_ci_low", "saving_ci_high"]].round(3).to_string(index=False))
    print(pd.DataFrame(fixed).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
