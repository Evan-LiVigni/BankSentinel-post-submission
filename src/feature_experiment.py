"""Post-lock experiment: do extra call-report features, each added for a stated reason, help?

New FDIC fields were pulled on 2026-12-15 (data/raw/fdic_newfields_20261215.csv.gz).
Same rules as the SMOTE check: judge on validation (2011-2014); score the test (2015-2025)
only as a sensitivity check; the locked model and its config are not changed.

Run: python src/feature_experiment.py   (resumes from results/experiments/new_features/cache/)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FEATURES, SEED, TEST_YEARS, VAL_YEARS  # noqa: E402
from modeling import Prep, make_model, metrics, score_rows, train_rows  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "experiments" / "new_features"
CACHE = OUT / "cache"
NEWRAW = ROOT / "data" / "raw" / "fdic_newfields_20261215.csv.gz"
RAWP = ROOT / "data" / "interim" / "financials_raw.parquet"
PANEL = ROOT / "data" / "processed" / "banksentinel_panel.parquet"
PRED = ROOT / "results" / "predictions"

# feature -> (FDIC fields, reason it should matter)
NEW = {
    "restructured_loans_to_loans": ("RSLNLTOT / LNLSGR",
        "Loans whose terms were softened are not counted as late, so they hide problem loans."),
    "unpledged_securities_to_assets": ("(SC - SCPLEDGE) / ASSET",
        "Pledged bonds cannot be sold in a run; unpledged bonds are the real cash cushion."),
    "long_term_assets_to_assets": ("ASSTLT / ASSET",
        "Assets locked up for 5+ years lose value when rates rise: rate risk before losses show."),
    "dividends_to_equity": ("EQCDIV (annualized) / EQ",
        "Capital paid out to owners can no longer absorb losses."),
    "insider_loans_to_equity": ("LNEXAMT / EQ",
        "Lending to the bank's own executives is a classic sign of insider abuse and fraud."),
    "unused_commitments_to_assets": ("UC / ASSET",
        "Customers draw their credit lines in bad times, draining the bank's cash."),
    "other_borrowings_change_yoy": ("change in OTHBRF / ASSET over 4 quarters",
        "Banks losing deposits replace them with borrowed money."),
    "uninsured_change_yoy": ("change in DEPUNINS / DEP over 4 quarters",
        "Large uninsured depositors leave first when a bank looks shaky."),
}
DROPPED = {"listing_service_deposits_to_deposits": "DEPLSNB is blank for every bank before 2011, so the "
           "training years (2000-2010) have nothing to learn from."}
NEW_FEATURES = list(NEW)
VARIANTS = {"XGBoost_plus_new": ("XGBoost", {"max_depth": 5, "n_estimators": 300}),
            "Logistic_plus_new": ("Logistic", {"C": 0.01})}
BASELINES = {"XGBoost": 2, "Logistic": 0}


def div(a, b):
    out = 100.0 * a / b.where(b != 0)
    return out.replace([np.inf, -np.inf], np.nan)


def build_new_features():
    new = pd.read_csv(NEWRAW, dtype={"REPDTE": str})
    raw = pd.read_parquet(RAWP, columns=["CERT", "REPDTE", "ASSET", "EQ", "LNLSGR", "SC", "DEP", "OTHBRF", "DEPUNINS"])
    for d in (new, raw):
        d["CERT"] = pd.to_numeric(d["CERT"], errors="coerce").astype("Int64")
        d["REPDTE"] = d["REPDTE"].astype(str).str.replace(r"\.0$", "", regex=True)
    for c in raw.columns[2:]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    df = raw.merge(new, on=["CERT", "REPDTE"], how="left", validate="one_to_one")
    df["q"] = pd.PeriodIndex(pd.to_datetime(df["REPDTE"], format="%Y%m%d"), freq="Q")
    qn = df["q"].dt.quarter
    f = df[["CERT", "q"]].copy()
    f["restructured_loans_to_loans"] = div(df["RSLNLTOT"], df["LNLSGR"])
    f["unpledged_securities_to_assets"] = div((df["SC"] - df["SCPLEDGE"]).clip(lower=0), df["ASSET"])
    f["long_term_assets_to_assets"] = div(df["ASSTLT"], df["ASSET"])
    f["dividends_to_equity"] = div(df["EQCDIV"] * 4 / qn, df["EQ"])  # EQCDIV is year to date
    f["insider_loans_to_equity"] = div(df["LNEXAMT"], df["EQ"])
    f["unused_commitments_to_assets"] = div(df["UC"], df["ASSET"])
    f["listing_service_deposits_to_deposits"] = div(df["DEPLSNB"], df["DEP"])
    bor, unins = div(df["OTHBRF"], df["ASSET"]), div(df["DEPUNINS"], df["DEP"])
    lag = pd.DataFrame({"CERT": df["CERT"], "q": df["q"] + 4, "bor_l4": bor, "unins_l4": unins})
    m = df[["CERT", "q"]].merge(lag, on=["CERT", "q"], how="left")
    f["other_borrowings_change_yoy"] = bor.to_numpy() - m["bor_l4"].to_numpy()
    f["uninsured_change_yoy"] = unins.to_numpy() - m["unins_l4"].to_numpy()
    f["q"] = f["q"].astype(str)
    return f


def coverage(f):
    """Share of banks with a value, by year, to spot reporting gaps and breaks."""
    g = f.assign(year=f["q"].str[:4].astype(int))
    cols = NEW_FEATURES + list(DROPPED)
    cov = g.groupby("year")[cols].apply(lambda x: x.notna().mean()).round(3)
    pos = g.groupby("year")[["restructured_loans_to_loans", "dividends_to_equity", "insider_loans_to_equity"]] \
        .apply(lambda x: (x > 0).mean()).round(3).add_suffix("_share_above_0")
    out = cov.join(pos)
    out.to_csv(OUT / "new_feature_coverage_by_year.csv")
    return out


def run(panel):
    years = [(y, "validation") for y in VAL_YEARS] + [(y, "test") for y in TEST_YEARS]
    feats = FEATURES + NEW_FEATURES
    for name, (fam, params) in VARIANTS.items():
        for year, part in years:
            fp = CACHE / f"{name}_{year}.parquet"
            if fp.exists():
                continue
            t0 = time.time()
            tr, te = train_rows(panel, year), score_rows(panel, year, part)
            prep = Prep(feats, linear=(fam == "Logistic")).fit(tr)
            model = make_model(fam, params)
            model.fit(prep.transform(tr), tr["fail_12m"].to_numpy())
            pred = model.predict_proba(prep.transform(te))[:, 1]
            te[["CERT", "q", "fail_12m", "days_to_failure"]].assign(model=name, year=year, split=part, pred=pred) \
                .to_parquet(fp, index=False)
            if fam == "XGBoost":  # tree-SHAP contributions of the new features on this year's rows
                import xgboost as xgb
                contrib = model.get_booster().predict(xgb.DMatrix(prep.transform(te)), pred_contribs=True)[:, :-1]
                pd.DataFrame({"feature": feats, "mean_abs_contribution": np.abs(contrib).mean(0),
                              "mean_contribution_on_failures": contrib[te["fail_12m"].to_numpy() == 1].mean(0)
                              if te["fail_12m"].sum() else np.nan}) \
                    .assign(year=year, split=part).to_parquet(CACHE / f"shap_{year}.parquet", index=False)
            print({"variant": name, "year": year, "seconds": round(time.time() - t0, 1)}, flush=True)


def baselines():
    val = pd.read_parquet(PRED / "validation_predictions.parquet")
    test = pd.read_parquet(PRED / "test_predictions.parquet")
    rows = []
    for fam, cfg in BASELINES.items():
        v = val[(val.model == fam) & (val.cfg == cfg)].assign(split="validation")
        t = test[test.model == fam].assign(split="test")
        rows.append(pd.concat([v, t])[["CERT", "q", "fail_12m", "days_to_failure", "year", "split", "pred"]]
                    .assign(model=f"{fam}_locked_58_features"))
    return pd.concat(rows)


def paired_ci(a, b, reps=500, seed=SEED):
    m = a.merge(b[["CERT", "q", "pred"]], on=["CERT", "q"], suffixes=("", "_b")).reset_index(drop=True)
    y, s1, s2 = m["fail_12m"].to_numpy(), m["pred"].to_numpy(), m["pred_b"].to_numpy()
    groups = list(m.groupby("CERT").indices.values())
    rng, d = np.random.default_rng(seed), []
    for _ in range(reps):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if y[idx].sum():
            d.append(average_precision_score(y[idx], s1[idx]) - average_precision_score(y[idx], s2[idx]))
    return (average_precision_score(y, s1) - average_precision_score(y, s2),
            float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)))


def summarize():
    new = pd.concat([pd.read_parquet(f) for f in sorted(CACHE.glob("*_plus_new_*.parquet"))])
    allp = pd.concat([baselines(), new])
    rows = []
    for (split, model), g in allp.groupby(["split", "model"]):
        m = metrics(g)
        rows.append({"split": split, "model": model, **{k: m[k] for k in (
            "rows", "positives", "failing_banks", "ROC_AUC", "PR_AUC", "Brier", "recall_top2pct",
            "banks_caught_top2pct", "median_lead_days_top2pct")}})
    tab = pd.DataFrame(rows).sort_values(["split", "model"], ascending=[False, True])
    tab.to_csv(OUT / "new_features_comparison.csv", index=False)
    cis = []
    for split in ("validation", "test"):
        for name, (fam, _) in VARIANTS.items():
            a = allp[(allp.split == split) & (allp.model == name)]
            b = allp[(allp.split == split) & (allp.model == f"{fam}_locked_58_features")]
            pt, lo, hi = paired_ci(a, b)
            cis.append({"split": split, "variant": name, "PR_AUC_diff_vs_locked": pt, "CI_low": lo, "CI_high": hi})
    ci = pd.DataFrame(cis)
    ci.to_csv(OUT / "new_features_vs_locked_pr_auc_ci.csv", index=False)
    shap = pd.concat([pd.read_parquet(f) for f in sorted(CACHE.glob("shap_*.parquet"))])
    imp = shap.groupby(["split", "feature"])["mean_abs_contribution"].mean().unstack(0)
    imp["rank_validation"] = imp["validation"].rank(ascending=False).astype(int)
    imp["rank_test"] = imp["test"].rank(ascending=False).astype(int)
    imp = imp.sort_values("validation", ascending=False)
    imp.to_csv(OUT / "importance_with_new_features.csv")
    pd.set_option("display.width", 220)
    print(tab.round(4).to_string(index=False))
    print(ci.round(4).to_string(index=False))
    print(imp.loc[NEW_FEATURES].round(4).sort_values("rank_validation").to_string())
    print("features in model:", len(imp))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    f = build_new_features()
    print(coverage(f).to_string())
    if "--coverage" in sys.argv:
        sys.exit()
    panel = pd.read_parquet(PANEL).merge(f[["CERT", "q"] + NEW_FEATURES], on=["CERT", "q"], how="left",
                                          validate="one_to_one")
    if "--summary" not in sys.argv:
        run(panel)
    summarize()
