"""Benford's law digit tests on call-report numbers, as a possible fraud signal.

Benford's law: in many real-world sets of numbers that span several orders of magnitude, the first digit
is 1 about 30% of the time and 9 under 5% (P(d) = log10(1 + 1/d)). Numbers people make up tend not to
follow it, so auditors use large deviations as a red flag.

Two scores per bank-quarter, each over the bank's own last 8 quarterly reports (q-7 to q, so nothing
from after the report quarter is used):
  benford_loanquality: first digits of 24 loan-quality numbers: 30-89 days past due, 90+ days past due,
      nonaccrual and gross charge-offs for 1-4 family, multifamily, nonfarm nonresidential, construction,
      consumer and C&I loans. Same set and 8-quarter window as the FDIC's own study (O'Keefe and Yom,
      FDIC CFR WP 2017-06). Reason: insiders hiding bad loans have to invent past-due and charge-off numbers.
      Needs at least 40 numbers, as in that study.
  benford_broad: first digits of 37 balance-sheet and income items (amounts of $10K or more).
      Reason: manipulated totals (Grammatikos and Papanikolaou 2021 found more of it at problem banks).
Each score is the mean absolute deviation (MAD) from Benford divided by the MAD a truly Benford sample
of the same size would show on average, so 1 means "as expected" and bigger means further off.

Judged like every other experiment: on validation (2011-2014) against version 2. Known fraud failures
are checked descriptively: two in the training years (Orion Bank and FirstCity Bank, 2009) and the
three test-period fraud failures (no model is scored on test years; the formulas were fixed first).
Run: python src/benford.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import EARLY_YEARS, FEATURES_V2, PRED, PROCESSED, VAL_YEARS  # noqa: E402
from modeling import Prep, make_model, metrics, score_rows, train_rows  # noqa: E402
from results_table import paired_diff, record  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "experiments" / "benford"
CACHE = OUT / "cache"
LQ_RAW = ROOT / "data" / "raw" / "fdic_loanquality_20261215.csv.gz"
RAWP = ROOT / "data" / "interim" / "financials_raw.parquet"
CATS = ["RERES", "REMULT", "RENRES", "RECONS", "CON", "CI"]
LQ_FIELDS = [p + c for p in ("P3", "P9", "NA", "DR") for c in CATS]
BROAD_FIELDS = ["ASSET", "LIAB", "DEP", "EQ", "LNLSNET", "LNLSGR", "SC", "SCAA", "SCAF", "SCHA", "SCHF", "CHBAL",
                "FREPO", "COREDEP", "BRO", "DEPUNINS", "DEPINS", "OTHBRF", "ORE", "INTAN", "NAASSET", "P3ASSET",
                "P9ASSET", "LNRECONS", "LNRENRES", "LNREMULT", "LNRERES", "LNAG", "LNCI", "LNCON", "NETINC",
                "RSLNLTOT", "SCPLEDGE", "ASSTLT", "EQCDIV", "LNEXAMT", "UC"]
BENFORD = np.log10(1 + 1 / np.arange(1, 10))
WINDOW = 8
FRAUD_BANKS = [  # (name, FDIC cert, failure date, period); fraud confirmed by prosecutors or the FDIC/OCC
    ("Orion Bank (FL)", 22427, "2009-11-13", "train"), ("FirstCity Bank (GA)", 18243, "2009-03-20", "train"),
    ("Washington Federal Bank for Savings (IL)", 30570, "2017-12-15", "test"),
    ("Enloe State Bank (TX)", 10716, "2019-05-31", "test"), ("First National Bank of Lindsay (OK)", 4134, "2024-10-18", "test")]
XGB = {"max_depth": 5, "n_estimators": 300}
NEW = ["benford_loanquality", "benford_broad"]


def first_digit_counts(values, min_value):
    """values: 2-D array (rows x fields) -> counts of first digits 1..9 per row."""
    v = np.abs(values.astype(float))
    ok = np.isfinite(v) & (v >= min_value)
    v = np.where(ok, v, 1.0)
    d = np.floor(v / 10 ** np.floor(np.log10(v))).astype(int)
    counts = np.zeros((values.shape[0], 9))
    for k in range(1, 10):
        counts[:, k - 1] = ((d == k) & ok).sum(axis=1)
    return counts


def rolling_counts(keys, counts):
    """Sum each bank's digit counts over its reports in quarters q-7..q (quarters it did not file are skipped)."""
    base = keys[["CERT", "q"]].reset_index(drop=True)
    total = np.zeros_like(counts)
    lagged = pd.DataFrame(counts, columns=range(9)).assign(CERT=base["CERT"].to_numpy(), q=base["q"].to_numpy())
    for k in range(WINDOW):
        sh = lagged.assign(q=lagged["q"] + k)
        m = base.merge(sh, on=["CERT", "q"], how="left")
        total += m[list(range(9))].fillna(0).to_numpy()
    return total


def excess_mad(counts, min_n):
    n = counts.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = counts / n[:, None]
        mad = np.abs(share - BENFORD).mean(axis=1)
        expected = np.mean(np.sqrt(2 * BENFORD * (1 - BENFORD) / np.pi)) / np.sqrt(n)
        score = mad / expected
    return np.where(n >= min_n, score, np.nan), n, mad


def build():
    lq = pd.read_csv(LQ_RAW, dtype={"REPDTE": str})
    raw = pd.read_parquet(RAWP, columns=["CERT", "REPDTE"] + BROAD_FIELDS)
    for d in (lq, raw):
        d["CERT"] = pd.to_numeric(d["CERT"]).astype(int)
        d["q"] = pd.PeriodIndex(pd.to_datetime(d["REPDTE"].astype(str), format="%Y%m%d"), freq="Q")
    raw[BROAD_FIELDS] = raw[BROAD_FIELDS].apply(pd.to_numeric, errors="coerce")
    df = raw.merge(lq.drop(columns="REPDTE"), on=["CERT", "q"], how="left", validate="one_to_one")
    lq_c = first_digit_counts(df[LQ_FIELDS].to_numpy(), 1)
    br_c = first_digit_counts(df[BROAD_FIELDS].to_numpy(), 10)
    out = df[["CERT", "q"]].copy()
    out["benford_loanquality"], out["lq_n"], out["lq_mad"] = excess_mad(rolling_counts(df, lq_c), 40)
    out["benford_broad"], out["broad_n"], out["broad_mad"] = excess_mad(rolling_counts(df, br_c), 100)
    nat = df.assign(year=df["q"].dt.year)
    conf = []
    for year, g in nat.groupby("year"):
        for name, c in (("loan quality", lq_c[g.index]), ("broad", br_c[g.index])):
            tot = c.sum(axis=0)
            conf.append({"year": year, "set": name, "numbers": int(tot.sum()),
                         "MAD": float(np.abs(tot / tot.sum() - BENFORD).mean()),
                         **{f"d{k}": round(float(tot[k - 1] / tot.sum()), 4) for k in range(1, 10)}})
    out["q"] = out["q"].astype(str)
    return out, pd.DataFrame(conf)


def walk(panel, feats, years, partition, tag):
    fp = CACHE / f"v2_plus_benford_{tag}.parquet"
    if fp.exists():
        return pd.read_parquet(fp)
    recs = []
    for yr in years:
        t0 = time.time()
        tr, te = train_rows(panel, yr), score_rows(panel, yr, partition)
        prep = Prep(feats, linear=False).fit(tr)
        m = make_model("XGBoost", XGB)
        m.fit(prep.transform(tr), tr["fail_12m"].to_numpy())
        recs.append(te[["CERT", "q", "fail_12m", "days_to_failure"]].assign(
            model="v2_plus_benford", year=yr, pred=m.predict_proba(prep.transform(te))[:, 1]))
        print(tag, yr, round(time.time() - t0, 1), "s", flush=True)
    out = pd.concat(recs, ignore_index=True)
    out.to_parquet(fp, index=False)
    return out


def fraud_check(panel):
    rows = []
    for name, cert, fdate, period in FRAUD_BANKS:
        b = panel[(panel["CERT"] == cert) & (panel["pred_date"] < pd.Timestamp(fdate))].sort_values("q")
        if b.empty:
            rows.append({"bank": name, "period": period, "CERT": cert, "note": "no usable report"})
            continue
        last = b.iloc[-1]
        same = panel[(panel["q"] == last["q"]) & ~panel["not_at_risk"]]
        r = {"bank": name, "period": period, "CERT": cert, "report_quarter": last["q"]}
        for f in NEW:
            ok = pd.notna(last[f])
            r[f] = round(float(last[f]), 2) if ok else None
            r[f + "_riskiest_pct"] = round(100 * float((same[f] > last[f]).mean()), 1) if ok else None
        rows.append(r)
    return pd.DataFrame(rows)


def failing_vs_not(panel):
    """Training and validation years only: where do failing banks' scores sit within their quarter?"""
    lab = panel[(panel["fail_12m"] >= 0) & ~panel["not_at_risk"] & panel["partition"].isin(["train", "validation"])].copy()
    out = []
    for f in NEW:
        lab[f + "_pct"] = 100 * lab.groupby("q")[f].rank(pct=True, ascending=False)
        g = lab.groupby(["partition", "fail_12m"]).agg(median_score=(f, "median"), median_riskiest_pct=(f + "_pct", "median"),
                                                       share_scored=(f, lambda s: s.notna().mean()))
        out.append(g.assign(feature=f))
    return pd.concat(out).reset_index()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    feats, conf = build()
    conf.to_csv(OUT / "benford_national_conformity_by_year.csv", index=False)
    panel = pd.read_parquet(PROCESSED / "banksentinel_panel.parquet")
    panel = panel.merge(feats[["CERT", "q"] + NEW], on=["CERT", "q"], how="left", validate="one_to_one")
    pd.set_option("display.width", 220)
    print(conf[conf["year"].isin([2000, 2005, 2009, 2012, 2016, 2020, 2024])][["year", "set", "numbers", "MAD"]].round(4).to_string(index=False))
    fv = failing_vs_not(panel)
    fv.to_csv(OUT / "benford_failing_vs_not_train_val.csv", index=False)
    print(fv.round(3).to_string(index=False))
    fc = fraud_check(panel)
    fc.to_csv(OUT / "benford_fraud_bank_check.csv", index=False)
    print(fc.to_string(index=False))

    base = {"validation": pd.read_parquet(PRED / "v2_validation_predictions.parquet"),
            "early_2008_2010": pd.read_parquet(PRED / "v2_early_2008_2010_predictions.parquet")}
    rows = []
    for tag, years, part in [("validation", VAL_YEARS, "validation"), ("early_2008_2010", EARLY_YEARS, None)]:
        d = walk(panel, FEATURES_V2 + NEW, years, part, tag)
        m, df = metrics(d), paired_diff(d, base[tag])
        rows.append({"split": tag, "PR_AUC": m["PR_AUC"], "v2_PR_AUC": metrics(base[tag])["PR_AUC"],
                     "diff": df["diff"], "CI_low": df["ci_low"], "CI_high": df["ci_high"],
                     "banks_caught_top2pct": m["banks_caught_top2pct"]})
        if tag == "validation":
            record("Evan", "v2_plus_benford", "v2 + two Benford digit scores (loan quality, broad), 8-quarter window", d)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "benford_model_results.csv", index=False)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
