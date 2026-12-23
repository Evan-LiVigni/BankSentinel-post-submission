"""Build the bank-quarter modeling panel from the raw FDIC pull.

Steps: extract the untouched raw archive -> load call-report fields for every
bank and quarter (1999Q4-2026Q3) -> compute features -> attach the 12-month
failure target using the publication-lag rule in config.py -> save.
"""
import json
import tarfile

import numpy as np
import pandas as pd

from config import (FDIC_FIX, FDIC_RAW, FEATURES, FEATURES_V2, NEWFIELDS_ARCHIVE, RAW_FIX_ARCHIVE, FIRST_Q, HORIZON_Q, INTERIM, LAST_LABELED_Q, LIVE_Q,
                    PROCESSED, PUB_LAG_Q, RAW, RAW_ARCHIVE, TAB, TRAIN_END_Y, VAL_YEARS)
from features import RAW_FIELDS, add_environment, bank_level_features, environment_table, prepare_raw


RAW_SHA256 = {RAW_ARCHIVE: "400ea0da8fb319231a4e85cf44a41c1b6327d7888a7a9faede412eb164e49139"}


def join_parts():
    """GitHub limits files to 100 MB, so the main archive is stored as numbered parts in data/raw/parts/.
    Rebuild it once and check its SHA-256 against the original pull."""
    import hashlib
    target = RAW / RAW_ARCHIVE
    if target.exists():
        return
    parts = sorted((RAW / "parts").glob(RAW_ARCHIVE + ".part*"))
    if not parts:
        raise FileNotFoundError(f"{target} not found and no parts in {RAW / 'parts'}")
    h = hashlib.sha256()
    with open(target, "wb") as out:
        for part in parts:
            b = part.read_bytes()
            h.update(b)
            out.write(b)
    if h.hexdigest() != RAW_SHA256[RAW_ARCHIVE]:
        target.unlink()
        raise ValueError("Rebuilt archive does not match the original SHA-256")


def extract():
    join_parts()
    for arc, folder in ((RAW_ARCHIVE, FDIC_RAW), (RAW_FIX_ARCHIVE, FDIC_FIX)):
        if not (folder / "manifest.json").exists():
            with tarfile.open(RAW / arc, "r:gz") as t:
                t.extractall(RAW, filter="data")
    return json.loads((FDIC_RAW / "manifest.json").read_text())


def read_strict(path):
    """Read a CSV and fail loudly if any row has the wrong number of fields."""
    import csv
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    bad = [i for i, r in enumerate(rows) if len(r) != len(rows[0])]
    if bad:
        raise ValueError(f"{path.name}: {len(bad)} malformed rows, first at line {bad[0] + 1}")
    return pd.DataFrame(rows[1:], columns=rows[0])


def add_v2_fields(raw):
    """Join the 6 version-2 call-report fields (separate pull, same CERT/REPDTE keys)."""
    new = pd.read_csv(NEWFIELDS_ARCHIVE, dtype=str).drop(columns=["DEPLSNB"], errors="ignore")
    raw = raw.drop(columns=[c for c in new.columns if c not in ("CERT", "REPDTE") and c in raw.columns])
    out = raw.merge(new, on=["CERT", "REPDTE"], how="left", validate="one_to_one")
    assert len(out) == len(raw)
    return out


def load_financials():
    cache = INTERIM / "financials_raw.parquet"
    if cache.exists():
        raw = pd.read_parquet(cache)
        if "RSLNLTOT" not in raw.columns:
            raw = add_v2_fields(raw)
            raw.to_parquet(cache, index=False)
        return raw
    frames = []
    for f in sorted((FDIC_RAW / "financials").glob("financials_*.csv")):
        fix = FDIC_FIX / "financials" / f.name
        # the five quarters with more than 10,000 banks were paged; their joined CSV
        # pages lack a newline at the seam, so the clean JSON re-pull is used instead
        d = read_strict(fix if fix.exists() else f)
        frames.append(d[[c for c in RAW_FIELDS if c in d.columns]])
    raw = add_v2_fields(pd.concat(frames, ignore_index=True))
    raw.to_parquet(cache, index=False)
    return raw


def load_failures():
    f = read_strict(FDIC_RAW / "failures.csv")
    f["CERT"] = pd.to_numeric(f["CERT"], errors="coerce").astype("Int64")
    f["FAILDATE"] = pd.to_datetime(f["FAILDATE"], format="%m/%d/%Y", errors="coerce")
    f["QBFASSET"] = pd.to_numeric(f["QBFASSET"], errors="coerce")
    f["COST"] = pd.to_numeric(f["COST"], errors="coerce")
    f = f.rename(columns={"PSTALP": "FAIL_STALP"})
    return f


def load_institutions():
    i = read_strict(FDIC_FIX / "institutions.csv")   # main-pull file has misaligned pages
    i["CERT"] = pd.to_numeric(i["CERT"], errors="coerce").astype("Int64")
    i["ENDEFYMD"] = pd.to_datetime(i["ENDEFYMD"], errors="coerce", format="mixed")
    return i[["CERT", "NAME", "CITY", "STALP", "ACTIVE", "ENDEFYMD", "CHANGEC1", "BKCLASS", "WEBADDR"]].rename(
        columns={"STALP": "INST_STALP", "BKCLASS": "INST_BKCLASS"})


def partition(q):
    y = q.year
    if q > LIVE_Q:
        return "future"
    if q > LAST_LABELED_Q:
        return "live_unlabeled"
    if y <= TRAIN_END_Y:
        return "train"
    if y in VAL_YEARS:
        return "validation"
    return "test"


def build(force=False):
    out = PROCESSED / "banksentinel_panel.parquet"
    if out.exists() and not force:
        return pd.read_parquet(out)
    manifest = extract()
    raw = prepare_raw(load_financials())
    fails_all = load_failures()
    fails = fails_all[fails_all["RESTYPE"].str.upper() == "FAILURE"].copy()
    inst = load_institutions()

    # one failure date per CERT (a charter can fail only once)
    fdate = fails.dropna(subset=["CERT"]).groupby("CERT")["FAILDATE"].min()

    feats = bank_level_features(raw)
    env_fail = fails[["CERT", "FAILDATE", "FAIL_STALP"]].rename(columns={"FAIL_STALP": "STALP"})
    env = environment_table(raw, env_fail)
    env.to_parquet(PROCESSED / "environment_by_state_quarter.parquet", index=False)
    feats = add_environment(raw, feats, env)

    panel = pd.concat([raw[["CERT", "REPDTE", "q", "STALP", "BKCLASS", "ASSET"]], feats], axis=1)
    panel = panel[(panel["q"] >= FIRST_Q) & (panel["q"] <= LIVE_Q)].copy()
    panel["pred_date"] = (panel["q"] + PUB_LAG_Q).dt.end_time.dt.normalize()
    panel["window_end"] = panel["pred_date"] + pd.DateOffset(months=3 * HORIZON_Q)
    panel["fail_date"] = panel["CERT"].map(fdate)
    panel = panel.merge(inst[["CERT", "NAME", "CITY", "ENDEFYMD", "ACTIVE"]], on="CERT", how="left")

    # rows that are not actionable: bank already failed or closed by the prediction date
    failed_before = panel["fail_date"].notna() & (panel["fail_date"] <= panel["pred_date"])
    closed_before = panel["fail_date"].isna() & panel["ENDEFYMD"].notna() & (panel["ENDEFYMD"] <= panel["pred_date"])
    panel["not_at_risk"] = failed_before | closed_before

    y = panel["fail_date"].notna() & (panel["fail_date"] > panel["pred_date"]) & (panel["fail_date"] <= panel["window_end"])
    panel["fail_12m"] = y.astype(int)
    panel["days_to_failure"] = (panel["fail_date"] - panel["pred_date"]).dt.days.where(y)
    panel["partition"] = panel["q"].map(partition)
    panel.loc[panel["partition"].isin(["live_unlabeled", "future"]), "fail_12m"] = -1
    panel["q"] = panel["q"].astype(str)
    panel = panel.sort_values(["q", "CERT"]).reset_index(drop=True)
    panel.to_parquet(out, index=False)

    # small artefacts
    fails_all.to_csv(PROCESSED / "fdic_failures_all.csv", index=False)
    summarize(panel, fails, manifest)
    return panel


def summarize(panel, fails, manifest):
    usable = panel[~panel["not_at_risk"]]
    lab = usable[usable["fail_12m"] >= 0]
    by_part = lab.groupby("partition").agg(rows=("CERT", "size"), banks=("CERT", "nunique"),
                                           quarters=("q", "nunique"), positive_rows=("fail_12m", "sum"),
                                           failing_banks=("fail_12m", lambda s: lab.loc[s.index][s == 1]["CERT"].nunique()))
    by_part["positive_rate_pct"] = 100 * by_part["positive_rows"] / by_part["rows"]
    fy = fails.assign(year=fails["FAILDATE"].dt.year).groupby("year").size()
    info = {
        "raw_financial_rows": int(sum(r["count"] for r in manifest["requests"] if r["file"].startswith("financials"))),
        "panel_rows_2000Q1_2026Q3": int(len(panel)),
        "rows_not_at_risk_dropped": int(panel["not_at_risk"].sum()),
        "unique_banks": int(panel["CERT"].nunique()),
        "labeled_rows": int(len(lab)),
        "live_rows_2025Q3_2026Q3": int((usable["partition"] == "live_unlabeled").sum()),
        "failures_since_2000": int((fails["FAILDATE"].dt.year >= 2000).sum()),
        "failures_by_year": {int(k): int(v) for k, v in fy[fy.index >= 2000].items()},
        "partitions": json.loads(by_part.to_json(orient="index")),
        "feature_count": len(FEATURES),
        "feature_count_version2": len(FEATURES_V2),
        "missing_rate_by_feature_pct": {c: round(100 * float(lab[c].isna().mean()), 2) for c in FEATURES_V2},
        "retrieved_utc": manifest["retrieved_utc"],
    }
    (TAB / "dataset_summary.json").write_text(json.dumps(info, indent=2))
    print(json.dumps({k: v for k, v in info.items() if k != "missing_rate_by_feature_pct"}, indent=2))


if __name__ == "__main__":
    build(force=True)
