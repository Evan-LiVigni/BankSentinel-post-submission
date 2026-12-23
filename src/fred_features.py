"""State unemployment and house-price features from FRED/ALFRED, as they were known at each prediction date.

Source: data/raw/fred_state_vintages_20261217.csv.gz, every real-time period (ALFRED vintage) of
  {ST}UR     state unemployment rate, monthly, seasonally adjusted (BLS LAUS)
  {ST}STHPI  FHFA all-transactions house price index by state, quarterly
for the 50 states and DC (pulled with the FRED API, output_type=1; manifest next to the file).
Territories (PR, GU, VI, AS, FM) have no ALFRED history, so their values are left blank.

Features, keyed by (prediction date p, state):
  state_unemp_change_1y  latest published unemployment rate minus the rate 12 months earlier (pp)
  state_hpi_change_1y    % change of the latest published house price index over 4 quarters
Both values in a pair come from the SAME vintage, so a revision can never mix old and new numbers.

Timing (no leakage):
  * p on or after the series' first ALFRED vintage (unemployment: 2005-2007 by state, house prices:
    2008-05-22): use the vintage in force at p, i.e. only numbers published by p, as first published or
    as revised by then. Every scored row (2008-2010 check and 2011-2014 validation) is in this case.
  * p before the first vintage (training rows only, 2000-2007): use the first vintage, cut off by the
    longest publication delay seen in the real-time data (unemployment 3 months, house prices 5 months,
    i.e. the previous quarter). These numbers include revisions made before 2007/2008. All of them were
    published before any validation model (first fit at the start of 2011) is trained, so validation
    stays clean; for the 2008 model in the early check the house-price vintage (May 2008) is a few months
    later than its training date, a small look-ahead noted in the write-up.
Run: python src/fred_features.py  -> data/processed/fred_state_features.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import PROCESSED, RAW  # noqa: E402

VINTAGES = RAW / "fred_state_vintages_20261217.csv.gz"
OUT = PROCESSED / "fred_state_features.csv"
LAG_MONTHS = {"unemployment": 3, "hpi": 5}   # longest delay in the real-time data (obs date -> prediction date)
BACK = {"unemployment": pd.DateOffset(months=12), "hpi": pd.DateOffset(months=12)}
NAMES = {"unemployment": "state_unemp_change_1y", "hpi": "state_hpi_change_1y"}
FIRST_P, LAST_P = pd.Period("2000Q2", "Q"), pd.Period("2026Q4", "Q")


def load():
    d = pd.read_csv(VINTAGES, dtype={"value": str})
    d = d[d["value"] != "."].copy()
    d["value"] = d["value"].astype(float)
    d["date"] = pd.to_datetime(d["date"])
    d["rs"] = pd.to_datetime(d["realtime_start"])
    d["re"] = pd.to_datetime(d["realtime_end"].replace("9999-12-31", "2262-01-01"))
    return d


def one_series(s, kind):
    first = s["rs"].min()
    first_vintage = s[s["rs"] == first]
    rows = []
    for pq in pd.period_range(FIRST_P, LAST_P, freq="Q"):
        p = pq.to_timestamp(how="end").normalize()
        if p >= first:
            v = s[(s["rs"] <= p) & (s["re"] >= p)]
            source, vintage = "as published by p", v["rs"].max()
        else:
            cutoff = (p.to_period("M") - LAG_MONTHS[kind]).to_timestamp()
            v = first_vintage[first_vintage["date"] <= cutoff]
            source, vintage = "first vintage, lagged", first
        if v.empty:
            continue
        ser = v.set_index("date")["value"]
        last = ser.index.max()
        prev = last - BACK[kind]
        if prev not in ser.index:
            continue
        now, then = ser[last], ser[prev]
        val = now - then if kind == "unemployment" else 100 * (now / then - 1)
        rows.append({"pred_date": p, "obs_date": last, "vintage": vintage, "source": source, "value": val})
    return pd.DataFrame(rows)


def build():
    d = load()
    parts = []
    for (kind, state), s in d.groupby(["kind", "state"]):
        f = one_series(s, kind).assign(kind=kind, STALP=state)
        parts.append(f)
    long = pd.concat(parts, ignore_index=True)
    # timing checks: real-time rows use a vintage published by p; lagged rows respect the publication delay
    rt = long["source"] == "as published by p"
    assert (long.loc[rt, "vintage"] <= long.loc[rt, "pred_date"]).all()
    lag = (long["pred_date"].dt.to_period("M") - long["obs_date"].dt.to_period("M")).apply(lambda x: x.n)
    assert (lag[~rt] >= long.loc[~rt, "kind"].map(LAG_MONTHS)).all()
    wide = long.pivot_table(index=["pred_date", "STALP"], columns="kind", values="value").rename(columns=NAMES)
    src = long.pivot_table(index=["pred_date", "STALP"], columns="kind", values="source", aggfunc="first")
    src.columns = [NAMES[c] + "_source" for c in src.columns]
    out = wide.join(src).reset_index()
    out.to_csv(OUT, index=False)
    return out, long


def add_fred(panel, path=OUT):
    """Join the FRED features to the panel on (prediction date, state)."""
    f = pd.read_csv(path, parse_dates=["pred_date"])[["pred_date", "STALP"] + list(NAMES.values())]
    return panel.merge(f, on=["pred_date", "STALP"], how="left")


if __name__ == "__main__":
    out, long = build()
    print(out.shape)
    print(long.groupby(["kind", "source"]).agg(rows=("value", "size"), first_p=("pred_date", "min"),
                                                last_p=("pred_date", "max")).to_string())
    print(out.groupby(out.pred_date.dt.year)[list(NAMES.values())].median().round(2).to_string())
