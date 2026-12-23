"""Thin client for the FDIC BankFind Suite API (free, no key required).

Docs: https://api.fdic.gov/banks/docs/
If the API cannot be reached, the app falls back to the bundled snapshot of the
latest quarter so the demo still works offline (the response says so).
"""
import os
import sys
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from features import RAW_FIELDS  # noqa: E402

BASE = "https://api.fdic.gov/banks"
ART = Path(os.environ.get("BANKSENTINEL_ART", HERE / "artifacts"))
TIMEOUT = 15


class FDICClient:
    def __init__(self, session=None):
        self.s = session or requests.Session()
        self._names = None
        self._raw = None

    def _get(self, path, params):
        r = self.s.get(f"{BASE}/{path}", params=params, timeout=TIMEOUT)
        r.raise_for_status()
        return [d["data"] for d in r.json().get("data", [])]

    # ---------------------------------------------------------------- live
    def search(self, term, limit=10):
        term = term.strip().replace('"', "")
        words = [w for w in term.split() if w]
        name_q = " AND ".join(f"NAME:*{w}*" for w in words) if words else "*"
        try:
            rows = self._get("institutions", {"filters": f"ACTIVE:1 AND ({name_q})",
                                              "fields": "CERT,NAME,CITY,STALP,ASSET,REPDTE",
                                              "sort_by": "ASSET", "sort_order": "DESC", "limit": limit})
            return rows, "live"
        except Exception:  # noqa: BLE001
            return self._offline_search(words, limit), "offline"

    def financials(self, cert, quarters=6):
        try:
            rows = self._get("financials", {"filters": f"CERT:{int(cert)}", "fields": ",".join(RAW_FIELDS),
                                            "sort_by": "REPDTE", "sort_order": "DESC", "limit": quarters})
            if rows:
                return pd.DataFrame(rows), "live"
        except Exception:  # noqa: BLE001
            pass
        return self._offline_raw(cert), "offline"

    def institution(self, cert):
        try:
            rows = self._get("institutions", {"filters": f"CERT:{int(cert)}",
                                              "fields": "CERT,NAME,CITY,STALP,ACTIVE,WEBADDR,ESTYMD", "limit": 1})
            return rows[0] if rows else {}
        except Exception:  # noqa: BLE001
            n = self._load_names()
            r = n[n["CERT"] == int(cert)]
            return r.iloc[0].to_dict() if len(r) else {}

    # ---------------------------------------------------------------- offline
    def _load_names(self):
        if self._names is None:
            self._names = pd.read_csv(ART / "offline_bank_names.csv")
        return self._names

    def _offline_search(self, words, limit):
        n = self._load_names()
        m = pd.Series(True, index=n.index)
        for w in words:
            m &= n["NAME"].str.contains(w, case=False, na=False)
        return n[m].sort_values("ASSET", ascending=False).head(limit).to_dict("records")

    def _offline_raw(self, cert):
        if self._raw is None:
            self._raw = pd.read_parquet(ART / "offline_raw_last6q.parquet")
        return self._raw[self._raw["CERT"].astype(int) == int(cert)].copy()
