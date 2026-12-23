"""Score one bank from raw FDIC call-report rows using the trained model."""
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from features import bank_level_features, prepare_raw  # noqa: E402

ART = Path(os.environ.get("BANKSENTINEL_ART", HERE / "artifacts"))
ENV_COLS = ["state_median_noncurrent", "state_median_roa", "state_failures_past_year", "national_failures_past_year"]
HISTORY = ["leverage_ratio", "noncurrent_loans_ratio", "roa", "uninsured_to_deposits", "texas_ratio",
           "htm_unrealized_to_equity"]
TABLE = ["leverage_ratio", "tangible_equity_ratio", "noncurrent_loans_ratio", "texas_ratio", "roa",
         "net_interest_margin", "loans_to_deposits", "uninsured_to_deposits", "brokered_to_deposits",
         "htm_unrealized_to_equity", "cre_to_capital", "asset_growth_yoy"]


class Scorer:
    def __init__(self):
        portable = ART / "model_xgb.json"
        if portable.exists():   # XGBoost's own format loads on any OS / Python (see src/export_portable_model.py)
            from xgboost import XGBClassifier
            parts = joblib.load(ART / "model_parts.joblib")
            model = XGBClassifier()
            model.load_model(portable)
            self.model, self.prep, self.meta = model, parts["prep"], parts["meta"]
        else:
            bundle = joblib.load(ART / "model.joblib")
            self.model, self.prep, self.meta = bundle["model"], bundle["prep"], bundle["meta"]
        self.features, self.labels, self.cuts = self.meta["features"], self.meta["labels"], self.meta["band_cutoffs"]
        self.dist = np.load(ART / "live_score_distribution.npy")
        self.env = pd.read_csv(ART / "environment_recent.csv")
        self.peer = pd.read_csv(ART / "peer_medians_latest.csv", index_col=0)["peer_median"]

    # ------------------------------------------------------------------
    def band(self, p):
        c = self.cuts
        return "Critical" if p >= c["critical"] else "High" if p >= c["high"] else "Watch" if p >= c["watch"] else "Low"

    def environment(self, q, state):
        env = self.env[self.env["STALP"] == state]
        exact = env[env["q"] == q]
        if len(exact):
            return exact.iloc[0], False
        older = env[env["q"] <= q].sort_values("q")
        if len(older):
            return older.iloc[-1], True              # newer quarter than the bundle: use latest known
        return self.env[self.env["q"] == self.env["q"].max()][ENV_COLS].median(), True

    def contributions(self, X):
        """Per-feature contributions to the log-odds of failure."""
        name = self.meta["model"]
        names = self.prep.names()
        if name == "XGBoost":
            import xgboost as xgb
            contrib = self.model.get_booster().predict(xgb.DMatrix(X, feature_names=None), pred_contribs=True)[0][:-1]
        elif name == "Logistic":
            contrib = self.model.coef_[0] * X[0]
        else:
            import shap
            sv = shap.TreeExplainer(self.model).shap_values(X)
            contrib = (sv[1] if isinstance(sv, list) else sv[..., 1] if sv.ndim == 3 else sv)[0]
        s = pd.Series(contrib, index=names)
        # fold missing-value flags into their parent feature
        for n in [c for c in s.index if c.endswith("_missing")]:
            s[n[:-8]] = s.get(n[:-8], 0) + s.pop(n)
        return s

    def score(self, raw_rows):
        """raw_rows: DataFrame of FDIC financial records for ONE bank (several quarters)."""
        raw = prepare_raw(raw_rows).sort_values("q").reset_index(drop=True)
        feats = bank_level_features(raw)
        last = raw.index[-1]
        q, state = str(raw.loc[last, "q"]), raw.loc[last, "STALP"]
        env, stale = self.environment(q, state)
        for c in ENV_COLS:
            feats.loc[last, c] = env[c]
        row = feats.loc[[last], self.features]
        X = self.prep.transform(row)
        p = float(self.model.predict_proba(X)[:, 1][0])
        contrib = self.contributions(X).sort_values(key=np.abs, ascending=False)
        drivers = []
        for f, v in contrib.head(6).items():
            val = row.iloc[0].get(f, np.nan)
            drivers.append({"feature": f, "label": self.labels.get(f, f), "value": None if pd.isna(val) else round(float(val), 2),
                            "peer_median": None if f not in self.peer or pd.isna(self.peer[f]) else round(float(self.peer[f]), 2),
                            "effect": "raises risk" if v > 0 else "lowers risk", "weight": round(float(v), 3)})
        hist = feats[HISTORY].assign(q=raw["q"].astype(str))
        return {
            "report_quarter": q, "state": state, "probability": p, "band": self.band(p),
            "percentile": float(100 * np.searchsorted(self.dist, p) / len(self.dist)),
            "drivers": drivers,
            "key_ratios": [{"feature": f, "label": self.labels[f], "value": None if pd.isna(row.iloc[0][f]) else round(float(row.iloc[0][f]), 2),
                            "peer_median": None if pd.isna(self.peer.get(f)) else round(float(self.peer[f]), 2)} for f in TABLE],
            "history": {c: [None if pd.isna(v) else round(float(v), 3) for v in hist[c]] for c in HISTORY} | {"quarters": hist["q"].tolist()},
            "environment_from_older_quarter": bool(stale),
            "assets_thousands": None if pd.isna(raw.loc[last, "ASSET"]) else float(raw.loc[last, "ASSET"]),
        }
