"""Models, preprocessing, walk-forward splits and metrics for BankSentinel."""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from xgboost import XGBClassifier

from config import BENCHMARK_FEATURES, FEATURES, N_JOBS, SEED

warnings.filterwarnings("ignore", category=ConvergenceWarning)

GRID = {
    "Logistic": [{"C": c} for c in (0.01, 0.1, 1.0)],
    "RandomForest": [{"max_depth": 8, "min_samples_leaf": 50}, {"max_depth": 12, "min_samples_leaf": 20}],
    "XGBoost": [{"max_depth": d, "n_estimators": n} for d in (3, 5) for n in (300, 600)],
}
BENCHMARKS = ["Benchmark_CAMEL_lite", "Benchmark_TexasRatio"]


class Prep:
    """Winsorize at training 1st/99th percentiles; for linear models also impute
    the training median, add missing-value flags and standardize."""

    def __init__(self, features, linear):
        self.features, self.linear = features, linear

    def fit(self, X):
        X = X[self.features]
        self.lo, self.hi = X.quantile(0.01), X.quantile(0.99)
        Xc = X.clip(self.lo, self.hi, axis=1)
        if self.linear:
            self.med = Xc.median()
            self.flag_cols = [c for c in self.features if X[c].isna().mean() > 0.001]
            Z = Xc.fillna(self.med)
            self.mu, self.sd = Z.mean(), Z.std().replace(0, 1)
        return self

    def transform(self, X):
        X = X[self.features].clip(self.lo, self.hi, axis=1)
        if not self.linear:
            return X.to_numpy(float)
        Z = (X.fillna(self.med) - self.mu) / self.sd
        flags = X[self.flag_cols].isna().astype(float).add_suffix("_missing")
        return np.hstack([Z.to_numpy(float), flags.to_numpy(float)])

    def names(self):
        return self.features + ([c + "_missing" for c in self.flag_cols] if self.linear else [])


def make_model(name, p, pos_rate=None):
    if name in ("Logistic", "Benchmark_CAMEL_lite"):
        return LogisticRegression(C=p.get("C", 1.0), max_iter=4000)
    if name == "RandomForest":  # p may override any default (the tuning grid changes depth and trees)
        kw = dict(n_estimators=300, max_features="sqrt", max_samples=0.3, class_weight="balanced_subsample",
                  n_jobs=N_JOBS, random_state=SEED)
        return RandomForestClassifier(**{**kw, **p})
    if name == "XGBoost":
        kw = dict(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
                  tree_method="hist", n_jobs=N_JOBS, random_state=SEED, eval_metric="logloss", verbosity=0)
        return XGBClassifier(**{**kw, **p})
    raise ValueError(name)


def fit_predict(train, test, name, params, return_model=False):
    """Fit on train rows, return predicted failure probability for test rows."""
    if name == "Benchmark_TexasRatio":
        s = test["texas_ratio"].fillna(train["texas_ratio"].median()).to_numpy()
        return (s, None) if return_model else s
    feats = BENCHMARK_FEATURES if name == "Benchmark_CAMEL_lite" else FEATURES
    linear = name in ("Logistic", "Benchmark_CAMEL_lite")
    prep = Prep(feats, linear).fit(train)
    model = make_model(name, params)
    model.fit(prep.transform(train), train["fail_12m"].to_numpy())
    pred = model.predict_proba(prep.transform(test))[:, 1]
    if return_model:
        return pred, {"model": model, "prep": prep, "name": name, "params": params}
    return pred


def train_rows(panel, year):
    """Rows whose 12-month outcome was known when year `year` is first scored."""
    qmax = pd.Period(f"{year - 1}Q1", "Q")
    q = pd.PeriodIndex(panel["q"], freq="Q")
    return panel[(q <= qmax) & (panel["fail_12m"] >= 0) & ~panel["not_at_risk"]]


def score_rows(panel, year, partition=None):
    q = pd.PeriodIndex(panel["q"], freq="Q")
    m = (q.year == year) & ~panel["not_at_risk"] & (panel["fail_12m"] >= 0)
    if partition:
        m &= panel["partition"] == partition
    return panel[m]


# ------------------------------------------------------------------ metrics
def topk_stats(df, frac):
    """Flag the top `frac` share of banks each quarter by score."""
    flagged = df.groupby("q")["pred"].rank(ascending=False, method="first") <= \
        np.ceil(frac * df.groupby("q")["pred"].transform("size"))
    tp = int((flagged & (df["fail_12m"] == 1)).sum())
    return {"recall": tp / max(1, int(df["fail_12m"].sum())),
            "precision": tp / max(1, int(flagged.sum())), "flagged_per_quarter": float(flagged.sum() / df["q"].nunique())}


def metrics(df):
    y, s = df["fail_12m"].to_numpy(), df["pred"].to_numpy()
    out = {"rows": len(df), "positives": int(y.sum()), "failing_banks": int(df.loc[df.fail_12m == 1, "CERT"].nunique()),
           "base_rate_pct": 100 * y.mean(),
           "ROC_AUC": roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan,
           "PR_AUC": average_precision_score(y, s) if y.sum() > 0 else np.nan}
    if s.min() >= 0 and s.max() <= 1:
        out["Brier"] = brier_score_loss(y, s)
    for frac in (0.01, 0.02, 0.05):
        t = topk_stats(df, frac)
        out[f"recall_top{int(frac*100)}pct"] = t["recall"]
        out[f"precision_top{int(frac*100)}pct"] = t["precision"]
    out.update(event_metrics(df))
    return out


def event_metrics(df, frac=0.02):
    """Bank-level view: share of failing banks flagged (top 2% in some quarter
    of their 12-month window) and the median lead time of the first flag."""
    d = df.copy()
    d["flag"] = d.groupby("q")["pred"].rank(ascending=False, method="first") <= \
        np.ceil(frac * d.groupby("q")["pred"].transform("size"))
    pos = d[d["fail_12m"] == 1]
    if pos.empty:
        return {"banks_caught_top2pct": np.nan, "median_lead_days_top2pct": np.nan}
    g = pos.groupby("CERT")
    caught = g["flag"].any()
    lead = pos[pos["flag"]].groupby("CERT")["days_to_failure"].max()
    return {"banks_caught_top2pct": float(caught.mean()), "median_lead_days_top2pct": float(lead.median()) if len(lead) else np.nan}


def cluster_bootstrap(df, fn, reps=1000, seed=SEED):
    """Resample banks (all their quarters together) with replacement."""
    rng = np.random.default_rng(seed)
    certs = df["CERT"].unique()
    groups = df.groupby("CERT").indices
    out = []
    for _ in range(reps):
        pick = rng.choice(certs, len(certs), replace=True)
        idx = np.concatenate([groups[c] for c in pick])
        out.append(fn(df.iloc[idx]))
    return pd.DataFrame(out)
