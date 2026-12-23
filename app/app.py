"""BankSentinel web app.

    pip install -r requirements.txt
    python app/app.py            then open http://127.0.0.1:5000

Live data come from the FDIC BankFind Suite API (no key needed). If the API is
unreachable, the app uses the bundled snapshot of the latest quarter and says so.
"""
import json
import os
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

from fdic_client import FDICClient
from scoring import Scorer

HERE = Path(__file__).resolve().parent
app = Flask(__name__)
scorer = Scorer()
client = FDICClient()
ART = Path(os.environ.get("BANKSENTINEL_ART", HERE / "artifacts"))
TABLES = HERE.parent / "results" / "tables"
DASH = HERE.parent / "dashboard" / "dist"
CASES = json.loads((ART / "backtest_cases.json").read_text()) if (ART / "backtest_cases.json").exists() else []


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/dashboard/")
@app.get("/dashboard/<path:path>")
def dashboard(path="index.html"):
    """Serve the built React dashboard (cd dashboard && npm run build)."""
    if not DASH.exists():
        return "Dashboard not built. Run: cd dashboard && npm install && npm run build", 404
    return send_from_directory(DASH, path if (DASH / path).is_file() else "index.html")


def _table(name):
    f = TABLES / name
    if not f.exists():
        return []
    return json.loads(pd.read_csv(f).to_json(orient="records"))


@app.get("/api/performance")
def performance():
    """Research results for the dashboard: out-of-sample metrics, overfitting check, risk bands, importance."""
    return jsonify({
        "splits": _table("metrics_all_splits.csv"),
        "by_year": _table("metrics_by_year.csv"),
        "test": _table("test_metrics.csv"),
        "v2_vs_v1": _table("v2_vs_v1_metrics.csv"),
        "risk_bands": _table("v2_test_risk_bands.csv") or _table("test_risk_bands.csv"),
        "importance_groups": _table("feature_importance_by_group.csv"),
        "importance": _table("feature_importance_test.csv")[:15],
        "latest_bands": _table("latest_quarter_band_summary.csv"),
    })


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "model": scorer.meta["model"]})


@app.get("/api/model")
def model_info():
    m = scorer.meta
    return jsonify({k: m[k] for k in ("model", "trained_on_quarters", "training_rows", "training_failures",
                                      "test_metrics_2015_2025", "test_failing_banks", "band_cutoffs",
                                      "latest_quarter_in_bundle")} | {"cases": CASES})


@app.get("/api/search")
def search():
    term = request.args.get("q", "").strip()
    if len(term) < 2:
        return jsonify({"results": [], "source": "none"})
    rows, source = client.search(term)
    return jsonify({"results": rows, "source": source})


@app.get("/api/bank/<int:cert>")
def bank(cert):
    raw, source = client.financials(cert)
    if raw is None or raw.empty:
        return jsonify({"error": f"No call-report data found for FDIC certificate {cert}."}), 404
    info = client.institution(cert)
    if str(info.get("ACTIVE", "1")) == "0":
        return jsonify({"error": "This institution is no longer active. See the backtest tab for historical failures."}), 404
    result = scorer.score(raw)
    result.update({"cert": cert, "name": info.get("NAME"), "city": info.get("CITY"), "website": info.get("WEBADDR"),
                   "source": source})
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
