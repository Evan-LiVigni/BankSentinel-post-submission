"""BankSentinel web app.

    pip install -r requirements.txt
    python app/app.py            then open http://127.0.0.1:5000

Live data come from the FDIC BankFind Suite API (no key needed). If the API is
unreachable, the app uses the bundled snapshot of the latest quarter and says so.
"""
import json
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from fdic_client import FDICClient
from scoring import Scorer

HERE = Path(__file__).resolve().parent
app = Flask(__name__)
scorer = Scorer()
client = FDICClient()
ART = Path(os.environ.get("BANKSENTINEL_ART", HERE / "artifacts"))
CASES = json.loads((ART / "backtest_cases.json").read_text()) if (ART / "backtest_cases.json").exists() else []


@app.get("/")
def index():
    return render_template("index.html")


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
    app.run(host="127.0.0.1", port=5000, debug=False)
