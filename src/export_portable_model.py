"""Write the app's model in a form that loads on any OS and Python version.
A pickled XGBoost model can fail to load on another platform or Python build (seen on Windows with
Python 3.15: "XGBoostError: input stream corrupted"). This saves the booster in XGBoost's own JSON format
(app/artifacts/model_xgb.json) and the rest of the bundle without it (app/artifacts/model_parts.joblib).
app/scoring.py loads these first and falls back to model.joblib.
Run: python src/export_portable_model.py   (final_model.py also calls it)
"""
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
APP_ART = ROOT / "app" / "artifacts"


def export(bundle=None, art=APP_ART):
    bundle = bundle or joblib.load(art / "model.joblib")
    if bundle["meta"]["model"] != "XGBoost":
        return False
    bundle["model"].save_model(art / "model_xgb.json")
    joblib.dump({"prep": bundle["prep"], "meta": bundle["meta"]}, art / "model_parts.joblib")
    return True


if __name__ == "__main__":
    print("exported" if export() else "not an XGBoost model; nothing to export")
