"""Run the full BankSentinel pipeline:  python run_pipeline.py

Order: build panel -> leakage tests -> EDA -> validation + lock -> locked test (version 1) ->
version 2 (66 features, tested after the lock) -> final model + app artifacts (version 2). Cached steps are reused; the lock is never overwritten.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def main():
    import build_panel, eda, evaluate, final_model, train, version2  # noqa: E401
    print("== build panel"); build_panel.build()
    print("== leakage tests"); subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], check=True)
    print("== EDA"); eda.main()
    print("== validation and lock"); train.main()
    print("== locked test"); evaluate.main()
    print("== version 2"); version2.main()
    print("== final model and app artifacts"); final_model.main()
    print("done: start the app with  python app/app.py")


if __name__ == "__main__":
    main()
