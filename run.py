"""
Customer Churn Prediction - run everything with one command.

    python run.py              # create data, clean, train 2 models, evaluate, save charts
    python run.py --app        # same, then open the Streamlit dashboard
    python run.py --skip-train # only open the dashboard (model must already exist)
    python run.py --test       # also run the automated tests
"""
import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

from src import config                       # noqa: E402
from src.utils import save_csv, setup_logging  # noqa: E402

logger = logging.getLogger("run")


def run_pipeline(regenerate: bool = False) -> dict:
    import pandas as pd
    from src.evaluate import eda_charts, model_charts
    from src.generate_data import generate_raw_dataset
    from src.preprocessing import clean_data
    from src.train import train_models

    config.ensure_directories()
    logger.info("STEP 1/4  Data")
    raw = generate_raw_dataset() if (regenerate or not config.RAW_FILE.exists()) else pd.read_csv(config.RAW_FILE)
    clean = clean_data(raw)
    save_csv(clean, config.CLEAN_FILE)
    save_csv(raw.sample(100, random_state=config.RANDOM_STATE).drop(columns=[config.TARGET]), config.SAMPLE_FILE)

    logger.info("STEP 2/4  Train and compare models")
    bundle, X_test, y_test = train_models(clean)

    logger.info("STEP 3/4  Charts")
    eda_charts(clean)
    model_charts(bundle, X_test, y_test)
    logger.info("STEP 4/4  Done")
    return bundle


def launch_app() -> int:
    app = config.PROJECT_ROOT / "app" / "streamlit_app.py"
    logger.info("Starting the dashboard (press Ctrl+C to stop) ...")
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app)], cwd=str(config.PROJECT_ROOT))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Customer Churn Prediction System")
    parser.add_argument("--regenerate", action="store_true", help="create a new synthetic dataset")
    parser.add_argument("--app", action="store_true", help="open the Streamlit dashboard afterwards")
    parser.add_argument("--skip-train", action="store_true", help="skip training (use the saved model)")
    parser.add_argument("--test", action="store_true", help="run the automated tests afterwards")
    args = parser.parse_args(argv)
    setup_logging()
    start = time.time()
    if not args.skip_train:
        try:
            bundle = run_pipeline(args.regenerate)
        except ModuleNotFoundError as exc:
            logger.error("A package is missing: %s. Run: pip install -r requirements.txt", exc)
            return 1
        except Exception as exc:
            logger.exception("Pipeline failed: %s", exc)
            return 1
        best = bundle["best_model"]
        m = bundle["metrics"]
        print("\n" + "=" * 66)
        print(f" TRAINING COMPLETE ({time.time() - start:.0f} s) - best model: {best}")
        print("=" * 66)
        print(f" {'Model':<22}{'Accuracy':>9}{'Precision':>10}{'Recall':>8}{'F1':>7}{'ROC-AUC':>9}")
        for name, v in m.items():
            print(f" {name:<22}{v['accuracy']:>9.3f}{v['precision']:>10.3f}{v['recall']:>8.3f}{v['f1']:>7.3f}{v['roc_auc']:>9.3f}")
        print("-" * 66)
        print(" Model     : models/churn_model.joblib")
        print(" Metrics   : reports/metrics.json, reports/model_comparison.csv")
        print(" Charts    : reports/charts/")
        print(" Dashboard : python run.py --skip-train --app   (or: streamlit run app/streamlit_app.py)")
        print("=" * 66)
    if args.test:
        import pytest
        code = int(pytest.main([str(config.PROJECT_ROOT / "tests"), "-q"]))
        if code:
            return code
    if args.app or args.skip_train:
        return launch_app()
    return 0


if __name__ == "__main__":
    sys.exit(main())
