"""Run notebook 08's experiment without modifying or executing the notebook file."""

from pathlib import Path
import argparse
import json
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model_lib.experiments.lstm_21_day import (
    ExperimentConfig,
    prepare_experiment_features,
    evaluate_candidate_across_validation_splits,
    save_final_forecast_and_report,
)
from model_lib.preprocessing import load_config, load_prepared
import pandas as pd


def main() -> None:
    """Run a reduced wiring check or the balanced development comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="One fold, one seed, two epochs; no final publication.",
    )
    args = parser.parse_args()
    cfg = load_config()
    config = ExperimentConfig(
        validation_steps=cfg["validation_steps"],
        seeds=(42,) if args.smoke else (42, 43, 44),
        max_epochs=2 if args.smoke else min(40, cfg["max_epochs"]),
        patience=2 if args.smoke else cfg["patience"],
        stride=10 if args.smoke else 5,
        importance_repeats=1 if args.smoke else 5,
        smoke=args.smoke,
    )
    panel, prepared, folds = load_prepared()
    features = prepare_experiment_features(panel, prepared)
    started = time.monotonic()

    def progress(message: str) -> None:
        """Flush progress so a long comparison can be monitored from its log."""
        print(f"[{time.monotonic() - started:.1f}s] {message}", flush=True)

    result = evaluate_candidate_across_validation_splits(
        panel, features, folds, config, progress
    )
    print(result.final_ranking.to_string(index=False), flush=True)
    if args.smoke:
        # Smoke diagnostics use a separate directory, with no networks or future forecast.
        output = ROOT / "artifacts" / "lstm_21_day_external_smoke"
        output.mkdir(parents=True, exist_ok=True)
        result.inner_scores.to_csv(output / "inner_candidate_scores.csv", index=False)
        result.outer_metrics.to_csv(
            output / "development_metrics_by_lead.csv", index=False
        )
        print("Smoke complete. No final forecasting model was published.", flush=True)
    else:
        output = ROOT / "artifacts" / "lstm_21_day_external"
        inventory = pd.read_csv(ROOT / "data/processed/availability_assumptions.csv")
        save_final_forecast_and_report(
            result, panel, features, output, config, cfg, inventory
        )
        print((output / "selection_report.md").read_text(encoding="utf-8"), flush=True)
    print(json.dumps({"elapsed_seconds": time.monotonic() - started}), flush=True)


if __name__ == "__main__":
    main()
