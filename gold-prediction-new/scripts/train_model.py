"""Stage 1 — training pipeline: cross-validate, select, freeze, and switch active.

Run from the repository root:

    python scripts/train_model.py --model lstm          # full selection (hours)
    python scripts/train_model.py --model lstm --smoke  # wiring check; publishes nothing

Smoke mode cannot publish a frozen bundle or switch the active pointer.
Publishing a new selection archives the previously active version (plan §7).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from model_lib.models.config import ExperimentConfig
from model_lib.models.data import prepare_experiment_features
from model_lib.models.frozen import model_root, switch_active
from model_lib.models.publishing import publish_frozen_selection
from model_lib.models.recipes import get_recipe, registered_model_ids
from model_lib.preprocessing import ROOT, load_config, load_prepared


def build_experiment_config(source_config: dict, smoke: bool) -> ExperimentConfig:
    """Build the recipe training settings, with the documented smoke reductions."""
    return ExperimentConfig(
        validation_steps=source_config["validation_steps"],
        seeds=(42,) if smoke else (42, 43, 44),
        max_epochs=2 if smoke else min(40, source_config["max_epochs"]),
        patience=2 if smoke else source_config["patience"],
        stride=10 if smoke else 5,
        importance_repeats=1 if smoke else 5,
        smoke=smoke,
    )


def main() -> None:
    """Run a reduced wiring check or the balanced development comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default="lstm", choices=registered_model_ids(), help="Recipe id."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="One fold, one seed, two epochs; no final publication.",
    )
    args = parser.parse_args()
    
    # getting the recipe of the specific model
    # this is to initialize or return the registry of methods being used by the logics
    recipe = get_recipe(args.model)
    source_config = load_config()
    config = build_experiment_config(source_config, args.smoke) #buiding the experimental config from the source_config
    panel, prepared, folds = load_prepared() # loading the prepared data features and the panel
    features = prepare_experiment_features(panel, prepared)
    started = time.monotonic()

    def progress(message: str) -> None:
        """Flush progress so a long comparison can be monitored from its log."""
        print(f"[{time.monotonic() - started:.1f}s] {message}", flush=True)

    result = recipe.evaluate(panel, features, folds, config, progress)
    print(result.final_ranking.to_string(index=False), flush=True)
    if args.smoke:
        # Smoke diagnostics use a separate directory, with no networks or future forecast.
        output = ROOT / "artifacts" / "smoke" / args.model
        output.mkdir(parents=True, exist_ok=True)
        result.inner_scores.to_csv(output / "inner_candidate_scores.csv", index=False)
        result.outer_metrics.to_csv(
            output / "development_metrics_by_lead.csv", index=False
        )
        print("Smoke complete. No frozen model was published.", flush=True)
    else:
        inventory = pd.read_csv(ROOT / "data/processed/availability_assumptions.csv")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        version_dir = model_root(args.model) / f"v{stamp}"
        publish_frozen_selection(
            result,
            panel,
            features,
            version_dir,
            config,
            source_config,
            inventory,
            recipe,
        )
        # A selection change: archive the previously active version, then repoint.
        switch_active(model_root(args.model), version_dir.name, archive_previous=True)
        report = version_dir / "selection_report.md"
        print(f"Frozen selection: {version_dir}", flush=True)
        print(report.read_text(encoding="utf-8"), flush=True)
    print(json.dumps({"elapsed_seconds": time.monotonic() - started}), flush=True)


if __name__ == "__main__":
    main()
