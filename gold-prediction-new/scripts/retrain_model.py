"""Stage 2 — retrain pipeline: refit the frozen selection on the full updated history.

Run from the repository root after new data has been preprocessed (Stage 0):

    python scripts/retrain_model.py --model lstm

The frozen selection (model config, feature set, seeds) is reused exactly as
stored; cross-validation never reruns. The new immutable version becomes the
active bundle; the replaced retrain version stays in place (archive is reserved
for superseded selections).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from model_lib.models.data import prepare_experiment_features
from model_lib.models.recipes import get_recipe, registered_model_ids
from model_lib.models.retraining import load_frozen_selection, retrain_from_frozen
from model_lib.preprocessing import load_prepared


def main() -> None:
    """Refit the active frozen selection through the latest observed row."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default="lstm", choices=registered_model_ids(), help="Recipe id."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Wiring check only: one reduced fit, no publication or pointer change.",
    )
    args = parser.parse_args()
    recipe = get_recipe(args.model)
    panel, prepared, _ = load_prepared()
    features = prepare_experiment_features(panel, prepared)
    started = time.monotonic()

    def progress(message: str) -> None:
        """Flush progress so a long refit can be monitored from its log."""
        print(f"[{time.monotonic() - started:.1f}s] {message}", flush=True)

    if args.smoke:
        # Smoke keeps the frozen feature set but reduces the fit cost; it
        # publishes nothing, exactly like the training pipeline's smoke mode.
        from dataclasses import replace

        _, frozen_config = load_frozen_selection(args.model)
        reduced = replace(
            frozen_config.training_config, seeds=(42,), max_epochs=2, patience=2
        )
        prices = panel["y"].to_numpy(dtype=float)
        latest = int(np.flatnonzero(np.isfinite(prices))[-1])
        bundle = recipe.fit_frozen(
            features, prices, frozen_config.feature_columns, latest, 42, reduced
        )
        print("Smoke retrain complete. No frozen bundle was published.", flush=True)
        print(f"Reduced fit epochs: {bundle.best_epochs}", flush=True)
        return
    new_version = retrain_from_frozen(
        args.model, panel, features, recipe=recipe, progress=progress
    )
    print(f"Retrained frozen bundle: {new_version}", flush=True)
    print(f"Elapsed seconds: {time.monotonic() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
