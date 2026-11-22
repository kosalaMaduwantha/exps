"""Stage 3 — forecast pipeline: predict the future path from the frozen bundle only.

Run from the repository root:

    python scripts/forecast_model.py --model lstm

Inference only: the frozen manifest supplies the feature set and training
settings; inputs are built from the latest prepared panel so new observations
and external-factor updates reach the prediction. A ``schema_digest`` mismatch
fails hard; a stale ``data_digest`` is reported as staleness, never a block.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_lib.models.data import prepare_experiment_features
from model_lib.models.frozen import (
    compute_schema_digest,
    load_ensemble,
    model_root,
)
from model_lib.models.recipes import get_recipe, registered_model_ids
from model_lib.models.retraining import FrozenSelectionError, load_frozen_selection
from model_lib.preprocessing import ROOT, load_prepared


def main() -> None:
    """Produce the future lead forecast from the active frozen bundle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default="lstm", choices=registered_model_ids(), help="Recipe id."
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Also publish the forecast as an immutable v2 snapshot for the dashboard.",
    )
    args = parser.parse_args()
    recipe = get_recipe(args.model)
    started = time.monotonic()

    def progress(message: str) -> None:
        """Flush progress so inference steps can be monitored from its log."""
        print(f"[{time.monotonic() - started:.1f}s] {message}", flush=True)

    version, frozen_config = load_frozen_selection(args.model)
    # Hard gate: the prepared schema must still match the frozen contract.
    # New data rows are expected; a changed feature order or recipe is not.
    current_schema = compute_schema_digest(
        frozen_config.recipe,
        frozen_config.feature_columns,
        frozen_config.training_config,
    )
    if current_schema != frozen_config.schema_digest:
        raise FrozenSelectionError(
            "Prepared feature schema no longer matches the frozen bundle; "
            "rerun the training or retraining pipeline to refreeze."
        )
    panel, prepared, _ = load_prepared()
    features = prepare_experiment_features(panel, prepared)
    bundles, config, manifest = load_ensemble(version)
    recipe.validate_bundle(bundles, frozen_config)
    forecast = recipe.forecast_future(bundles, panel, features, config)
    output = version / "future_forecast.csv"
    forecast.to_csv(output, index=False)
    # Convenience copy for consumers that should not traverse version stamps.
    latest = model_root(args.model) / "latest"
    latest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(output, latest / "future_forecast.csv")
    stale = manifest["data_digest"] != prepared_digest_value()
    print(
        f"Forecast written: {output}\n"
        f"Origin {forecast['origin'].iloc[0]} "
        f"({len(forecast)} leads; checkpoints at "
        f"{sorted(forecast.loc[forecast.checkpoint, 'lead'])})\n"
        f"data_updated_since_freeze: {stale}"
        + (
            " — run the retrain pipeline to fold new data into the model."
            if stale
            else ""
        ),
        flush=True,
    )
    if args.publish:
        from datetime import datetime, timezone

        from gold_contracts.v2 import FrozenProvenance, LeadPoint, LeadSnapshot
        from model_lib.models import snapshots

        provenance = FrozenProvenance(
            model_id=args.model,
            version=version.name,
            recipe=manifest["recipe"],
            selected_candidate=manifest["selected_candidate"],
            schema_digest=manifest["schema_digest"],
            data_digest=manifest["data_digest"],
            training_cutoff=pd.Timestamp(manifest["training_cutoff"]).date(),
            frozen_at=datetime.fromisoformat(manifest["frozen_at"]),
            assumptions=(
                "Frozen lead-path ensemble from observed origin-time features; "
                "weekday grid, not exchange holidays; no intervals fabricated."
            ),
            created_at=datetime.now(timezone.utc),
        )
        snapshot = LeadSnapshot(
            snapshot_id=(
                f"{version.name}-"
                f"{pd.Timestamp(forecast['origin'].iloc[0]).date():%Y%m%d}"
            ),
            provenance=provenance,
            origin_date=pd.Timestamp(forecast["origin"].iloc[0]).date(),
            origin_price=float(forecast["origin_price"].iloc[0]),
            points=[
                LeadPoint(
                    target_date=pd.Timestamp(row.target_date).date(),
                    lead=int(row.lead),
                    prediction=float(row.forecast),
                    checkpoint=bool(row.checkpoint),
                )
                for row in forecast.itertuples()
            ],
        )
        snapshots.publish_snapshot(snapshot)
        print(f"Published v2 snapshot: {snapshot.snapshot_id}", flush=True)


def prepared_digest_value() -> str:
    """Read the current prepared-data identity for the staleness report."""
    from model_lib.artifacts.registry import prepared_digest

    return prepared_digest(ROOT)


if __name__ == "__main__":
    main()
