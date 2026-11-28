"""v2 snapshot publication and reads for frozen-model forecast paths.

Consumers: ``scripts/forecast_model.py --publish`` writes; ``gold_api`` v2
reads. Layout under the serving root (default ``artifacts/serving_v2/``):

- ``{model_id}/{snapshot_id}.json`` immutable lead-level snapshots
- ``registry.json`` mapping each model to its active snapshot id

Snapshots are immutable; re-publishing the same id raises. Publication is a
single local writer, matching the v1 store's coordination assumption.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from gold_contracts.v2 import LeadSnapshot, LeadSnapshotSummary
from model_lib.settings import ROOT

REGISTRY_NAME = "registry.json"


def serving_root() -> Path:
    """Return the v2 serving root; ``GOLD_FROZEN_SERVING_ROOT`` overrides it."""
    return Path(
        os.environ.get("GOLD_FROZEN_SERVING_ROOT", str(ROOT / "artifacts/serving_v2"))
    )


class SnapshotNotFound(LookupError):
    """The requested immutable snapshot does not exist."""


def _atomic_write_json(path: Path, value: Any) -> None:
    """Write JSON through a temporary file and an atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".snapshot-")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(value, indent=2, default=str))
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _registry_path(root: Path) -> Path:
    return root / REGISTRY_NAME


def _load_registry(root: Path) -> dict[str, Any]:
    path = _registry_path(root)
    if not path.is_file():
        return {"schema_version": 1, "active": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def publish_snapshot(snapshot: LeadSnapshot, root: Path | None = None) -> None:
    """Publish one immutable snapshot and mark it active; re-publication raises."""
    base = Path(root) if root is not None else serving_root()
    target = base / snapshot.provenance.model_id / f"{snapshot.snapshot_id}.json"
    if target.exists():
        raise FileExistsError(f"Snapshot {snapshot.snapshot_id!r} already exists.")
    _atomic_write_json(target, json.loads(snapshot.model_dump_json()))
    registry = _load_registry(base)
    registry.setdefault("active", {})[snapshot.provenance.model_id] = (
        snapshot.snapshot_id
    )
    _atomic_write_json(_registry_path(base), registry)


def active_snapshot_id(model_id: str, root: Path | None = None) -> str | None:
    """Return the active snapshot id for one model, or ``None``."""
    base = Path(root) if root is not None else serving_root()
    return _load_registry(base).get("active", {}).get(model_id)


def read_snapshot(
    model_id: str, snapshot_id: str, root: Path | None = None
) -> LeadSnapshot:
    """Read one immutable snapshot; unknown ids raise ``SnapshotNotFound``."""
    base = Path(root) if root is not None else serving_root()
    path = base / model_id / f"{snapshot_id}.json"
    if not path.is_file():
        raise SnapshotNotFound(f"Snapshot {snapshot_id!r} does not exist.")
    try:
        return LeadSnapshot.model_validate_json(path.read_bytes())
    except ValueError as exc:
        raise SnapshotNotFound(f"Snapshot {snapshot_id!r} is unreadable.") from exc


def list_snapshots(
    model_id: str, root: Path | None = None
) -> list[LeadSnapshotSummary]:
    """List published snapshots for one model, newest origin first."""
    base = Path(root) if root is not None else serving_root()
    directory = base / model_id
    if not directory.is_dir():
        return []
    items: list[LeadSnapshotSummary] = []
    for path in directory.glob("*.json"):
        try:
            snapshot = LeadSnapshot.model_validate_json(path.read_bytes())
        except ValueError:
            # A corrupt file must not hide the healthy snapshots.
            continue
        items.append(
            LeadSnapshotSummary(
                snapshot_id=snapshot.snapshot_id,
                provenance=snapshot.provenance,
                origin_date=snapshot.origin_date,
                leads=[point.lead for point in snapshot.points],
            )
        )
    items.sort(key=lambda item: item.origin_date, reverse=True)
    return items
