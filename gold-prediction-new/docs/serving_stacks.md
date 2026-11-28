# Serving stacks (v1 legacy and v2 frozen models)

Two independently deployable stacks exist. Switching between them is a feature
flag plus a redeploy, never runtime branching inside either application.

## The flag

`GOLD_SERVING_STACK` — `v2` (default) | `legacy`.

- Both dashboards verify the API health schema and refuse a mismatch; v2 also reports a `stack` field.
- Switching = set the env var + restart the deployed entrypoints.

## Entry points

| Stack | API | Dashboard | Serves |
|---|---|---|---|
| legacy | `uvicorn gold_api.main:app` (port 8000) | `streamlit run gold_dashboard/app.py` | Five-horizon `[5, 21, 63, 126, 252]` bundles from `artifacts/serving/`, published by notebook 07 |
| v2 | `uvicorn gold_api.main:app` (e.g. port 8001) | `streamlit run gold_dashboard/app.py` | Frozen-model lead paths from `artifacts/frozen/{model_id}/active`, published by `scripts/forecast_model.py --publish` |

## Rollout / rollback

1. Deploy v2 alongside legacy with separate environment settings and ports for shadow validation.
2. Flip `GOLD_SERVING_STACK=v2` and restart both deployed entrypoints.
3. Rollback = restart both entrypoints with `GOLD_SERVING_STACK=legacy`.
   Legacy artifacts and notebook 07's published store are never touched.

## Data flow (v2)

Stage 0 `scripts/preprocess_data.py` → Stage 1 `scripts/train_model.py`
(CV select + freeze) or Stage 2 `scripts/retrain_model.py` (no CV, new data) →
Stage 3 `scripts/forecast_model.py` (frozen inference; `--publish` writes a v2
snapshot) → v2 API/dashboards read the same frozen bundles and snapshots.

## v2 API summary

- `GET /health` — `stack: "v2"`; `GET /ready` validates every active frozen
  bundle: `schema_digest` is a hard gate, `data_digest` staleness is reported.
- `GET /history?start_date=YYYY-MM-DD&end_date=YYYY-MM-DD` — current prepared observed prices for the inclusive date range, with gaps for unobserved dates.
- `GET /models`, `GET /models/{model_id}` — frozen manifest metadata and
  `data_updated_since_freeze`.
- `POST /models/{model_id}/forecast` — inference-only lead forecast from an
  observed origin (default: latest eligible). No refit is reachable.
- `GET /models/{model_id}/snapshots[/{snapshot_id}]` — immutable published
  lead-path snapshots from `GOLD_FROZEN_SERVING_ROOT` (default
  `artifacts/serving_v2/`).
- Errors: `{schema_version: 2, code, message}`; 409 means schema/preprocessing
  drift (rerun train or retrain to refreeze), never mere data staleness.

## Restore a previous selection (manual recovery)

Archived selections live intact under
`artifacts/frozen/{model_id}/archive/v{stamp}/` with an append-only
`archive_index.json`. To fall back, move the archived directory back to
`artifacts/frozen/{model_id}/v{stamp}/` (or point `active` at the archived
path). Pipelines never touch archived bundles.
