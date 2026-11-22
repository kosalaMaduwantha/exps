"""Pure Plotly builders for the v2 lead-path views. No data access or metrics.

Lead points are a discrete 1..21 path from one observed origin; connecting
lines do not imply interpolated daily predictions, and no intervals are drawn
because the frozen contract fabricates none.
"""

from __future__ import annotations

from collections.abc import Sequence

import plotly.graph_objects as go

from gold_contracts.v2 import LeadForecastResponse, LeadPoint, LeadSnapshot

PREDICTION_POINT_RED = "#A91419"


def _path_traces(
    points: Sequence[LeadPoint], name: str, color: str
) -> list[go.Scatter]:
    """Build the lead-path line plus highlighted checkpoint markers."""
    leads = [point.lead for point in points]
    predictions = [point.prediction for point in points]
    traces = [
        go.Scatter(
            x=[point.target_date for point in points],
            y=predictions,
            name=name,
            mode="lines+markers",
            line={"color": color},
            customdata=leads,
            hovertemplate="%{customdata}-lead: %{y:,.2f}<extra></extra>",
        )
    ]
    checkpoints = [point for point in points if point.checkpoint]
    if checkpoints:
        traces.append(
            go.Scatter(
                x=[point.target_date for point in checkpoints],
                y=[point.prediction for point in checkpoints],
                name="Checkpoints (1, 5, 10, 21)",
                mode="markers",
                marker={"color": PREDICTION_POINT_RED, "size": 10},
                customdata=[point.lead for point in checkpoints],
                hovertemplate="%{customdata}-lead checkpoint: %{y:,.2f}<extra></extra>",
            )
        )
    return traces


def lead_path_chart(response: LeadForecastResponse) -> go.Figure:
    """Plot the lead-level forecast path from one observed origin."""
    figure = go.Figure(_path_traces(response.points, "Lead path", "#1f77b4"))
    figure.update_layout(
        title=(
            f"{response.model_id} lead path from origin "
            f"{response.origin_date.isoformat()} "
            f"(observed {response.origin_price:,.2f} USD)"
        ),
        xaxis_title="Target date (weekday grid)",
        yaxis_title="Forecast price (USD)",
        legend={"orientation": "h"},
    )
    return figure


def snapshot_path_chart(snapshot: LeadSnapshot) -> go.Figure:
    """Plot one published snapshot; retrieval never executes inference."""
    figure = go.Figure(_path_traces(snapshot.points, "Published snapshot", "#1f77b4"))
    figure.update_layout(
        title=(
            f"Snapshot {snapshot.snapshot_id} from origin "
            f"{snapshot.origin_date.isoformat()} "
            f"(observed {snapshot.origin_price:,.2f} USD)"
        ),
        xaxis_title="Target date (weekday grid)",
        yaxis_title="Forecast price (USD)",
        legend={"orientation": "h"},
    )
    return figure
