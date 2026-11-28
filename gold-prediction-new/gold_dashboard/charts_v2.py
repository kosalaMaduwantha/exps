"""Pure Plotly builders for v2 observed history and forecast paths."""

from collections.abc import Sequence

import plotly.graph_objects as go

from gold_contracts.v2 import HistoryRow, LeadForecastResponse, LeadPoint, LeadSnapshot

LOGO_RED = "#ED1D24"
PREDICTION_POINT_RED = "#A91419"


def _path_traces(points: Sequence[LeadPoint], name: str) -> list[go.Scatter]:
    ordered = sorted(points, key=lambda point: point.target_date)
    traces = [go.Scatter(
        x=[point.target_date for point in ordered],
        y=[point.prediction for point in ordered],
        name=name, mode="lines+markers", line={"color": LOGO_RED},
        marker={"color": PREDICTION_POINT_RED},
        customdata=[point.lead for point in ordered],
        hovertemplate="Date: %{x|%Y-%m-%d}<br>Lead: %{customdata}<br>Price: %{y:,.2f}<extra></extra>",
    )]
    checkpoints = [point for point in ordered if point.checkpoint]
    if checkpoints:
        traces.append(go.Scatter(
            x=[point.target_date for point in checkpoints],
            y=[point.prediction for point in checkpoints],
            name="Checkpoints", mode="markers+text",
            marker={"color": PREDICTION_POINT_RED, "size": 10},
            text=[f"{point.prediction:,.2f}" for point in checkpoints],
            textposition="top center", textfont={"color": PREDICTION_POINT_RED},
            customdata=[point.lead for point in checkpoints],
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Lead: %{customdata}<br>Price: %{y:,.2f}<extra>Checkpoint</extra>",
        ))
    return traces


def _chart(points: Sequence[LeadPoint], history: Sequence[HistoryRow], title: str, name: str) -> go.Figure:
    figure = go.Figure()
    ordered = sorted(history, key=lambda row: row.date)
    figure.add_trace(go.Scatter(
        x=[row.date for row in ordered],
        y=[row.price if row.observed else None for row in ordered],
        name="Observed", mode="lines", connectgaps=False,
        hovertemplate="Date: %{x|%Y-%m-%d}<br>Price: %{y:,.2f}<extra>Observed</extra>",
    ))
    for trace in _path_traces(points, name):
        figure.add_trace(trace)
    figure.update_layout(
        title=title, xaxis_title="Target date (weekday grid)",
        yaxis_title="Kitco price (USD per ounce)", legend={"orientation": "h"},
    )
    return figure


def lead_path_chart(response: LeadForecastResponse, history: Sequence[HistoryRow] = ()) -> go.Figure:
    """Plot observed history and one live lead forecast."""
    return _chart(response.points, history,
        f"{response.model_id} lead path from origin {response.origin_date.isoformat()} "
        f"(observed {response.origin_price:,.2f} USD)", "Lead path")


def snapshot_path_chart(snapshot: LeadSnapshot, history: Sequence[HistoryRow] = ()) -> go.Figure:
    """Plot observed history and one saved forecast without inference."""
    return _chart(snapshot.points, history,
        f"Snapshot {snapshot.snapshot_id} from origin {snapshot.origin_date.isoformat()} "
        f"(observed {snapshot.origin_price:,.2f} USD)", "Published snapshot")
