"""v2 dashboard view: the frozen-model lead forecast, live or from a snapshot.

View code owns widget/session state; the client owns HTTP errors and schema
validation. Chart builders take validated API records and perform no network
access, model evaluation, or artifact reads.
"""

from __future__ import annotations

from datetime import timedelta

import streamlit as st

from gold_contracts.v2 import FrozenModelMetadata, LeadForecastRequest
from gold_dashboard.api_client_v2 import V2ApiClient
from gold_dashboard.charts_v2 import lead_path_chart, snapshot_path_chart


def _staleness_banner(metadata: FrozenModelMetadata) -> None:
    """Show an actionable staleness hint; stale data never blocks prediction."""
    if metadata.data_updated_since_freeze:
        st.warning(
            "New prepared data exists since this bundle was frozen "
            "(data_updated_since_freeze). Forecasts use the newest inputs, but "
            "the model has not been trained on them — run the retrain pipeline."
        )
    else:
        st.caption("Bundle is current with the prepared data.")


def render(client: V2ApiClient, metadata: FrozenModelMetadata) -> None:
    """Render the live forecast and published snapshots for one frozen model."""
    _staleness_banner(metadata)
    st.caption(
        f"Version {metadata.version} | recipe: {metadata.recipe} | "
        f"candidate: {metadata.selected_candidate} | seeds: "
        f"{', '.join(str(seed) for seed in metadata.seeds)} | "
        f"training cutoff: {metadata.training_cutoff.isoformat()}"
    )
    def render_forecast(result, chart_builder):
        history = client.history(result.origin_date - timedelta(days=365), result.origin_date)
        st.plotly_chart(chart_builder(result, history.items), use_container_width=True)
        st.dataframe(
            [{"Target date": point.target_date, "Lead": point.lead,
              "Predicted price": point.prediction, "Checkpoint": point.checkpoint}
             for point in sorted(result.points, key=lambda point: point.target_date)],
            use_container_width=True,
        )

    live, snapshot_view = st.tabs(["Live lead path", "Published snapshots"])
    with live:
        st.markdown(
            "Inference-only forecast from an observed origin. Leave the date "
            "empty for the latest eligible origin; POSTs are never cached."
        )
        submitted = st.button("Run inference", type="primary")
        if "lead_result" not in st.session_state:
            st.session_state["lead_result"] = None
        if submitted:
            requested = st.session_state.get("origin_date")
            try:
                st.session_state["lead_result"] = client.forecast(
                    metadata.model_id,
                    LeadForecastRequest(origin_date=requested),
                )
            finally:
                # A failed POST clears the old result; the view shows it below.
                pass
        result = st.session_state.get("lead_result")
        if result is None:
            st.info("Submit an inference request to display the lead path.")
        else:
            render_forecast(result, lead_path_chart)
            st.caption(
                f"Model version {result.version} | origin "
                f"{result.origin_date.isoformat()} at "
                f"{result.origin_price:,.2f} USD | "
                f"data_updated_since_freeze: {result.data_updated_since_freeze}"
            )
    with snapshot_view:
        snapshots = client.snapshots(metadata.model_id)
        if not snapshots.items:
            st.info("No published snapshots yet. Run forecast_model.py --publish.")
            return
        selector = st.selectbox(
            "Snapshot",
            [item.snapshot_id for item in snapshots.items],
            format_func=lambda value: f"{value} "
            f"(origin {next(i.origin_date for i in snapshots.items if i.snapshot_id == value)})",
        )
        detail = client.snapshot(metadata.model_id, selector)
        st.caption("Observed history uses current prepared data and may differ from the data available when this snapshot was published.")
        render_forecast(detail, snapshot_path_chart)
        st.caption(
            f"Provenance: recipe {detail.provenance.recipe} | candidate "
            f"{detail.provenance.selected_candidate} | frozen "
            f"{detail.provenance.frozen_at.isoformat()} | "
            f"assumptions: {detail.provenance.assumptions}"
        )
