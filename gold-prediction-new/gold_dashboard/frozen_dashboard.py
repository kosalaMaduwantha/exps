"""Streamlit v2 entry point: ``streamlit run gold_dashboard/app.py``.

The v2 serving stack (plan §8): this app imports none of the legacy views and
refuses to start against a mismatched stack. Configure GOLD_API_URL (default
http://127.0.0.1:8000) and optionally GOLD_SERVING_STACK=v2 in the environment;
the API's /health stack field is the authoritative check.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st

from gold_contracts.v2 import FrozenModelList
from gold_dashboard.api_client_v2 import ApiError, V2ApiClient, clear_read_cache
from gold_dashboard.views import model_forecast


@st.cache_data(ttl=60, max_entries=16)
def frozen_catalog(base_url: str) -> FrozenModelList:
    """Cache frozen-model metadata briefly; explicit refresh clears it."""
    with V2ApiClient(base_url) as client:
        return client.models()


def select_view(view: str) -> None:
    """Keep navigation selection across Streamlit reruns."""
    st.session_state["active_view"] = view


def verify_stack(base_url: str) -> None:
    """Refuse to render against a legacy stack; the flag and API must agree."""
    expected = os.environ.get("GOLD_SERVING_STACK", "v2")
    with V2ApiClient(base_url) as client:
        health = client.health()
    if health.stack != "v2" or expected != "v2":
        st.error(
            f"GOLD_SERVING_STACK={expected!r} does not match the API stack "
            f"{health.stack!r}. Redeploy with GOLD_SERVING_STACK=v2."
        )
        st.stop()


def main() -> None:
    """Render the v2 dashboard: frozen-model lead forecasts and snapshots."""
    st.set_page_config(page_title="The Golden Outlook — v2", layout="wide")
    st.markdown(
        """
        <h1 style="margin: 0; padding-bottom: 0;">
            The Golden Outlook
        </h1>
        <h4 style="margin-top: 4px; padding-top: 0;">
            Gold Price Prediction — frozen-model stack (v2)
        </h4>
        """,
        unsafe_allow_html=True,
    )
    base_url = os.environ.get("GOLD_API_URL", "http://127.0.0.1:8000")
    if st.sidebar.button("Refresh API data"):
        st.cache_data.clear()
        clear_read_cache()
        st.session_state.pop("lead_result", None)
    try:
        verify_stack(base_url)
        catalog = frozen_catalog(base_url)
        if not catalog.items:
            st.info(
                "No frozen model is active. Run scripts/train_model.py to "
                "freeze a selection."
            )
            return
        identity = st.sidebar.selectbox(
            "Model", [item.model_id for item in catalog.items]
        )
        metadata = next(item for item in catalog.items if item.model_id == identity)
        st.sidebar.caption(f"Version: {metadata.version} | recipe: {metadata.recipe}")
        st.session_state.setdefault("active_view", "Lead forecast")
        st.sidebar.markdown("View")
        st.sidebar.button(
            "📈 Lead forecast",
            key="view_lead_forecast",
            use_container_width=True,
            type="primary",
        )
        with V2ApiClient(base_url, cache_version=metadata.version) as client:
            with st.spinner("Loading API data…"):
                model_forecast.render(client, metadata)
    except ApiError as exc:
        st.error(str(exc))
        if exc.status_code == 409:
            st.cache_data.clear()
            clear_read_cache()
            st.session_state.pop("lead_result", None)
            st.info("Refresh API data to load the current frozen bundle.")


if __name__ == "__main__":
    main()
