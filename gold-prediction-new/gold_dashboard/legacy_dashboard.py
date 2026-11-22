"""Streamlit entry point: ``streamlit run gold_dashboard/app.py``.

Configure GOLD_API_URL (default http://127.0.0.1:8000). Read-only GET responses
are cached for 60 seconds in this process; POST inference is never cached.
"""

import base64
import os
from pathlib import Path

import streamlit as st

from gold_contracts.schemas import ModelList
from gold_dashboard.api_client import ApiClient, ApiError, clear_read_cache
from gold_dashboard.views import future_forecast, spot_prediction, test_evaluation


@st.cache_data(ttl=60, max_entries=16)
def model_catalog(base_url: str) -> ModelList:
    """Cache active metadata briefly; explicit refresh clears it after promotion."""
    with ApiClient(base_url) as client:
        return client.models()


def render_header_branding() -> None:
    """Brand the Streamlit 1.45.1 header while retaining its controls."""
    logo_path = Path(__file__).resolve().parent / "views" / "image.png"
    logo_data = base64.b64encode(logo_path.read_bytes()).decode("ascii")
    st.markdown(
        f"""
        <style>
        header[data-testid="stHeader"] [data-testid="stAppDeployButton"] {{
            display: none;
        }}
        /* Temporarily hide Streamlit's expandable status and rerun controls. */
        header[data-testid="stHeader"] [data-testid="stStatusWidget"] {{
            display: none;
        }}
        section[data-testid="stSidebar"][aria-expanded="true"] {{
            width: 250px !important;
            min-width: 250px !important;
            max-width: 250px !important;
        }}
        header[data-testid="stHeader"]::before {{
            content: "PAN ASIA BANK";
            position: absolute;
            left: 64px;
            top: 50%;
            transform: translateY(-50%);
            max-width: calc(100% - 184px);
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            font-size: 2rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            line-height: 1.2;
            color: inherit;
            pointer-events: none;
        }}
        header[data-testid="stHeader"] {{
            border-bottom: 1px solid rgba(128, 128, 128, 0.25);
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.08);
        }}
        header[data-testid="stHeader"] [data-testid="stToolbar"] {{
            top: 50%;
            right: 24px;
            transform: translateY(-50%);
            align-items: center;
        }}
        header[data-testid="stHeader"] [data-testid="stMainMenu"] {{
            display: inline-flex;
            align-items: center;
            gap: 12px;
        }}
        header[data-testid="stHeader"] [data-testid="stMainMenu"]::before {{
            content: "";
            display: block;
            flex: 0 0 48px;
            width: 58px;
            height: 46px;
            background: url("data:image/png;base64,{logo_data}") center / contain no-repeat;
            pointer-events: none;
        }}
        @media (max-width: 768px) {{
            header[data-testid="stHeader"] [data-testid="stToolbar"] {{
                right: 16px;
            }}
            header[data-testid="stHeader"]::before {{
                left: 56px;
                max-width: calc(100% - 168px);
                font-size: clamp(0.875rem, 3vw, 1.125rem);
                letter-spacing: 0.02em;
            }}
        }}
        @media (min-width: 769px) {{
            body:has(section[data-testid="stSidebar"][aria-expanded="true"])
            header[data-testid="stHeader"]::before {{
                left: 274px;
                max-width: calc(100% - 394px);
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def select_view(view: str) -> None:
    """Keep navigation selection across Streamlit reruns."""
    st.session_state["active_view"] = view


def verify_stack(base_url: str) -> None:
    """Verify the API uses the legacy response schema."""
    with ApiClient(base_url) as client:
        client.health()


def main() -> None:
    """Render API-only dashboard navigation and actionable service error states."""
    st.set_page_config(page_title="The Golden Outlook", layout="wide")
    render_header_branding()
    # st.title("The Golden Outlook")
    # st.subheader("Gold Price Prediction")
    st.markdown(
        """
        <h1 style="margin: 0; padding-bottom: 0;">
            The Golden Outlook
        </h1>
        <h4 style="margin-top: 4px; padding-top: 0;">
            Gold Price Prediction
        </h4>
        """,
        unsafe_allow_html=True,
    )
    base_url = os.environ.get("GOLD_API_URL", "http://127.0.0.1:8000")
    # st.sidebar.caption(f"API: {base_url}")
    if st.sidebar.button("Refresh API data"):
        st.cache_data.clear()
        clear_read_cache()
        st.session_state.pop("spot_result", None)
    try:
        verify_stack(base_url)
        catalog = model_catalog(base_url)
        if not catalog.items:
            st.info("No models promoted. Publish and promote a model from a notebook.")
            return
        identity = st.sidebar.selectbox(
            "Model", [item.model_id for item in catalog.items]
        )
        metadata = next(item for item in catalog.items if item.model_id == identity)
        st.sidebar.caption(f"Version: {metadata.version} | recipe: {metadata.recipe}")
        view_labels = {
            "Test evaluation": "📊 Test evaluation",
            "Future forecasts": "📈 Future forecasts",
            "Spot prediction": "🎯 Spot prediction",
        }
        st.session_state.setdefault("active_view", "Test evaluation")
        if st.session_state["active_view"] == "Spot prediction":
            st.session_state["active_view"] = "Test evaluation"
        st.sidebar.markdown("View")
        for view_name, label in view_labels.items():
            st.sidebar.button(
                label,
                key=f"view_{view_name}",
                disabled=view_name == "Spot prediction",
                use_container_width=True,
                type=(
                    "primary"
                    if st.session_state["active_view"] == view_name
                    else "secondary"
                ),
                on_click=select_view,
                args=(view_name,),
            )
        view = st.session_state["active_view"]
        with ApiClient(base_url, cache_version=metadata.version) as client:
            with st.spinner("Loading API data…"):
                if view == "Test evaluation":
                    test_evaluation.render(client, metadata)
                elif view == "Future forecasts":
                    future_forecast.render(client, metadata)
                else:
                    spot_prediction.render(client, metadata)
    except ApiError as exc:
        st.error(str(exc))
        if exc.status_code == 409:
            st.cache_data.clear()
            clear_read_cache()
            st.session_state.pop("spot_result", None)
            st.info("Refresh API data to load the current model inputs.")


if __name__ == "__main__":
    main()
