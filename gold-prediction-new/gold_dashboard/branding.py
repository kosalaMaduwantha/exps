"""Shared Pan Asia dashboard branding."""

import base64
from pathlib import Path

import streamlit as st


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


