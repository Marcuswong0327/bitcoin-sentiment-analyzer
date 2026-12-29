"""Shared Streamlit styling and colour constants."""

from __future__ import annotations

import streamlit as st

NAVY = "#0B2545"
NAVY_MID = "#16365C"
GOLD = "#C4A35A"
CREAM = "#F4F1EA"
INK = "#1B2430"
NEGATIVE = "#B42318"
NEUTRAL = "#B45309"
POSITIVE = "#1E7A46"
MUTED = "#5C6773"

SENTIMENT_COLOURS = {
    "Negative": NEGATIVE,
    "Neutral": NEUTRAL,
    "Positive": POSITIVE,
}
SENTIMENT_EMOJI = {
    "Negative": "🔻",
    "Neutral": "➖",
    "Positive": "🔺",
}

CSS = f"""
<style>
    .stApp {{
        background: {CREAM};
    }}
    [data-testid="stSidebar"] {{
        background: {NAVY};
    }}
    [data-testid="stSidebar"] * {{
        color: #F7F4EC !important;
    }}
    [data-testid="stSidebar"] .stRadio label {{
        color: #F7F4EC !important;
    }}
    [data-testid="stHeader"] {{
        background: transparent;
    }}
    h1, h2, h3 {{
        color: {NAVY};
        letter-spacing: -0.02em;
    }}
    .hero {{
        background: linear-gradient(135deg, {NAVY} 0%, {NAVY_MID} 70%, #1F4E79 100%);
        color: #F7F4EC;
        padding: 1.6rem 1.8rem 1.4rem 1.8rem;
        border-radius: 16px;
        margin-bottom: 1.2rem;
        border-bottom: 4px solid {GOLD};
    }}
    .hero h1 {{
        color: #F7F4EC !important;
        margin: 0 0 0.4rem 0;
        font-size: 1.85rem;
    }}
    .hero p {{
        color: #E6E0D2;
        margin: 0.2rem 0;
        font-size: 1.02rem;
    }}
    .kpi-card {{
        background: white;
        border: 1px solid #E4DDD0;
        border-radius: 14px;
        padding: 0.9rem 1rem;
        min-height: 108px;
        box-shadow: 0 1px 2px rgba(11, 37, 69, 0.05);
    }}
    .kpi-label {{
        color: {MUTED};
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }}
    .kpi-value {{
        color: {NAVY};
        font-size: 1.45rem;
        font-weight: 700;
        margin-top: 0.2rem;
    }}
    .kpi-note {{
        color: {MUTED};
        font-size: 0.82rem;
    }}
    .note-box {{
        background: #FFF8EA;
        border-left: 4px solid {GOLD};
        padding: 0.85rem 1rem;
        border-radius: 8px;
        color: {INK};
    }}
    .warn-box {{
        background: #FDECEC;
        border-left: 4px solid {NEGATIVE};
        padding: 0.85rem 1rem;
        border-radius: 8px;
    }}
    .ok-box {{
        background: #EAF6EF;
        border-left: 4px solid {POSITIVE};
        padding: 0.85rem 1rem;
        border-radius: 8px;
    }}
    .sentiment-banner {{
        border-radius: 14px;
        padding: 1rem 1.2rem;
        color: white;
        margin: 0.4rem 0 1rem 0;
    }}
    .token {{
        display: inline-block;
        padding: 0.22rem 0.55rem;
        margin: 0.15rem;
        border-radius: 999px;
        font-size: 0.95rem;
        border: 1px solid rgba(11, 37, 69, 0.08);
    }}
    .clean-box {{
        background: #FFFFFF;
        border: 1px solid #E4DDD0;
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        color: {NAVY};
        line-height: 1.5;
        white-space: normal;
        overflow-wrap: anywhere;
    }}
    .step-card {{
        background: white;
        border-radius: 14px;
        padding: 1rem;
        border: 1px solid #E4DDD0;
        min-height: 150px;
    }}
    .pipe-step {{
        background: white;
        border: 1px solid #E4DDD0;
        border-radius: 12px;
        padding: 0.8rem 0.9rem;
        text-align: center;
        min-height: 148px;
    }}
    .small-muted {{
        color: {MUTED};
        font-size: 0.9rem;
    }}
    div[data-testid="stMetricValue"] {{
        color: {NAVY};
    }}
</style>
"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def kpi_card(label: str, value: str, note: str = "") -> str:
    note_html = f'<div class="kpi-note">{note}</div>' if note else ""
    return (
        f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>{note_html}</div>'
    )


def sentiment_banner(label: str, confidence: float) -> str:
    colour = SENTIMENT_COLOURS[label]
    emoji = SENTIMENT_EMOJI[label]
    return (
        f'<div class="sentiment-banner" style="background:{colour};">'
        f'<div style="font-size:0.9rem; opacity:0.9;">Predicted sentiment</div>'
        f'<div style="font-size:1.8rem; font-weight:700;">{emoji} {label}</div>'
        f'<div>Confidence {confidence:.1%}</div></div>'
    )
