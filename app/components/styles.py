"""Custom styling and constants for the Streamlit app."""



# Mode badge configuration
MODE_BADGE = {
    "cf_only": ("CF (ALS)", "badge-cf"),
    "cbf_only": ("CBF (Two-Tower)", "badge-cbf"),
    "weighted": ("Weighted Hybrid", "badge-weighted"),
    "learned": ("Learned Hybrid", "badge-learned"),
}


def load_custom_css() -> str:
    """Return custom CSS for cinematic theme."""
    return """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    h1, h2, h3 {
        font-family: 'DM Serif Display', serif;
        letter-spacing: -0.02em;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #0d0d0f;
        border-right: 1px solid #1e1e24;
    }
    section[data-testid="stSidebar"] * {
        color: #c8c7d0 !important;
    }

    /* Cards */
    .rec-card {
        background: #14141a;
        border: 1px solid #1e1e28;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 10px;
        transition: border-color 0.2s;
    }
    .rec-card:hover { border-color: #3d3d52; }

    .score-pill {
        display: inline-block;
        background: #1a1a28;
        border: 1px solid #2e2e42;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 12px;
        font-weight: 500;
        color: #9b9bc0;
        float: right;
    }

    .genre-tag {
        display: inline-block;
        background: #191924;
        border-radius: 4px;
        padding: 1px 7px;
        font-size: 11px;
        color: #6e6e90;
        margin-right: 4px;
    }

    .model-badge {
        display: inline-block;
        border-radius: 5px;
        padding: 3px 10px;
        font-size: 11px;
        font-weight: 500;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 10px;
    }
    .badge-cf      { background: #0d2e24; color: #1D9E75; border: 1px solid #1D9E75; }
    .badge-cbf     { background: #1a1230; color: #7F77DD; border: 1px solid #534AB7; }
    .badge-weighted{ background: #2a1f08; color: #EF9F27; border: 1px solid #BA7517; }
    .badge-learned { background: #2a100a; color: #F0997B; border: 1px solid #993C1D; }

    .metric-box {
        background: #12121a;
        border: 1px solid #1e1e28;
        border-radius: 8px;
        padding: 12px 16px;
        text-align: center;
    }
    .metric-box .val {
        font-family: 'DM Serif Display', serif;
        font-size: 28px;
        color: #e8e8f0;
    }
    .metric-box .lbl {
        font-size: 11px;
        color: #5e5e78;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }

    .page-title {
        font-family: 'DM Serif Display', serif;
        font-size: 32px;
        color: #e8e8f0;
        line-height: 1.2;
        margin-bottom: 4px;
    }
    .page-sub {
        color: #5e5e78;
        font-size: 14px;
        margin-bottom: 28px;
    }

    hr.divider {
        border: none;
        border-top: 1px solid #1e1e28;
        margin: 20px 0;
    }

    .stButton > button {
        background: #14141e;
        color: #c8c7d0;
        border: 1px solid #2e2e42;
        border-radius: 6px;
        font-family: 'DM Sans', sans-serif;
        font-size: 13px;
        padding: 6px 18px;
        transition: all 0.15s;
    }
    .stButton > button:hover {
        background: #1e1e2e;
        border-color: #534AB7;
        color: #e8e8f0;
    }
    </style>
    """


