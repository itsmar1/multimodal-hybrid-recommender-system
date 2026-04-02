"""Sidebar component for navigation and metrics."""

import json
from pathlib import Path
import streamlit as st



def render_sidebar(state: dict) -> str:
    """Render sidebar and return selected page."""
    with st.sidebar:
        st.markdown("### 🎬 Hybrid Recommender")
        st.markdown(
            "<div style='color:#3e3e56;font-size:12px;margin-bottom:20px;'>Multimodal · CF + CBF + Fusion</div>",
            unsafe_allow_html=True)

        page = st.radio(
            "Navigate",
            ["Recommendations", "Model Comparison", "Movie Explorer"],
            label_visibility="collapsed",
        )

        st.markdown("<hr class='divider'>", unsafe_allow_html=True)

        # Display dataset metrics
        n_users = state["data"]["n_users"]
        n_movies = state["data"]["n_items"]

        st.markdown(f"""
        <div class="metric-box" style="margin-bottom:8px;">
            <div class="val">{n_users:,}</div>
            <div class="lbl">Users</div>
        </div>
        <div class="metric-box" style="margin-bottom:8px;">
            <div class="val">{n_movies:,}</div>
            <div class="lbl">Movies</div>
        </div>
        """, unsafe_allow_html=True)

        # Display results if available
        results = get_ndcg_results()
        if results:
            st.markdown("<hr class='divider'>", unsafe_allow_html=True)
            st.markdown(
                "<div style='color:#5e5e78;font-size:11px;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:8px;'>Test Set NDCG@10</div>",
                unsafe_allow_html=True)

            for model_name, scores in results.items():
                short = model_name.split("(")[0].strip()
                ndcg = scores.get("ndcg@10", 0)
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;font-size:12px;color:#9090b0;margin-bottom:4px;'>"
                    f"<span>{short}</span><span style='color:#c8c7d0;font-weight:500;'>{ndcg:.4f}</span></div>",
                    unsafe_allow_html=True,
                )

    return page





def get_ndcg_results() -> dict:
    """Load NDCG results from runs directory if available."""
    results_path = Path("runs/final_comparison.json")
    if results_path.exists():
        with open(results_path) as f:
            return json.load(f)
    return {}