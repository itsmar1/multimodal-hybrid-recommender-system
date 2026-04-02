"""Streamlit demo for the Multimodal Hybrid Recommender System.

Three panels:
    1. Recommendations  — pick a user + model, see top-K personalised results
    2. Model Comparison — run all four modes side-by-side for the same user
    3. Movie Explorer   — search by title, view similar movies (CLIP-based)

Run:
    streamlit run app/main.py
"""

import streamlit as st

from components.styles import load_custom_css
from components.sidebar import render_sidebar
from components.pages.recommendations import render_recommendations_page
from components.pages.comparison import render_comparison_page
from components.pages.explorer import render_explorer_page
from utils.model_loader import load_everything

# Page config (must be first Streamlit call)
st.set_page_config(
    page_title="Hybrid Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load custom CSS
st.markdown(load_custom_css(), unsafe_allow_html=True)


def main():
    """Main application entry point."""
    state = load_everything()
    page = render_sidebar(state)

    if page == "Recommendations":
        render_recommendations_page(state)
    elif page == "Model Comparison":
        render_comparison_page(state)
    elif page == "Movie Explorer":
        render_explorer_page(state)


if __name__ == "__main__":
    main()