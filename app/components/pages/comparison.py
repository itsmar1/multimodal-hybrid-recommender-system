"""Model comparison page showing all models side-by-side."""

import pandas as pd
import streamlit as st
from ..movie_card import render_movie_card
from ..styles import MODE_BADGE


def render_comparison_page(state: dict) -> None:
    """Render the model comparison page."""
    st.markdown('<div class="page-title">Model Comparison</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">See all four models side-by-side for the same user. Spot where they agree and diverge.</div>',
        unsafe_allow_html=True)

    col_a, col_b = st.columns([1, 3])
    with col_a:
        user_idx = st.number_input("User index", min_value=0,
                                   max_value=state["data"]["n_users"] - 1, value=7, step=1)
        k = st.slider("K per model", 5, 15, 5)

    with col_b:
        seen = state["train_seen"].get(user_idx, set())
        modes = ["cf_only", "cbf_only", "weighted", "learned"]

        with st.spinner("Running all four models…"):
            all_recs = {
                m: state["recommender"].recommend(user_idx, k=k, mode=m, seen_items=seen)
                for m in modes
            }

        cols = st.columns(4, gap="small")
        for col, mode in zip(cols, modes):
            badge_label, badge_cls = MODE_BADGE[mode]
            with col:
                st.markdown(f'<span class="model-badge {badge_cls}">{badge_label}</span>', unsafe_allow_html=True)
                for rank, (movie_idx, score) in enumerate(all_recs[mode], start=1):
                    render_movie_card(movie_idx, score, state, rank)

    # Overlap analysis
    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    st.markdown("**Recommendation overlap between models**")

    sets = {m: set(idx for idx, _ in recs) for m, recs in all_recs.items()}
    labels = [MODE_BADGE[m][0] for m in modes]
    overlap = pd.DataFrame(
        [[len(sets[a] & sets[b]) for b in modes] for a in modes],
        index=labels, columns=labels,
    )
    st.dataframe(overlap, use_container_width=True)
    st.caption(
        "Cell value = number of movies recommended by both models. High overlap = models agree; low = different signal sources.")