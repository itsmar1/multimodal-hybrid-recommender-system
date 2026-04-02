"""Personalized recommendations page."""

import streamlit as st
from ..movie_card import render_movie_card
from ..styles import MODE_BADGE


def render_recommendations_page(state: dict) -> None:
    """Render the recommendations page."""
    st.markdown('<div class="page-title">Personalised Recommendations</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Pick a user and model to see top-K movie recommendations.</div>',
                unsafe_allow_html=True)

    col_ctrl, col_results = st.columns([1, 2], gap="large")

    with col_ctrl:
        user_idx = st.number_input(
            "User index", min_value=0,
            max_value=state["data"]["n_users"] - 1,
            value=42, step=1,
        )
        mode = st.selectbox(
            "Model",
            ["learned", "weighted", "cf_only", "cbf_only"],
            format_func=lambda m: MODE_BADGE[m][0],
        )
        k = st.slider("Recommendations (K)", min_value=5, max_value=30, value=10)

        run = st.button("Get Recommendations", use_container_width=True)

        # User profile
        render_user_profile(state["data"]["train"], user_idx)

    with col_results:
        badge_label, badge_cls = MODE_BADGE[mode]
        st.markdown(f'<span class="model-badge {badge_cls}">{badge_label}</span>', unsafe_allow_html=True)

        if run or True:  # Show on load too
            seen = state["train_seen"].get(user_idx, set())
            with st.spinner("Generating recommendations…"):
                recs = state["recommender"].recommend(user_idx, k=k, mode=mode, seen_items=seen)

            for rank, (movie_idx, score) in enumerate(recs, start=1):
                render_movie_card(movie_idx, score, state, rank)



def render_user_profile(train_df, user_idx: int) -> None:
    """Render user profile metrics."""
    user_rows = train_df[train_df["user_idx"] == user_idx]
    n_ratings = len(user_rows)
    avg_rating = user_rows["rating"].mean() if n_ratings else 0

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class="metric-box" style="margin-bottom:8px;">
        <div class="val">{n_ratings}</div>
        <div class="lbl">Ratings given</div>
    </div>
    <div class="metric-box">
        <div class="val">{avg_rating:.1f}★</div>
        <div class="lbl">Avg rating</div>
    </div>
    """, unsafe_allow_html=True)

    # Activity level label
    if n_ratings <= 5:
        level, color = "Cold-start user", "#D85A30"
    elif n_ratings <= 20:
        level, color = "Low activity", "#BA7517"
    elif n_ratings <= 50:
        level, color = "Medium activity", "#1D9E75"
    else:
        level, color = "Active user", "#534AB7"

    st.markdown(
        f"<div style='font-size:12px;color:{color};margin-top:8px;'>{level}</div>",
        unsafe_allow_html=True,
    )



