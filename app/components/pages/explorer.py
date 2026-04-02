"""Movie explorer page for searching and finding similar movies."""

import numpy as np
import streamlit as st
from ..movie_card import render_movie_card, render_enhanced_movie_card


def render_explorer_page(state: dict) -> None:
    """Render the movie explorer page."""
    st.markdown('<div class="page-title">Movie Explorer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Search for a movie, inspect its metadata, and find similar titles via CLIP embeddings.</div>',
        unsafe_allow_html=True)

    # Search box
    query = st.text_input("Search by title", placeholder="e.g. Toy Story, Pulp Fiction…")

    movies_df = state["data"]["movies"]
    if query:
        mask = movies_df["title"].str.contains(query, case=False, na=False)
        matches = movies_df[mask].head(10)

        if matches.empty:
            st.warning("No movies found matching that title.")
            return

        chosen_title = st.selectbox(
            "Select movie",
            matches["title"].tolist(),
        )
        chosen_row = matches[matches["title"] == chosen_title].iloc[0]
        chosen_mid = int(chosen_row["movie_id"])
        chosen_idx = state["data"]["movie_enc"].get(chosen_mid)

        if chosen_idx is None:
            st.error("Movie not in the embedding index.")
            return

        # Movie card
        col_info, col_stats = st.columns([2, 1])
        with col_info:
            year = int(chosen_row["year"]) if not np.isnan(chosen_row["year"]) else "N/A"
            genres = chosen_row["genres"]
            render_enhanced_movie_card(chosen_title, str(year), genres)

        with col_stats:
            train_df = state["data"]["train"]
            movie_rows = train_df[train_df["movie_idx"] == chosen_idx]["rating"]
            n_r = len(movie_rows)
            avg_r = movie_rows.mean() if n_r else 0
            st.markdown(f"""
            <div class="metric-box" style="margin-bottom:8px;">
                <div class="val">{n_r}</div><div class="lbl">Ratings</div>
            </div>
            <div class="metric-box">
                <div class="val">{avg_r:.2f}★</div><div class="lbl">Avg rating</div>
            </div>
            """, unsafe_allow_html=True)

        # Similarity panel
        st.markdown("<hr class='divider'>", unsafe_allow_html=True)
        sim_mode = st.radio(
            "Similarity method",
            ["cbf_only", "cf_only"],
            format_func=lambda m:
            {"cbf_only": "CLIP semantic (text + image)", "cf_only": "Collaborative (user behaviour)"}[m],
            horizontal=True,
        )
        k_sim = st.slider("Similar movies (K)", 5, 20, 8)

        # Compute similarity
        query_vec = state["cbf_movie_vecs"][chosen_idx] if sim_mode == "cbf_only" else state["cf_model"].Q[chosen_idx]
        matrix = state["cbf_movie_vecs"] if sim_mode == "cbf_only" else state["cf_model"].Q

        scores = matrix @ query_vec
        scores[chosen_idx] = -np.inf
        top_k = np.argpartition(scores, -k_sim)[-k_sim:]
        top_k = top_k[np.argsort(scores[top_k])[::-1]]

        method_label = "CLIP Semantic Similarity" if sim_mode == "cbf_only" else "Collaborative Similarity"
        st.markdown(f"**{method_label}** — most similar to *{chosen_title}*")

        cols = st.columns(2)
        for i, movie_idx in enumerate(top_k):
            with cols[i % 2]:
                render_movie_card(int(movie_idx), float(scores[movie_idx]), state, i + 1)