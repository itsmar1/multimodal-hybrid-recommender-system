"""Movie card rendering utilities."""

import numpy as np
import streamlit as st


def get_movie_info(movie_idx: int, state: dict) -> dict:
    """Retrieve movie information from state."""
    mid = state["idx_to_mid"].get(movie_idx, 0)
    try:
        row = state["movies_df"].loc[mid]
        return {"title": row["title"], "genres": row["genres"], "year": row["year"]}
    except Exception:
        return {"title": f"Movie {mid}", "genres": "", "year": None}


def render_movie_card(movie_idx: int, score: float, state: dict, rank: int = 0) -> None:
    """Render a single movie card with score and metadata."""
    info = get_movie_info(movie_idx, state)
    title = info["title"]
    genres = info["genres"]
    year = int(info["year"]) if info["year"] and not np.isnan(info["year"]) else ""

    genre_html = "".join(
        f'<span class="genre-tag">{g}</span>'
        for g in genres.split("|") if g
    )

    st.markdown(f"""
    <div class="rec-card">
        <span class="score-pill">{score:.3f}</span>
        <div style="font-size:14px; font-weight:500; color:#dddde8; margin-bottom:4px;">
            {rank}. {title} <span style="color:#3e3e56; font-size:12px;">{year}</span>
        </div>
        <div>{genre_html}</div>
    </div>
    """, unsafe_allow_html=True)


def render_enhanced_movie_card(title: str, year: str, genres: str) -> None:
    """Render an enhanced movie card with larger size."""
    genre_html = "".join(f'<span class="genre-tag">{g}</span>' for g in genres.split("|") if g)
    st.markdown(f"""
    <div class="rec-card" style="padding:20px;">
        <div style="font-size:22px;font-family:'DM Serif Display',serif;color:#e8e8f0;margin-bottom:6px;">{title}</div>
        <div style="color:#3e3e56;font-size:13px;margin-bottom:10px;">{year}</div>
        <div>{genre_html}</div>
    </div>
    """, unsafe_allow_html=True)