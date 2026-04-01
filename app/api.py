"""
FastAPI backend for the Multimodal Hybrid Recommender System.

Exposes four REST endpoints:

    GET  /recommend/{user_id}   — top-K recommendations for a user
    GET  /similar/{movie_id}    — movies similar to a given movie (item-item)
    GET  /movie/{movie_id}      — movie metadata + embeddings
    GET  /user/{user_id}        — user profile + activity summary
    GET  /health                — readiness check

All endpoints support a ?mode= query parameter to switch between:
    cf_only | cbf_only | weighted | learned (default)
"""

import logging
from contextlib import asynccontextmanager
from typing import List, Optional, Dict

import numpy as np
import torch
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from config import MODELS_DIR, CBF, HYBRID, CF
from models.cbf.two_tower import TwoTowerModel
from models.cf.matrix_factorization import ALSMatrixFactorization
from models.hybrid.fusion import HybridRecommender
from services.data.data_loader import prepare_data
from services.data.feature_store import FeatureStore

logger = logging.getLogger(__name__)



# Global model registry (loaded once at startup)
_state: Dict = {}

def _load_models() -> None:
    """Load all trained models and data into the global state dict."""
    logger.info("[API] Loading models …")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _state["device"] = device

    # Data
    data = prepare_data()
    _state["data"] = data

    feature_store = FeatureStore()
    feature_store._load_if_needed()
    _state["feature_store"] = feature_store

    # Movie title lookup
    movies = data["movies"]
    idx_to_mid = {v: k for k, v in data["movie_enc"].items()}
    mid_to_meta = {
        row.movie_id: {"title": row.title, "genres": row.genres, "year": row.year}
        for row in movies.itertuples()
    }
    _state["idx_to_mid"] = idx_to_mid
    _state["mid_to_meta"] = mid_to_meta
    _state["movie_enc"] = data["movie_enc"]
    _state["user_enc"] = data["user_enc"]
    _state["n_users"] = data["n_users"]
    _state["n_items"] = data["n_items"]

    # Seen-items lookup per user (exclude from recommendations)
    train_df = data["train"]
    seen = train_df.groupby("user_idx")["movie_idx"].apply(set).to_dict()
    _state["seen_items"] = seen

    # CF model
    als_paths = sorted(MODELS_DIR.glob("als_*.npz"))
    if als_paths:
        cf_model = ALSMatrixFactorization.load(als_paths[-1])
    else:
        logger.warning("[API] No ALS checkpoint — using random CF model")
        cf_model = ALSMatrixFactorization(data["n_users"], data["n_items"], CF["n_factors"])
    _state["cf_model"] = cf_model

    # CBF model
    cbf_paths = sorted(MODELS_DIR.glob("two_tower_*.pt"))
    if cbf_paths:
        cbf_model = TwoTowerModel.load(
            cbf_paths[-1],
            n_users=data["n_users"],
            user_feat_dim=feature_store.user_feature_dim,
            clip_dim=CBF["clip_embed_dim"],
            user_embed_dim=CBF["user_embed_dim"],
            hidden_dims=CBF["user_hidden_dims"],
            output_dim=CBF["output_dim"],
        ).to(device)
    else:
        logger.warning("[API] No Two-Tower checkpoint — using random CBF model")
        cbf_model = TwoTowerModel(
            n_users=data["n_users"],
            user_feat_dim=feature_store.user_feature_dim,
            clip_dim=CBF["clip_embed_dim"],
            user_embed_dim=CBF["user_embed_dim"],
            hidden_dims=CBF["user_hidden_dims"],
            output_dim=CBF["output_dim"],
        ).to(device)
    cbf_model.eval()
    _state["cbf_model"] = cbf_model

    # Hybrid recommender
    rec = HybridRecommender(
        cf_model=cf_model,
        cbf_model=cbf_model,
        feature_store=feature_store,
        alpha=HYBRID["alpha"],
        cf_dim=CF["n_factors"],
        cbf_dim=CBF["output_dim"],
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    fusion_paths = sorted(MODELS_DIR.glob("learned_fusion_*.pt"))
    if fusion_paths:
        rec.load_fusion_weights(fusion_paths[-1])
    _state["recommender"] = rec

    # Pre-encode all movies for item-item similarity
    logger.info("[API] Pre-encoding movie matrix for similarity search …")
    fused_emb = feature_store._fused_emb
    cbf_movie_vecs = cbf_model.encode_all_movies(fused_emb.to(device)).cpu().numpy()
    _state["cbf_movie_vecs"] = cbf_movie_vecs

    logger.info("[API] All models loaded and ready.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_models()
    yield
    _state.clear()



# App
app = FastAPI(
    title="Multimodal Hybrid Recommender API",
    description="CF + CBF + Hybrid movie recommendations powered by CLIP",
    version="1.0.0",
    lifespan=lifespan
)


app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["GET"],
    allow_headers  = ["*"],
)



# Response Models
class MovieMeta(BaseModel):
    movie_idx: int
    movie_id:  int
    title:     str
    genres:    str
    year:      Optional[float]
    score:     float


class RecommendResponse(BaseModel):
    user_idx:     int
    mode:         str
    k:            int
    recommendations: List[MovieMeta]


class SimilarResponse(BaseModel):
    query_movie_idx: int
    query_title:     str
    mode:            str
    similar:         List[MovieMeta]


class MovieResponse(BaseModel):
    movie_idx:  int
    movie_id:   int
    title:      str
    genres:     str
    year:       Optional[float]
    n_ratings:  int
    avg_rating: float


class UserResponse(BaseModel):
    user_idx:     int
    n_ratings:    int
    avg_rating:   float
    top_genres:   List[str]


class HealthResponse(BaseModel):
    status:   str
    n_users:  int
    n_movies: int
    models:   Dict[str, bool]



# Helper
def _movie_meta(movie_idx: int, score: float) -> MovieMeta:
    mid  = _state["idx_to_mid"].get(movie_idx, 0)
    meta = _state["mid_to_meta"].get(mid, {"title": "Unknown", "genres": "", "year": None})
    return MovieMeta(
        movie_idx = movie_idx,
        movie_id  = mid,
        title     = meta["title"],
        genres    = meta["genres"],
        year      = meta["year"] if meta["year"] and not np.isnan(meta["year"]) else None,
        score     = round(float(score), 4),
    )


def _validate_mode(mode: str) -> str:
    valid = {"cf_only", "cbf_only", "weighted", "learned"}
    if mode not in valid:
        raise HTTPException(400, f"mode must be one of {valid}")
    return mode



# Endpoints
@app.get("/health", response_model=HealthResponse)
def health():
    """Readiness check — confirms all models are loaded."""
    return HealthResponse(
        status   = "ok",
        n_users  = _state.get("n_users", 0),
        n_movies = _state.get("n_items", 0),
        models   = {
            "cf":     "cf_model"    in _state,
            "cbf":    "cbf_model"   in _state,
            "hybrid": "recommender" in _state,
        },
    )


@app.get("/recommend/{user_idx}", response_model=RecommendResponse)
def recommend(
    user_idx: int,
    k:    int = Query(default=10, ge=1, le=50, description="Number of recommendations"),
    mode: str = Query(default="learned", description="Fusion mode: cf_only|cbf_only|weighted|learned"),
):
    """
    Return top-K movie recommendations for a user.

    The ?mode parameter lets you switch between all four model strategies
    at runtime — useful for the Streamlit demo's model comparison panel.
    """
    mode = _validate_mode(mode)

    if user_idx < 0 or user_idx >= _state["n_users"]:
        raise HTTPException(404, f"user_idx {user_idx} out of range [0, {_state['n_users']-1}]")

    seen   = _state["seen_items"].get(user_idx, set())
    recs   = _state["recommender"].recommend(user_idx, k=k, mode=mode, seen_items=seen)

    return RecommendResponse(
        user_idx         = user_idx,
        mode             = mode,
        k                = k,
        recommendations  = [_movie_meta(idx, score) for idx, score in recs],
    )


@app.get("/similar/{movie_idx}", response_model=SimilarResponse)
def similar(
    movie_idx: int,
    k:    int = Query(default=10, ge=1, le=50),
    mode: str = Query(default="cbf_only",
                      description="cbf_only uses CLIP embeddings; cf_only uses ALS item factors"),
):
    """
    Find movies most similar to a given movie.

    CBF mode uses the CLIP (text + image) movie embeddings — cosine similarity
    in the shared semantic space finds thematically and visually similar films.

    CF mode uses ALS item factor vectors — similarity here reflects movies that
    are rated similarly by the same users (collaborative similarity).
    """
    mode = _validate_mode(mode)

    if movie_idx < 0 or movie_idx >= _state["n_items"]:
        raise HTTPException(404, f"movie_idx {movie_idx} out of range")

    if mode in ("cbf_only", "weighted", "learned"):
        # CLIP-based item similarity
        query_vec = _state["cbf_movie_vecs"][movie_idx]   # (D,)
        scores    = _state["cbf_movie_vecs"] @ query_vec   # (n_movies,)
        scores[movie_idx] = -np.inf                        # exclude self
        top_k     = np.argpartition(scores, -k)[-k:]
        top_k     = top_k[np.argsort(scores[top_k])[::-1]]
        results   = [(int(i), float(scores[i])) for i in top_k]

    else:
        # ALS item-factor similarity
        cf_model  = _state["cf_model"]
        query_vec = cf_model.Q[movie_idx]
        scores    = cf_model.Q @ query_vec
        scores[movie_idx] = -np.inf
        top_k     = np.argpartition(scores, -k)[-k:]
        top_k     = top_k[np.argsort(scores[top_k])[::-1]]
        results   = [(int(i), float(scores[i])) for i in top_k]

    mid   = _state["idx_to_mid"].get(movie_idx, 0)
    title = _state["mid_to_meta"].get(mid, {}).get("title", "Unknown")

    return SimilarResponse(
        query_movie_idx = movie_idx,
        query_title     = title,
        mode            = mode,
        similar         = [_movie_meta(idx, score) for idx, score in results],
    )


@app.get("/movie/{movie_idx}", response_model=MovieResponse)
def movie_detail(movie_idx: int):
    """Movie metadata plus rating statistics from the training set."""
    if movie_idx < 0 or movie_idx >= _state["n_items"]:
        raise HTTPException(404, f"movie_idx {movie_idx} out of range")

    mid  = _state["idx_to_mid"].get(movie_idx, 0)
    meta = _state["mid_to_meta"].get(mid, {"title": "Unknown", "genres": "", "year": None})

    train_df    = _state["data"]["train"]
    movie_rows  = train_df[train_df["movie_idx"] == movie_idx]["rating"]
    n_ratings   = len(movie_rows)
    avg_rating  = float(movie_rows.mean()) if n_ratings > 0 else 0.0

    return MovieResponse(
        movie_idx  = movie_idx,
        movie_id   = mid,
        title      = meta["title"],
        genres     = meta["genres"],
        year       = meta["year"] if meta["year"] and not np.isnan(meta["year"]) else None,
        n_ratings  = n_ratings,
        avg_rating = round(avg_rating, 2),
    )


@app.get("/user/{user_idx}", response_model=UserResponse)
def user_profile(user_idx: int):
    """User activity summary — rating count, average, and top genres."""
    if user_idx < 0 or user_idx >= _state["n_users"]:
        raise HTTPException(404, f"user_idx {user_idx} out of range")

    train_df    = _state["data"]["train"]
    user_rows   = train_df[train_df["user_idx"] == user_idx]
    n_ratings   = len(user_rows)
    avg_rating  = float(user_rows["rating"].mean()) if n_ratings > 0 else 0.0

    # Top genres from highly-rated movies
    liked_movie_indices = user_rows[user_rows["rating"] >= 4.0]["movie_idx"].values
    genre_counts: Dict[str, int] = {}
    for midx in liked_movie_indices:
        mid    = _state["idx_to_mid"].get(int(midx), 0)
        genres = _state["mid_to_meta"].get(mid, {}).get("genres", "")
        for g in genres.split("|"):
            if g:
                genre_counts[g] = genre_counts.get(g, 0) + 1
    top_genres = sorted(genre_counts, key=genre_counts.get, reverse=True)[:5]

    return UserResponse(
        user_idx   = user_idx,
        n_ratings  = n_ratings,
        avg_rating = round(avg_rating, 2),
        top_genres = top_genres,
    )

