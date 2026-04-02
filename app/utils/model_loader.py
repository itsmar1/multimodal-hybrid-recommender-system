"""Model loading and initialization utilities."""

import sys
from pathlib import Path

import torch
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


@st.cache_resource(show_spinner="Loading models…")
def load_everything():
    """Load all models and data (cached per session)."""
    from config import CBF, CF, HYBRID, MODELS_DIR
    from services.data.data_loader import prepare_data
    from services.data.feature_store import FeatureStore
    from models.cf.matrix_factorization import ALSMatrixFactorization
    from models.cbf.two_tower import TwoTowerModel
    from models.hybrid.fusion import HybridRecommender

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = prepare_data()

    feature_store = FeatureStore()
    feature_store._load_if_needed()

    # CF model
    als_paths = sorted(MODELS_DIR.glob("als_*.npz"))
    cf_model = (ALSMatrixFactorization.load(als_paths[-1]) if als_paths
                else ALSMatrixFactorization(data["n_users"], data["n_items"], CF["n_factors"]))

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
        cbf_model = TwoTowerModel(
            n_users=data["n_users"],
            user_feat_dim=feature_store.user_feature_dim,
            clip_dim=CBF["clip_embed_dim"],
            user_embed_dim=CBF["user_embed_dim"],
            hidden_dims=CBF["user_hidden_dims"],
            output_dim=CBF["output_dim"],
        ).to(device)
    cbf_model.eval()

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

    # Pre-encode movie matrix for similarity search
    fused_emb = feature_store._fused_emb
    cbf_movie_vecs = cbf_model.encode_all_movies(fused_emb.to(device)).cpu().numpy()

    # Lookups
    idx_to_mid = {v: k for k, v in data["movie_enc"].items()}
    movies_df = data["movies"].set_index("movie_id")
    train_seen = data["train"].groupby("user_idx")["movie_idx"].apply(set).to_dict()

    return dict(
        data=data,
        feature_store=feature_store,
        cf_model=cf_model,
        cbf_model=cbf_model,
        recommender=rec,
        cbf_movie_vecs=cbf_movie_vecs,
        idx_to_mid=idx_to_mid,
        movies_df=movies_df,
        train_seen=train_seen,
        device=device,
    )