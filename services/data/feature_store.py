import json
import logging
from pathlib import Path
from typing import Optional, Dict

import numpy as np
import pandas as pd
import torch

from config import FEATURES_DIR, CBF, TMDB
from models.cbf.encoders.text_encoder import CLIPTextEncoder
from models.cbf.encoders.image_encoder import CLIPImageEncoder


logger = logging.getLogger(__name__)




class FeatureStore:
    """
    Manages precomputed embeddings for movies and users.

    Typical workflow:
        store = FeatureStore()
        store.build(movies_df, users_df, movie_enc, user_enc)
        # ... later, during training:
        movie_emb = store.get_movie_embedding(movie_idx)  # (512,)
        user_feat = store.get_user_features(user_idx)     # (n_demo,)
    """
    def __init__(self, feature_dir: Path = FEATURES_DIR):
        self.feature_dir = Path(feature_dir)
        self.feature_dir.mkdir(parents=True, exist_ok=True)

        self._text_emb: Optional[torch.Tensor] = None
        self._image_emb: Optional[torch.Tensor] = None
        self._fused_emb: Optional[torch.Tensor] = None
        self._user_feat: Optional[torch.Tensor] = None
        self._movie_id_to_idx: Optional[Dict[int, int]] = None


    # Build (run once)
    def build(
            self,
            movies_df,
            users_df,
            movie_enc: Dict[int, int],   # {original_movie_id → movie_idx}
            user_enc: Dict[int, int],   # {original_user_id  → user_idx}
            force_rebuild: bool = False
    ):
        """
        Precompute and cache all features.

        :param movies_df: DataFrame [movie_id, title, year, genres, genre_vector]
        :param users_df: DataFrame [user_id, age, gender, occupation]
        :param movie_enc: movie ID → 0-based index mapping
        :param user_enc: user  ID → 0-based index mapping
        :param force_rebuild: recompute even if cache exists
        :return:    self (for chaining)
        """
        logger.info("[FeatureStore] Building feature store …")

        self._build_movie_id_index(movies_df, movie_enc, force_rebuild)
        self._build_text_embeddings(movies_df, movie_enc, force_rebuild)
        self._build_image_embeddings(movies_df, movie_enc, force_rebuild)
        self._build_fused_embeddings(force_rebuild)
        self._build_user_features(users_df, user_enc, force_rebuild)

        logger.info("[FeatureStore] Feature store ready.")
        return self



    # Movie ID → index lookup
    def _build_movie_id_index(self, movies_df, movie_enc, force_rebuild: bool) -> None:
        path = self.feature_dir / "movie_id_to_idx.json"
        if path.exists() and not force_rebuild:
            logger.info("[FeatureStore] movie_id_to_idx exists, skipping")
            return

        # Map original movie_id → contiguous index used in embedding matrices
        id_to_idx = { int(mid): int(idx) for mid, idx in movie_enc.items()}

        with open(path, "w") as f:
            json.dump(id_to_idx, f)
        logger.info(f"[FeatureStore] Saved movie_id_to_idx ({len(id_to_idx)} entries)")

    # Text embeddings
    def _build_text_embeddings(self, movies_df, movie_enc, force_rebuild: bool) -> None:
        cache = self.feature_dir / "text_embeddings.pt"
        if cache.exists() and not force_rebuild:
            logger.info("[FeatureStore] text_embeddings.pt exists, skipping")
            return

        encoder = CLIPTextEncoder(model_name=CBF["clip_model"], freeze=True)

        # Order movies by their index so row i = movie at index i
        n_movies = len(movie_enc)
        idx_to_mid = {v: k for k, v in movie_enc.items()}
        movies_indexed = movies_df.set_index("movie_id").reindex(
            [idx_to_mid[i] for i in range(n_movies)]
        )

        embeddings = encoder.precompute_movie_embeddings(
            movies_indexed.reset_index(),
            cache_path=cache,
        )
        logger.info(f"[FeatureStore] text_embeddings: {embeddings.shape}")

    # Image embeddings
    def _build_image_embeddings(self, movies_df, movie_enc, force_rebuild: bool) -> None:
        cache = self.feature_dir / "image_embeddings.pt"
        if cache.exists() and not force_rebuild:
            logger.info("[FeatureStore] image_embeddings.pt exists, skipping")
            return

        encoder = CLIPImageEncoder(model_name=CBF["clip_model"], freeze=True)
        poster_dir = TMDB["poster_dir"]

        n_movies = len(movie_enc)
        idx_to_mid = {v: k for k, v in movie_enc.items()}
        movie_ids = [idx_to_mid[i] for i in range(n_movies)]

        embeddings = encoder.precompute_movie_embeddings(
            movie_ids=movie_ids,
            poster_dir=poster_dir,
            cache_path=cache,
        )
        logger.info(f"[FeatureStore] image_embeddings: {embeddings.shape}")

    # Fused embeddings (text + image → mean pool)
    def _build_fused_embeddings(self, force_rebuild: bool) -> None:
        """
        Fuse text and image embeddings by averaging (element-wise mean pool).

        If image embeddings are zero (poster unavailable), the fused embedding
        equals the text embedding — graceful degradation to text-only mode.

        For movies WITH posters, the fused embedding captures both visual
        style (poster art) and semantic content (title + genres).
        """
        cache = self.feature_dir / "fused_embeddings.pt"
        if cache.exists() and not force_rebuild:
            logger.info("[FeatureStore] fused_embeddings.pt exists, skipping")
            return

        text_path = self.feature_dir / "text_embeddings.pt"
        image_path = self.feature_dir / "image_embeddings.pt"

        if not text_path.exists() or not image_path.exists():
            logger.warning("[FeatureStore] Cannot build fused embeddings — run text/image first")
            return

        text_emb = torch.load(text_path, map_location="cpu")  # (N, 512)
        image_emb = torch.load(image_path, map_location="cpu")  # (N, 512)

        # Determine which movies have valid (non-zero) image embeddings
        image_norms = image_emb.norm(dim=-1, keepdim=True)  # (N, 1)
        has_image = (image_norms > 1e-6).float()  # (N, 1)

        # Weighted mean: (text + image) / 2 if image exists, else text only
        fused = (text_emb + image_emb * has_image) / (1.0 + has_image)

        # Re-normalise the fused vector
        fused = torch.nn.functional.normalize(fused, dim=-1)

        torch.save(fused, cache)

        n_with_image = int(has_image.sum().item())
        logger.info(
            f"[FeatureStore] fused_embeddings: {fused.shape} | "
            f"image coverage: {n_with_image}/{len(text_emb)} movies"
        )

    # User demographic features
    def _build_user_features(self, users_df, user_enc, force_rebuild: bool) -> None:
        """
        Build a simple demographic feature matrix for all users.

        Features (per user):
            - age (normalised to [0, 1])
            - gender (binary: 1=M, 0=F)
            - occupation (one-hot, 21 categories in MovieLens)
        Total: 1 + 1 + 21 = 23 dimensions
        """
        cache = self.feature_dir / "user_features.pt"
        if cache.exists() and not force_rebuild:
            logger.info("[FeatureStore] user_features.pt exists, skipping")
            return

        n_users = len(user_enc)
        idx_to_uid = {v: k for k, v in user_enc.items()}

        # Align users by index
        users_indexed = users_df.set_index("user_id").reindex(
            [idx_to_uid[i] for i in range(n_users)]
        ).reset_index()

        # Age: normalise to [0, 1] (max age in ML-100K is ~73)
        age = users_indexed["age"].fillna(users_indexed["age"].median()).values
        age_norm = (age - age.min()) / (age.max() - age.min() + 1e-6)

        # Gender: binary
        gender = (users_indexed["gender"].fillna("M") == "M").astype(float).values

        # Occupation: one-hot (21 standard ML-100K occupations)
        occ_series = users_indexed["occupation"].fillna("other")
        occ_dummies = pd.get_dummies(occ_series).values.astype(float)

        # Concatenate
        user_feat = np.concatenate([
            age_norm[:, None],
            gender[:, None],
            occ_dummies,
        ], axis=1)  # (n_users, 23+)

        user_feat_tensor = torch.tensor(user_feat, dtype=torch.float32)
        torch.save(user_feat_tensor, cache)
        logger.info(f"[FeatureStore] user_features: {user_feat_tensor.shape}")



    # Fast lookup API
    def _load_if_needed(self) -> None:
        """Lazy-load all cached tensors into memory."""
        if self._fused_emb is None:
            fp = self.feature_dir / "fused_embeddings.pt"
            if fp.exists():
                self._fused_emb = torch.load(fp, map_location="cpu")

        if self._text_emb is None:
            tp = self.feature_dir / "text_embeddings.pt"
            if tp.exists():
                self._text_emb = torch.load(tp, map_location="cpu")

        if self._image_emb is None:
            ip = self.feature_dir / "image_embeddings.pt"
            if ip.exists():
                self._image_emb = torch.load(ip, map_location="cpu")

        if self._user_feat is None:
            up = self.feature_dir / "user_features.pt"
            if up.exists():
                self._user_feat = torch.load(up, map_location="cpu")

        if self._movie_id_to_idx is None:
            mp = self.feature_dir / "movie_id_to_idx.json"
            if mp.exists():
                with open(mp) as f:
                    self._movie_id_to_idx = {int(k): int(v) for k, v in json.load(f).items()}

    def get_movie_embedding(self, movie_idx: int) -> torch.Tensor:
        """Return the fused (text+image) embedding for a movie index. Shape: (512,)"""
        self._load_if_needed()
        return self._fused_emb[movie_idx]

    def get_movie_embeddings_batch(self, movie_indices: torch.Tensor) -> torch.Tensor:
        """Return fused embeddings for a batch of movie indices. Shape: (B, 512)"""
        self._load_if_needed()
        return self._fused_emb[movie_indices]

    def get_user_features(self, user_idx: int) -> torch.Tensor:
        """Return demographic feature vector for a user index."""
        self._load_if_needed()
        return self._user_feat[user_idx]

    def get_user_features_batch(self, user_indices: torch.Tensor) -> torch.Tensor:
        """Return demographic features for a batch of user indices. Shape: (B, n_demo)"""
        self._load_if_needed()
        return self._user_feat[user_indices]

    @property
    def user_feature_dim(self) -> int:
        self._load_if_needed()
        return self._user_feat.shape[1] if self._user_feat is not None else 23

    @property
    def movie_embed_dim(self) -> int:
        return 512

    def summary(self) -> Dict:
        self._load_if_needed()
        return {
            "text_emb_shape":   tuple(self._text_emb.shape)  if self._text_emb  is not None else None,
            "image_emb_shape":  tuple(self._image_emb.shape) if self._image_emb is not None else None,
            "fused_emb_shape":  tuple(self._fused_emb.shape) if self._fused_emb is not None else None,
            "user_feat_shape":  tuple(self._user_feat.shape) if self._user_feat  is not None else None,
        }


