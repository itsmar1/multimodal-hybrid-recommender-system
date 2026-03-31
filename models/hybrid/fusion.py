"""
Hybrid Recommender System — fuses Collaborative Filtering and
Content-Based Filtering into a single model.

Two fusion strategies are implemented side-by-side:

    1. WeightedFusion  — simple linear interpolation
                         score = α · CF_score + (1-α) · CBF_score
                         No trainable parameters (except α if learned).
                         Fast. Good baseline. Interpretable.

    2. LearnedFusion   — small MLP that takes as input:
                         [CF_score, CBF_score, CF_user_emb, CF_item_emb,
                          CBF_user_vec, CBF_movie_vec]
                         and outputs a single calibrated score.
                         Learns when to trust CF vs CBF per interaction.
                         Handles cold-start automatically: if CF score is
                         near the global mean (cold user), the MLP learns
                         to up-weight the CBF signal.

"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# 1. Weighted Fusion  (no training required)
# ══════════════════════════════════════════════════════════════════════════════

class WeightedFusion:
    """
    Linear interpolation between CF and CBF scores.

        score(u, i) = α · cf_score(u, i) + (1 − α) · cbf_score(u, i)

    CF scores are ratings in [1, 5].
    CBF scores are cosine similarities in [−1, 1], rescaled to [1, 5].

    α can be:
        - Fixed (e.g. 0.5 = equal weight)
        - Tuned on the validation set by grid search (see tune_alpha())
        - Set to 1.0 for pure CF or 0.0 for pure CBF (useful for ablations)

    This is the "simple" hybrid and the right comparison baseline — if the
    LearnedFusion doesn't beat it by a meaningful margin, the extra complexity
    isn't justified.
    """

    CBF_SCORE_MIN = -1.0
    CBF_SCORE_MAX =  1.0
    CF_SCORE_MIN  =  1.0
    CF_SCORE_MAX  =  5.0

    def __init__(self, alpha: float = 0.5):
        assert 0.0 <= alpha <= 1.0, "alpha must be in [0, 1]"
        self.alpha = alpha

    @staticmethod
    def _rescale_cbf(cbf_scores: np.ndarray) -> np.ndarray:
        """
        Rescale CBF cosine similarities [−1, 1] → [1, 5] to match
        the CF rating scale before blending.
        """
        return 1.0 + 4.0 * (cbf_scores - WeightedFusion.CBF_SCORE_MIN) / (
            WeightedFusion.CBF_SCORE_MAX - WeightedFusion.CBF_SCORE_MIN
        )

    def predict(
        self,
        cf_scores:  np.ndarray,   # (N,) raw CF predictions in [1, 5]
        cbf_scores: np.ndarray,   # (N,) CBF cosine similarities in [-1, 1]
    ) -> np.ndarray:              # (N,) blended scores in [1, 5]
        cbf_rescaled = self._rescale_cbf(cbf_scores)
        blended      = self.alpha * cf_scores + (1.0 - self.alpha) * cbf_rescaled
        return np.clip(blended, 1.0, 5.0)

    def recommend(
        self,
        user_idx:    int,
        cf_model,                 # ALSMatrixFactorization or SGDMatrixFactorization
        cbf_movie_vecs: np.ndarray,   # (n_movies, D) pre-encoded movie vectors
        cbf_user_vec:   np.ndarray,   # (D,) pre-encoded user vector
        k:           int   = 10,
        seen_items:  Optional[set] = None,
    ) -> List[Tuple[int, float]]:
        """Return top-k (movie_idx, blended_score) for a user."""
        n_movies = cbf_movie_vecs.shape[0]

        # CF scores for all movies
        if hasattr(cf_model, 'P'):                   # ALS model
            cf_scores = np.clip(
                cf_model.P[user_idx] @ cf_model.Q.T,
                1.0, 5.0
            )
        else:                                         # SGD PyTorch model
            device = next(cf_model.parameters()).device
            with torch.no_grad():
                u = torch.tensor([user_idx], device=device).expand(n_movies)
                i = torch.arange(n_movies, device=device)
                cf_scores = cf_model(u, i).cpu().numpy()
                cf_scores = np.clip(cf_scores, 1.0, 5.0)

        # CBF cosine similarities for all movies
        cbf_scores = cbf_movie_vecs @ cbf_user_vec   # (n_movies,)

        blended = self.predict(cf_scores, cbf_scores)

        if seen_items:
            blended[list(seen_items)] = -np.inf

        top_k = np.argpartition(blended, -k)[-k:]
        top_k = top_k[np.argsort(blended[top_k])[::-1]]
        return [(int(i), float(blended[i])) for i in top_k]

    def tune_alpha(
        self,
        val_cf_scores:  np.ndarray,   # (N,) CF predictions on val set
        val_cbf_scores: np.ndarray,   # (N,) CBF scores on val set
        val_targets:    np.ndarray,   # (N,) ground-truth ratings
        n_steps:        int = 21,
    ) -> float:
        """
        Grid search over α ∈ [0, 1] to minimise RMSE on the validation set.
        Updates self.alpha to the best value found and returns it.
        """
        best_alpha = self.alpha
        best_rmse  = float("inf")

        for alpha in np.linspace(0.0, 1.0, n_steps):
            self.alpha   = alpha
            preds        = self.predict(val_cf_scores, val_cbf_scores)
            rmse         = float(np.sqrt(np.mean((preds - val_targets) ** 2)))
            if rmse < best_rmse:
                best_rmse  = rmse
                best_alpha = alpha

        self.alpha = best_alpha
        logger.info(f"[WeightedFusion] Best α={best_alpha:.2f} → val_rmse={best_rmse:.4f}")
        return best_alpha


# ══════════════════════════════════════════════════════════════════════════════
# 2. Learned Fusion  (trainable MLP)
# ══════════════════════════════════════════════════════════════════════════════

class LearnedFusion(nn.Module):
    """
    Learned hybrid fusion via a small MLP.

    Input features (per (user, item) pair):
        ┌─ Scalar scores ──────────────────────────────────────────┐
        │  cf_score     (1,)  — raw CF predicted rating            │
        │  cbf_score    (1,)  — CBF cosine similarity              │
        │  score_delta  (1,)  — |cf_score − cbf_score| (conflict)  │
        ├─ CF embeddings ──────────────────────────────────────────┤
        │  cf_user_emb  (F,)  — ALS/SGD user latent vector         │
        │  cf_item_emb  (F,)  — ALS/SGD item latent vector         │
        │  cf_interaction (F,) — element-wise product u⊙i           │
        ├─ CBF embeddings ─────────────────────────────────────────┤
        │  cbf_user_vec (D,)  — Two-Tower user projection          │
        │  cbf_movie_vec(D,)  — Two-Tower movie projection         │
        └──────────────────────────────────────────────────────────┘

    Total input dim = 3 + 3·cf_dim + 2·cbf_dim

    Why include embeddings and not just scores?
        Scores compress the CF/CBF signals to scalars, losing information.
        The fusion MLP can discover that, e.g., a user whose CF embedding
        points toward a genre cluster should trust CBF more in that region.
        This is the key insight of "neural hybrid" systems.

    Training:
        MSE loss on held-out ratings from the training split.
        CF and CBF models are FROZEN — only the fusion MLP trains.
        This is a "stacking" approach: the fusion layer is a meta-learner
        trained on the predictions of the base models.
    """

    def __init__(
        self,
        cf_dim:        int,           # CF latent factor dimension (n_factors)
        cbf_dim:       int,           # CBF tower output dimension (output_dim)
        hidden_dims:   List[int] = [64, 32],
        dropout:       float     = 0.2,
    ):
        super().__init__()

        # Input: 3 scalars + 3*cf_dim (user, item, interaction) + 2*cbf_dim
        input_dim = 3 + 3 * cf_dim + 2 * cbf_dim

        layers = []
        dims   = [input_dim] + hidden_dims + [1]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.LayerNorm(dims[i + 1]))
                layers.append(nn.ReLU(inplace=True))
                layers.append(nn.Dropout(p=dropout))

        self.net = nn.Sequential(*layers)

        # Learn the initial alpha as a scalar gate (warm-start)
        self.alpha_gate = nn.Parameter(torch.tensor([0.5]))

        self._init_weights()

    def _init_weights(self) -> None:
        """
        Initialise weights so the fusion MLP starts near a 50/50 blend.
        This makes early training stable — the network doesn't need to
        discover a good starting point from random init.
        """
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        cf_scores:   torch.Tensor,   # (B,) in [1, 5]
        cbf_scores:  torch.Tensor,   # (B,) cosine sim in [-1, 1]
        cf_user_emb: torch.Tensor,   # (B, cf_dim)
        cf_item_emb: torch.Tensor,   # (B, cf_dim)
        cbf_user_vec: torch.Tensor,  # (B, cbf_dim)
        cbf_movie_vec: torch.Tensor, # (B, cbf_dim)
    ) -> torch.Tensor:               # (B,) predicted ratings in [1, 5]

        # Normalise CF score to [0, 1] for stable MLP input
        cf_norm  = (cf_scores  - 1.0) / 4.0
        cbf_norm = (cbf_scores + 1.0) / 2.0
        delta    = (cf_norm - cbf_norm).abs()

        # CF interaction vector (captures collaborative signal beyond score)
        cf_inter = cf_user_emb * cf_item_emb   # (B, cf_dim)

        # Concatenate all features
        x = torch.cat([
            cf_norm.unsqueeze(-1),
            cbf_norm.unsqueeze(-1),
            delta.unsqueeze(-1),
            cf_user_emb,
            cf_item_emb,
            cf_inter,
            cbf_user_vec,
            cbf_movie_vec,
        ], dim=-1)   # (B, 3 + 3*cf_dim + 2*cbf_dim)

        raw = self.net(x).squeeze(-1)   # (B,)

        # Map output to [1, 5] via soft rescaling
        score = 1.0 + 4.0 * torch.sigmoid(raw)
        return score

    def predict_numpy(
        self,
        cf_scores:    np.ndarray,
        cbf_scores:   np.ndarray,
        cf_user_embs: np.ndarray,
        cf_item_embs: np.ndarray,
        cbf_user_vecs: np.ndarray,
        cbf_movie_vecs: np.ndarray,
        device:       torch.device = torch.device("cpu"),
    ) -> np.ndarray:
        """Convenience wrapper for numpy inputs. Returns numpy output."""
        self.eval()
        with torch.no_grad():
            def t(x): return torch.tensor(x, dtype=torch.float32, device=device)
            preds = self.forward(
                t(cf_scores), t(cbf_scores),
                t(cf_user_embs), t(cf_item_embs),
                t(cbf_user_vecs), t(cbf_movie_vecs),
            )
        return preds.cpu().numpy()

    def recommend(
        self,
        user_idx:       int,
        cf_model,
        cbf_movie_vecs: np.ndarray,     # (n_movies, cbf_dim)
        cbf_user_vec:   np.ndarray,     # (cbf_dim,)
        k:              int   = 10,
        seen_items:     Optional[set] = None,
        batch_size:     int   = 1024,
        device:         torch.device = torch.device("cpu"),
    ) -> List[Tuple[int, float]]:
        """
        Score all movies for a user and return top-K.

        Processes movies in batches to avoid OOM on large catalogues.
        """
        n_movies = cbf_movie_vecs.shape[0]
        cf_dim   = cf_model.P.shape[1] if hasattr(cf_model, 'P') else cf_model.P.weight.shape[1]

        self.eval()
        all_scores = np.zeros(n_movies, dtype=np.float32)

        for start in range(0, n_movies, batch_size):
            end       = min(start + batch_size, n_movies)
            batch_idx = np.arange(start, end)

            # CF scores and embeddings
            if hasattr(cf_model, 'P'):   # ALS
                cf_u = np.tile(cf_model.P[user_idx], (len(batch_idx), 1))  # (B, F)
                cf_i = cf_model.Q[batch_idx]                                 # (B, F)
                cf_s = np.clip(np.sum(cf_u * cf_i, axis=1), 1.0, 5.0)
            else:                         # SGD
                with torch.no_grad():
                    u    = torch.tensor([user_idx], device=device).expand(len(batch_idx))
                    i    = torch.tensor(batch_idx, device=device)
                    cf_s = cf_model(u, i).cpu().numpy()
                    cf_s = np.clip(cf_s, 1.0, 5.0)
                    cf_u = cf_model.P(torch.tensor([user_idx], device=device)
                           ).expand(len(batch_idx), -1).cpu().numpy()
                    cf_i = cf_model.Q(torch.tensor(batch_idx, device=device)).cpu().numpy()

            # CBF scores and vectors
            cbf_m = cbf_movie_vecs[batch_idx]         # (B, D)
            cbf_u = np.tile(cbf_user_vec, (len(batch_idx), 1))  # (B, D)
            cbf_s = cbf_m @ cbf_user_vec               # (B,)

            batch_scores = self.predict_numpy(
                cf_s, cbf_s, cf_u, cf_i, cbf_u, cbf_m, device=device
            )
            all_scores[start:end] = batch_scores

        if seen_items:
            all_scores[list(seen_items)] = -np.inf

        top_k = np.argpartition(all_scores, -k)[-k:]
        top_k = top_k[np.argsort(all_scores[top_k])[::-1]]
        return [(int(i), float(all_scores[i])) for i in top_k]

    # ── Serialisation ──────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)
        logger.info(f"[LearnedFusion] Saved → {path}")

    def load(self, path: Path) -> "LearnedFusion":
        self.load_state_dict(torch.load(path, map_location="cpu"))
        logger.info(f"[LearnedFusion] Loaded ← {path}")
        return self


# ══════════════════════════════════════════════════════════════════════════════
# 3. HybridRecommender  — unified inference interface
# ══════════════════════════════════════════════════════════════════════════════

class HybridRecommender:
    """
    Unified wrapper that holds both base models and both fusion strategies.
    Exposes a single recommend() interface switchable by fusion_mode.

    Usage:
        rec = HybridRecommender(cf_model, cbf_model, feature_store)
        rec.load_fusion_weights(path)

        # Switch between modes at runtime:
        recs = rec.recommend(user_idx=42, k=10, mode="learned")
        recs = rec.recommend(user_idx=42, k=10, mode="weighted")
        recs = rec.recommend(user_idx=42, k=10, mode="cf_only")
        recs = rec.recommend(user_idx=42, k=10, mode="cbf_only")
    """

    MODES = ("cf_only", "cbf_only", "weighted", "learned")

    def __init__(
        self,
        cf_model,
        cbf_model,
        feature_store,
        alpha:      float = 0.5,
        cf_dim:     int   = 50,
        cbf_dim:    int   = 64,
        hidden_dims: List[int] = [64, 32],
        dropout:    float = 0.2,
        device:     str   = "auto",
    ):
        self.cf_model      = cf_model
        self.cbf_model     = cbf_model
        self.feature_store = feature_store

        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto" else torch.device(device)
        )

        self.weighted = WeightedFusion(alpha=alpha)
        self.learned  = LearnedFusion(
            cf_dim      = cf_dim,
            cbf_dim     = cbf_dim,
            hidden_dims = hidden_dims,
            dropout     = dropout,
        ).to(self.device)

        # Pre-encoded movie matrix cache (set once at inference time)
        self._cbf_movie_vecs: Optional[np.ndarray] = None

    def _get_cbf_movie_vecs(self) -> np.ndarray:
        """Lazy-encode all movies via the CBF model. Cached after first call."""
        if self._cbf_movie_vecs is not None:
            return self._cbf_movie_vecs

        logger.info("[HybridRecommender] Pre-encoding all movies (CBF) …")
        fused_emb = self.feature_store._fused_emb
        if fused_emb is None:
            self.feature_store._load_if_needed()
            fused_emb = self.feature_store._fused_emb

        movie_vecs = self.cbf_model.encode_all_movies(
            fused_emb.to(self.device)
        ).cpu().numpy()
        self._cbf_movie_vecs = movie_vecs
        return self._cbf_movie_vecs

    def _get_cbf_user_vec(self, user_idx: int) -> np.ndarray:
        user_feats = self.feature_store.get_user_features(user_idx)
        vec = self.cbf_model.encode_user(user_idx, user_feats, self.device)
        return vec.numpy()

    def recommend(
        self,
        user_idx:   int,
        k:          int   = 10,
        mode:       str   = "learned",
        seen_items: Optional[set] = None,
    ) -> List[Tuple[int, float]]:
        """
        Recommend top-K movies for a user.

        Args:
            user_idx:   0-based user index
            k:          number of recommendations
            mode:       one of "cf_only" | "cbf_only" | "weighted" | "learned"
            seen_items: set of movie indices to exclude

        Returns:
            List of (movie_idx, score) sorted by descending relevance
        """
        assert mode in self.MODES, f"mode must be one of {self.MODES}"

        cbf_movie_vecs = self._get_cbf_movie_vecs()
        cbf_user_vec   = self._get_cbf_user_vec(user_idx)

        if mode == "cf_only":
            return self.cf_model.recommend(user_idx, k, seen_items)

        if mode == "cbf_only":
            scores = cbf_movie_vecs @ cbf_user_vec
            if seen_items:
                scores = scores.copy()
                scores[list(seen_items)] = -np.inf
            top_k = np.argpartition(scores, -k)[-k:]
            top_k = top_k[np.argsort(scores[top_k])[::-1]]
            return [(int(i), float(scores[i])) for i in top_k]

        if mode == "weighted":
            return self.weighted.recommend(
                user_idx, self.cf_model, cbf_movie_vecs, cbf_user_vec,
                k=k, seen_items=seen_items,
            )

        # mode == "learned"
        return self.learned.recommend(
            user_idx, self.cf_model, cbf_movie_vecs, cbf_user_vec,
            k=k, seen_items=seen_items, device=self.device,
        )

    def load_fusion_weights(self, path: Path) -> "HybridRecommender":
        self.learned.load(path)
        return self