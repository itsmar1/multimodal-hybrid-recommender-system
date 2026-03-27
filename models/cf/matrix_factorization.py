from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

import logging
logger = logging.getLogger(__name__)



class SGDMatrixFactorization(nn.Module):
    """
    Biased Matrix Factorization trained with SGD.

    Prediction formula:
        r̂(u, i) = μ + b_u + b_i + P[u] · Q[i]

    where:
        μ    = global mean rating (fixed, not learned)
        b_u  = user bias   (learned)
        b_i  = item bias   (learned)
        P[u] = user latent factor vector  (n_factors,)
        Q[i] = item latent factor vector  (n_factors,)

    Loss:
        L = Σ (r_ui - r̂_ui)² + λ (‖P[u]‖² + ‖Q[i]‖²)
    """
    def __init__(
            self,
            n_users: int,
            n_items: int,
            n_factors: int = 50,
            global_mean: float = 0.0,
            init_std: float = 0.01
    ):
        super().__init__()
        self.n_factors = n_factors
        self.global_mean = global_mean

        # Latent factor matrices
        self.P = nn.Embedding(n_users, n_factors)   # user factors
        self.Q = nn.Embedding(n_items, n_factors)   # item factors

        # Bias terms
        self.user_bias = nn.Embedding(n_users, 1)
        self.item_bias = nn.Embedding(n_items, 1)

        # Initialise with small random values
        nn.init.normal_(self.P.weight, std=init_std)
        nn.init.normal_(self.Q.weight, std=init_std)
        nn.init.zeros_(self.user_bias.weight).squeeze(-1)
        nn.init.zeros_(self.item_bias.weight).squeeze(-1)


    def forward(self, user_idx: torch.Tensor, item_idx: torch.Tensor):
        """Compute predicted ratings for a batch of (user, item) pairs."""
        p = self.P(user_idx)                        # (B, F)
        q = self.Q(item_idx)                        # (B, F)
        b_u = self.user_bias(user_idx).squeeze(-1)  # (B,)
        b_i = self.item_bias(item_idx).squeeze(-1)  # (B,)

        dot = (p * q).sum(dim=-1)       # (B,)
        return self.global_mean + b_u + b_i + dot


    # ── Inference helpers ──────────────────────────────────────────────────
    @torch.no_grad()
    def predict(self, user_idx: int, item_idx: int, clip: bool = True) -> float:
        """Predict a single (user, item) rating."""
        device = next(self.parameters()).device
        u = torch.tensor([user_idx], device=device)
        i = torch.tensor([item_idx], device=device)
        score = self.forward(u, i).item()
        if clip:
            score = float(np.clip(score, 1.0, 1.5))
        return score


    @torch.no_grad()
    def recommend(self, user_idx: int, k: int, seen_items: Optional[set] = None):
        """
        Return top-k (item_idx, predicted_score) for a user.
        Optionally excludes items the user has already rated.
        """
        device = next(self.parameters()).device
        n_items = self.Q.weight.shape[0]
        u = torch.tensor([user_idx], device=device).expand(n_items)
        items = torch.arange(n_items, device=device)

        scores = self.forward(u, items).cpu().numpy()

        if seen_items:
            scores[list(seen_items)] = -np.inf

        top_k = np.argpartition(scores, -k)[-k:]
        top_k = top_k[np.argsort(scores[top_k])[::-1]]
        return [(int(i), float(scores[i])) for i in top_k]



    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)
        logger.info(f"[SGD-MF] Saved model → {path}")

    def load(self, path: Path) -> "SGDMatrixFactorization":
        self.load_state_dict(torch.load(path, map_location="cpu"))
        logger.info(f"[SGD-MF] Loaded model ← {path}")
        return self


