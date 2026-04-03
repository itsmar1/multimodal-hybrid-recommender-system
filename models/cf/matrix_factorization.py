import time
from pathlib import Path
from typing import Optional, List, Tuple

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
            score = float(np.clip(score, 1.0, 5.0))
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


class ALSMatrixFactorization:
    """
    Alternating Least Squares (ALS) Matrix Factorization.
    """
    def __init__(
            self,
            n_users: int,
            n_items: int,
            n_factors: int = 50,
            reg: float = 0.1,
            n_iters: int = 20,
            init_std: float = 0.01,
            seed: int = 42
    ):
        self.n_users = n_users
        self.n_items = n_items
        self.n_factors = n_factors
        self.reg = reg
        self.n_iters = n_iters

        rng = np.random.default_rng(seed)
        # User and item factor matrices: shape (n_entities, n_factors)
        self.P = rng.normal(0, init_std, (n_users, n_factors)).astype(np.float32)
        self.Q = rng.normal(0, init_std, (n_items, n_factors)).astype(np.float32)


    # ── Core ALS update ────────────────────────────────────────────────────

    @staticmethod
    def _als_step(
            fixed: np.ndarray,  # (n_fixed, F)  — the factor matrix held fixed
            ratings_matrix,  # sparse (n_solve, n_fixed)
            reg: float,
    ) -> np.ndarray:  # (n_solve, F)
        """
        Solve for one factor matrix given the other (closed-form ridge regression).
        Works for both the user-step (ratings rows = users) and
        item-step (ratings columns = items, so pass ratings.T).
        """
        n_factors = fixed.shape[1]
        λI = reg * np.eye(n_factors, dtype=np.float32)
        solved = np.zeros((ratings_matrix.shape[0], n_factors), dtype=np.float32)

        # Iterate over each entity (user or item)
        for idx in range(ratings_matrix.shape[0]):
            row = ratings_matrix[idx]  # sparse row: rated items / users
            r = np.array(row.data, dtype=np.float32)  # non-zero ratings
            cols = np.array(row.indices, dtype=np.int32)  # indices

            if len(r) == 0:
                continue  # cold-start entity — keep random init

            F_sub = fixed[cols]  # (n_rated, F)
            A = F_sub.T @ F_sub + λI  # (F, F)  normal-equation LHS
            b = F_sub.T @ r  # (F,)    normal-equation RHS
            solved[idx] = np.linalg.solve(A, b)  # (F,)

        return solved

    def fit(self, train_matrix, val_matrix=None, verbose: bool = True) -> "ALSMatrixFactorization":
        """
        Run ALS for self.n_iters iterations on the sparse rating matrix.
        If val_matrix is provided, saves the best checkpoint by val RMSE
        and restores it at the end (early stopping via best-model tracking).

        Args:
            train_matrix: scipy.sparse.csr_matrix  (n_users × n_items)
            val_matrix:   optional sparse matrix for val RMSE and early stopping
        """
        import scipy.sparse as sp

        R = train_matrix.tocsr()
        R_T = R.T.tocsr()

        best_val_rmse = float("inf")
        best_P = self.P.copy()
        best_Q = self.Q.copy()
        best_iter = 0

        logger.info(f"[ALS-MF] Starting ALS | factors={self.n_factors} | λ={self.reg} | iters={self.n_iters}")

        for it in range(1, self.n_iters + 1):
            t0 = time.time()

            self.P = self._als_step(self.Q, R, self.reg)
            self.Q = self._als_step(self.P, R_T, self.reg)

            elapsed = time.time() - t0

            train_rmse = self._rmse(R)
            val_str = ""

            if val_matrix is not None:
                val_rmse = self._rmse(val_matrix.tocsr())
                val_str = f" | val_rmse={val_rmse:.4f}"

                # Track best checkpoint by val RMSE
                if val_rmse < best_val_rmse:
                    best_val_rmse = val_rmse
                    best_P = self.P.copy()
                    best_Q = self.Q.copy()
                    best_iter = it

            if verbose:
                logger.info(
                    f"[ALS-MF] iter={it:02d}/{self.n_iters} | "
                    f"train_rmse={train_rmse:.4f}{val_str} | "
                    f"elapsed={elapsed:.1f}s"
                )

        # Restore best weights when val_matrix was provided
        if val_matrix is not None and best_iter > 0:
            self.P = best_P
            self.Q = best_Q
            logger.info(f"[ALS-MF] Restored best checkpoint from iter {best_iter} | val_rmse={best_val_rmse:.4f}")

        return self


    # def fit(self, train_matrix, val_matrix=None, verbose: bool = True) -> "ALSMatrixFactorization":
    #     """
    #     Run ALS for self.n_iters iterations on the sparse rating matrix.
    #
    #     Args:
    #         train_matrix: scipy.sparse.csr_matrix  (n_users × n_items)
    #         val_matrix:   optional sparse matrix for RMSE reporting
    #     """
    #     import scipy.sparse as sp
    #
    #     # Ensure CSR for efficient row slicing
    #     R = train_matrix.tocsr()
    #     R_T = R.T.tocsr()  # CSR of transposed → efficient item-row access
    #
    #     logger.info(f"[ALS-MF] Starting ALS | factors={self.n_factors} | λ={self.reg} | iters={self.n_iters}")
    #
    #     for it in range(1, self.n_iters + 1):
    #         t0 = time.time()
    #
    #         # ── User step: fix Q, solve for P ─────────────────────────────
    #         self.P = self._als_step(self.Q, R, self.reg)
    #
    #         # ── Item step: fix P, solve for Q ─────────────────────────────
    #         self.Q = self._als_step(self.P, R_T, self.reg)
    #
    #         elapsed = time.time() - t0
    #
    #         if verbose:
    #             train_rmse = self._rmse(R)
    #             val_str = ""
    #             if val_matrix is not None:
    #                 val_rmse = self._rmse(val_matrix.tocsr())
    #                 val_str = f" | val_rmse={val_rmse:.4f}"
    #             logger.info(
    #                 f"[ALS-MF] iter={it:02d}/{self.n_iters} | "
    #                 f"train_rmse={train_rmse:.4f}{val_str} | "
    #                 f"elapsed={elapsed:.1f}s"
    #             )
    #
    #     return self
    #

    def _rmse(self, rating_matrix) -> float:
        """Compute RMSE only on observed ratings (non-zero entries)."""
        rows, cols = rating_matrix.nonzero()
        preds = np.clip(
            np.sum(self.P[rows] * self.Q[cols], axis=1),
            1.0, 5.0
        )
        targets = np.array(rating_matrix[rows, cols]).flatten()
        return float(np.sqrt(np.mean((preds - targets) ** 2)))

    # ── Inference helpers ──────────────────────────────────────────────────

    def predict(self, user_idx: int, item_idx: int, clip: bool = True) -> float:
        """Predict rating for a single (user, item) pair."""
        score = float(self.P[user_idx] @ self.Q[item_idx])
        if clip:
            score = float(np.clip(score, 1.0, 5.0))
        return score

    def predict_batch(
            self,
            user_indices: np.ndarray,
            item_indices: np.ndarray,
            clip: bool = True,
    ) -> np.ndarray:
        """Vectorised batch prediction."""
        scores = np.sum(self.P[user_indices] * self.Q[item_indices], axis=1)
        if clip:
            scores = np.clip(scores, 1.0, 5.0)
        return scores.astype(np.float32)

    def recommend(
            self,
            user_idx: int,
            k: int,
            seen_items: Optional[set] = None,
    ) -> List[Tuple[int, float]]:
        """Return top-k (item_idx, score) for a given user."""
        scores = self.P[user_idx] @ self.Q.T  # (n_items,)
        scores = np.clip(scores, 1.0, 5.0)

        if seen_items:
            scores[list(seen_items)] = -np.inf

        top_k = np.argpartition(scores, -k)[-k:]
        top_k = top_k[np.argsort(scores[top_k])[::-1]]
        return [(int(i), float(scores[i])) for i in top_k]

    def get_user_embedding(self, user_idx: int) -> np.ndarray:
        """Return the learned user latent vector. Used by the Hybrid model."""
        return self.P[user_idx].copy()

    def get_item_embedding(self, item_idx: int) -> np.ndarray:
        """Return the learned item latent vector. Used by the Hybrid model."""
        return self.Q[item_idx].copy()

    # ── Serialisation ──────────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, P=self.P, Q=self.Q, n_factors=self.n_factors, reg=self.reg)
        logger.info(f"[ALS-MF] Saved model → {path}")

    @classmethod
    def load(cls, path: Path) -> "ALSMatrixFactorization":
        data = np.load(path)
        n_users, n_factors = data["P"].shape
        n_items = data["Q"].shape[0]
        model = cls(n_users=n_users, n_items=n_items, n_factors=int(n_factors), reg=float(data["reg"]))
        model.P = data["P"]
        model.Q = data["Q"]
        logger.info(f"[ALS-MF] Loaded model ← {path}")
        return model



