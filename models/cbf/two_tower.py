
import logging
from pathlib import Path
from typing import List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


logger = logging.getLogger(__name__)



# Building block: MLP with BatchNorm + Dropou
class MLP(nn.Module):
    """
    Simple MLP: Linear → BN → ReLU → Dropout, stacked.
    Used as the shared backbone for both towers.
    """
    def __init__(
            self,
            input_dim: int,
            hidden_dims: List[int],
            output_dim: int,
            dropout: float = 0.2
    ):
        super().__init__()

        dims = [input_dim] + hidden_dims + [output_dim]
        layers = []

        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:    # no BN/ReLU/Dropout on final layer
                layers.append(nn.BatchNorm1d(dims[i+1]))
                layers.append(nn.ReLU(inplace=True))
                layers.append(nn.Dropout(p=dropout))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
    
    
    
# User Tower
class UserTower(nn.Module):
    """
    Encodes a user into a dense vector using:
        - A learned embedding for user ID  (captures collaborative signal)
        - A linear projection of demographic features (age, gender, occupation)

    Both are concatenated and passed through an MLP.

    Why combine ID embedding + demographics?
        The ID embedding learns user-specific preferences from interaction history.
        Demographics generalise to cold-start users who have few/no interactions.
        Together they give the tower both memorisation and generalisation.
    """
    def __init__(
            self,
            n_users: int,
            user_feat_dim: int,  # dimension of demographic feature vector
            embed_dim: int = 64,    # user-ID embedding size
            hidden_dims: List[int] = [256, 128],
            output_dim: int = 64,
            dropout: float = 0.02
    ):
        super().__init__()

        self.output_dim = output_dim

        # Learned user-ID embedding
        self.user_embedding = nn.Embedding(n_users, embed_dim)
        nn.init.normal_(self.user_embedding.weight, std=0.01)

        # Input to MLP = ID embedding + demographic features
        input_dim = embed_dim + user_feat_dim

        self.mlp = MLP(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            output_dim=output_dim,
            dropout=dropout,
        )

    def forward(
            self,
            user_idx: torch.Tensor,  # (B,) long
            user_feats: torch.Tensor,  # (B, user_feat_dim) float
    ) -> torch.Tensor:  # (B, output_dim) L2-normalised
        id_emb = self.user_embedding(user_idx)  # (B, embed_dim)
        combined = torch.cat([id_emb, user_feats], dim=-1)  # (B, embed_dim + feat_dim)
        out = self.mlp(combined)  # (B, output_dim)

        return F.normalize(out, dim=-1)  # L2 normalise



# Movie Tower
class MovieTower(nn.Module):
    def __init__(
            self,
            input_dim: int = 512,    # CLIP fused embedding dim
            hidden_dims: List[int] = [512, 128],
            output_dim: int = 64,
            dropout: float = 0.2
    ):
        super().__init__()


        self.mlp = MLP(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            output_dim=output_dim,
            dropout=dropout,
        )

    def forward(self, movie_emb: torch.Tensor) -> torch.Tensor:
        """

        :param movie_emb:   movie_emb: (B, 512) pre-computed fused CLIP embeddings
        :return:    (B, output_dim) L2-normalised movie vectors
        """
        out = self.mlp(movie_emb)
        return F.normalize(out, dim=-1)
    
    
# Two-Tower Model
class TwoTowerModel(nn.Module):
    """
    Complete Two-Tower recommendation model.

    Combines UserTower and MovieTower. The final score is the dot product
    (cosine similarity, since both outputs are L2-normalised) of the two
    tower outputs, scaled by a learnable temperature parameter.

    Training:
        Uses InfoNCE contrastive loss with in-batch negatives.
        For a batch of (user, positive_movie) pairs, negative movies are
        all other movies in the same batch — efficient and effective.

    Inference:
        pre-encode all movies → (n_movies, output_dim) matrix
        for each user: user_vec @ movie_matrix.T → top-K recommendation
    """

    def __init__(
        self,
        n_users:       int,
        user_feat_dim: int,
        clip_dim:      int   = 512,
        user_embed_dim: int  = 64,
        hidden_dims:   List[int] = [256, 128],
        output_dim:    int   = 64,
        dropout:       float = 0.2,
        temperature:   float = 0.07,
    ):
        super().__init__()

        self.output_dim = output_dim

        self.user_tower = UserTower(
            n_users       = n_users,
            user_feat_dim = user_feat_dim,
            embed_dim     = user_embed_dim,
            hidden_dims   = hidden_dims,
            output_dim    = output_dim,
            dropout       = dropout,
        )

        self.movie_tower = MovieTower(
            input_dim   = clip_dim,
            hidden_dims = hidden_dims,
            output_dim  = output_dim,
            dropout     = dropout,
        )

        # Learnable temperature for InfoNCE — initialised to config value
        # log(1/τ) parameterisation for numerical stability (from CLIP paper)
        self.log_temp = nn.Parameter(torch.tensor([temperature]).log().neg())

    @property
    def temperature(self) -> float:
        return float(self.log_temp.neg().exp())

    # ── Forward ────────────────────────────────────────────────────────

    def forward(
        self,
        user_idx:   torch.Tensor,   # (B,)
        user_feats: torch.Tensor,   # (B, user_feat_dim)
        movie_emb:  torch.Tensor,   # (B, 512) fused CLIP embeddings
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns (user_vecs, movie_vecs) — both L2-normalised, shape (B, output_dim).
        The caller computes the loss from these.
        """
        user_vecs  = self.user_tower(user_idx, user_feats)   # (B, D)
        movie_vecs = self.movie_tower(movie_emb)              # (B, D)
        return user_vecs, movie_vecs

    # ── Loss ───────────────────────────────────────────────────────────

    def infonce_loss(
        self,
        user_vecs:  torch.Tensor,   # (B, D) L2-normalised
        movie_vecs: torch.Tensor,   # (B, D) L2-normalised
    ) -> torch.Tensor:
        """
        InfoNCE (in-batch contrastive) loss.

        Intuition:
            For each user i in the batch, the positive movie is movie_vecs[i].
            All other movies in the batch are treated as negatives.
            The loss pushes user_vecs[i] · movie_vecs[i] → 1.0
            and user_vecs[i] · movie_vecs[j≠i] → 0.0.

        Similarity matrix S[i,j] = user_vecs[i] · movie_vecs[j] / τ
        Loss = CrossEntropy(S, diagonal targets)
            = mean over rows of -log(exp(S[i,i]) / Σ_j exp(S[i,j]))

        This is equivalent to treating each row as a B-class classification
        problem where class i is the correct answer.
        """
        τ = self.log_temp.neg().exp().clamp(min=0.01, max=10.0)

        # (B, B) cosine similarity matrix
        sim = torch.matmul(user_vecs, movie_vecs.T) / τ

        # Targets: each user's positive is on the diagonal
        targets = torch.arange(sim.shape[0], device=sim.device)

        # Symmetric loss: both user-side and movie-side
        loss_u = F.cross_entropy(sim,   targets)
        loss_m = F.cross_entropy(sim.T, targets)
        return (loss_u + loss_m) / 2.0

    # ── Inference ──────────────────────────────────────────────────────

    @torch.no_grad()
    def encode_all_movies(
        self,
        all_movie_embs: torch.Tensor,   # (n_movies, 512)
        batch_size: int = 512,
    ) -> torch.Tensor:                  # (n_movies, output_dim)
        """
        Pre-encode all movies for fast recommendation-time lookup.
        Call this once after training, cache the result.
        """
        self.eval()
        self.movie_tower.eval()

        all_vecs = []
        for i in range(0, len(all_movie_embs), batch_size):
            batch = all_movie_embs[i : i + batch_size]
            vecs  = self.movie_tower(batch)
            all_vecs.append(vecs.cpu())

        return torch.cat(all_vecs, dim=0)   # (n_movies, D)

    @torch.no_grad()
    def encode_user(
        self,
        user_idx:   int,
        user_feats: torch.Tensor,    # (user_feat_dim,)
        device:     torch.device = torch.device("cpu"),
    ) -> torch.Tensor:               # (output_dim,)
        """Encode a single user. Used at inference time."""
        self.eval()
        u = torch.tensor([user_idx], device=device)
        f = user_feats.unsqueeze(0).to(device)
        return self.user_tower(u, f).squeeze(0).cpu()

    @torch.no_grad()
    def recommend(
        self,
        user_idx:     int,
        user_feats:   torch.Tensor,       # (user_feat_dim,)
        movie_vecs:   torch.Tensor,       # (n_movies, output_dim) — pre-encoded
        k:            int          = 10,
        seen_items:   Optional[set] = None,
        device:       torch.device = torch.device("cpu"),
    ) -> List[Tuple[int, float]]:
        """
        Recommend top-K movies for a user.

        Args:
            user_idx:   user index
            user_feats: demographic feature vector
            movie_vecs: pre-encoded movie matrix from encode_all_movies()
            k:          number of recommendations
            seen_items: set of movie indices to exclude (already rated)

        Returns:
            List of (movie_idx, score) sorted by descending score
        """
        import numpy as np

        user_vec = self.encode_user(user_idx, user_feats, device)
        scores   = (movie_vecs @ user_vec).numpy()   # (n_movies,) cosine sim

        if seen_items:
            scores[list(seen_items)] = -np.inf

        top_k = np.argpartition(scores, -k)[-k:]
        top_k = top_k[np.argsort(scores[top_k])[::-1]]
        return [(int(i), float(scores[i])) for i in top_k]

    # ── Serialisation ──────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": self.state_dict(),
            "config": {
                "output_dim": self.output_dim,
                "temperature": self.temperature,
            }
        }, path)
        logger.info(f"[TwoTower] Saved → {path}")

    @classmethod
    def load(cls, path: Path, **init_kwargs) -> "TwoTowerModel":
        checkpoint = torch.load(path, map_location="cpu")
        model = cls(**init_kwargs)
        model.load_state_dict(checkpoint["state_dict"])
        logger.info(f"[TwoTower] Loaded ← {path}")
        return model

