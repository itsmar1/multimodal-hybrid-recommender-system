"""
services/training/train_content.py

Training script for Content-Based Filtering (Two-Tower model).

Pipeline:
    1. Build FeatureStore — precompute CLIP text + image embeddings (run once)
    2. Construct TwoTowerDataset — (user_idx, pos_movie_idx) pairs from train split
    3. Train TwoTowerModel with InfoNCE contrastive loss
    4. Evaluate with ranking metrics (NDCG@K, MAP@K, Precision@K)
    5. Save best checkpoint

"""


import argparse
import logging
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import CBF, EVAL, MODELS_DIR, RANDOM_SEED
from services.data.data_loader import prepare_data
from services.data.feature_store import FeatureStore
from services.evaluation.metrics import evaluate_ranking, build_test_user_items
from models.cbf.two_tower import TwoTowerModel

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt = "%H:%M:%S",
)
logger = logging.getLogger(__name__)

torch.manual_seed(RANDOM_SEED)


# ══════════════════════════════════════════════════════════════════════════════
# Dataset
# ══════════════════════════════════════════════════════════════════════════════

class TwoTowerDataset(Dataset):
    """
    Dataset for Two-Tower contrastive training.

    Each sample is a (user_idx, movie_idx) positive pair — an actual
    interaction from the training set. The InfoNCE loss handles negative
    sampling in-batch, so we only need to yield positives here.

    We weight samples by rating so that highly-rated interactions are
    sampled more often (higher_rating → higher probability of appearing
    in a batch).
    """

    def __init__(
        self,
        train_df,
        feature_store: FeatureStore,
        min_rating:    float = 3.5,
    ):
        # Only keep ratings >= min_rating as "positive" interactions
        pos = train_df[train_df["rating"] >= min_rating].copy()

        self.user_indices  = torch.tensor(pos["user_idx"].values,  dtype=torch.long)
        self.movie_indices = torch.tensor(pos["movie_idx"].values, dtype=torch.long)

        # Rating-proportional sampling weights
        ratings = pos["rating"].values.astype(np.float32)
        self.weights = torch.tensor(ratings / ratings.sum(), dtype=torch.float32)

        self.feature_store = feature_store

        logger.info(
            f"[TwoTowerDataset] {len(self)} positive pairs | "
            f"min_rating={min_rating}"
        )

    def __len__(self) -> int:
        return len(self.user_indices)

    def __getitem__(self, idx: int):
        user_idx  = self.user_indices[idx]
        movie_idx = self.movie_indices[idx]

        user_feats = self.feature_store.get_user_features(user_idx.item())
        movie_emb  = self.feature_store.get_movie_embedding(movie_idx.item())

        return user_idx, user_feats, movie_idx, movie_emb


# ══════════════════════════════════════════════════════════════════════════════
# Evaluation helper
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_cbf(
        model: TwoTowerModel,
        feature_store: FeatureStore,
        test_df,
        n_movies: int,
        k_values: List[int],
        device: torch.device,
        train_df=None,
        batch_size: int = 512,
) -> Dict[str, float]:
    """
    Evaluate Two-Tower model on ranking metrics.

    Steps:
        1. Pre-encode all movies → (n_movies, D) matrix on CPU
        2. For each test user, encode user → score all movies → recommend top-K
           (excluding movies already rated in training)
        3. Compare against ground truth (test_df)
    """
    model.eval()

    # Step 1: encode all movies
    logger.info("[Eval] Pre-encoding all movies …")
    all_movie_embs = feature_store._fused_emb
    if all_movie_embs is None:
        feature_store._load_if_needed()
        all_movie_embs = feature_store._fused_emb

    movie_vecs = model.encode_all_movies(all_movie_embs.to(device), batch_size=batch_size)
    movie_vecs = movie_vecs.cpu()  # (n_movies, D)

    # Step 2: build recommend function
    test_user_items = build_test_user_items(test_df, min_rating=3.5)
    logger.info(f"[Eval] Evaluating {len(test_user_items)} users with ≥1 relevant item")

    # Build seen-items lookup from training data (exclude from recommendations)
    seen_items_map = {}
    if train_df is not None:
        seen_items_map = (
            train_df.groupby("user_idx")["movie_idx"]
            .apply(set)
            .to_dict()
        )

    # Pre-encode all test users (batched for speed)
    test_user_ids = list(test_user_items.keys())
    user_vecs_map = {}

    with torch.no_grad():
        for i in range(0, len(test_user_ids), batch_size):
            batch_uids = test_user_ids[i: i + batch_size]
            u = torch.tensor(batch_uids, dtype=torch.long, device=device)
            f = feature_store.get_user_features_batch(u.cpu()).to(device)
            vecs = model.user_tower(u, f).cpu()  # (B, D)
            for uid, vec in zip(batch_uids, vecs):
                user_vecs_map[uid] = vec

    def recommend_fn(user_idx: int) -> List[int]:
        user_vec = user_vecs_map.get(user_idx)
        if user_vec is None:
            return []
        scores = (movie_vecs @ user_vec).numpy()

        # Mask out already-seen training items
        seen = seen_items_map.get(user_idx, set())
        if seen:
            scores[list(seen)] = -np.inf

        top_k = int(max(k_values))
        top = np.argpartition(scores, -top_k)[-top_k:]
        return list(top[np.argsort(scores[top])[::-1]])

    # Step 3: evaluate
    metrics = evaluate_ranking(
        recommend_fn=recommend_fn,
        test_user_items=test_user_items,
        k_values=k_values,
        verbose=True,
    )
    return metrics

# def evaluate_cbf(
#     model:          TwoTowerModel,
#     feature_store:  FeatureStore,
#     test_df,
#     n_movies:       int,
#     k_values:       List[int],
#     device:         torch.device,
#     batch_size:     int = 512,
# ) -> Dict[str, float]:
#     """
#     Evaluate Two-Tower model on ranking metrics.
#
#     Steps:
#         1. Pre-encode all movies → (n_movies, D) matrix on CPU
#         2. For each test user, encode user → score all movies → recommend top-K
#         3. Compare against ground truth (test_df)
#     """
#     model.eval()
#
#     # Step 1: encode all movies
#     logger.info("[Eval] Pre-encoding all movies …")
#     all_movie_embs = feature_store._fused_emb  # already on CPU, (n_movies, 512)
#     if all_movie_embs is None:
#         feature_store._load_if_needed()
#         all_movie_embs = feature_store._fused_emb
#
#     movie_vecs = model.encode_all_movies(all_movie_embs.to(device), batch_size=batch_size)
#     movie_vecs = movie_vecs.cpu()   # (n_movies, D)
#
#     # Step 2: build recommend function
#     test_user_items = build_test_user_items(test_df, min_rating=4.0)
#
#     # Pre-encode all test users (batched for speed)
#     test_user_ids = list(test_user_items.keys())
#     user_vecs_map = {}
#
#     with torch.no_grad():
#         for i in range(0, len(test_user_ids), batch_size):
#             batch_uids = test_user_ids[i : i + batch_size]
#             u = torch.tensor(batch_uids, dtype=torch.long, device=device)
#             f = feature_store.get_user_features_batch(u.cpu()).to(device)
#             vecs = model.user_tower(u, f).cpu()  # (B, D)
#             for uid, vec in zip(batch_uids, vecs):
#                 user_vecs_map[uid] = vec
#
#     def recommend_fn(user_idx: int) -> List[int]:
#         user_vec = user_vecs_map.get(user_idx)
#         if user_vec is None:
#             return []
#         scores = (movie_vecs @ user_vec).numpy()
#         top_k  = int(max(k_values))
#         top    = np.argpartition(scores, -top_k)[-top_k:]
#         return list(top[np.argsort(scores[top])[::-1]])
#
#     # Step 3: evaluate
#     metrics = evaluate_ranking(
#         recommend_fn    = recommend_fn,
#         test_user_items = test_user_items,
#         k_values        = k_values,
#         verbose         = True,
#     )
#     return metrics


# ══════════════════════════════════════════════════════════════════════════════
# Training loop
# ══════════════════════════════════════════════════════════════════════════════

def train_cbf(
    data:           Dict,
    feature_store:  FeatureStore,
    epochs:         int   = CBF["epochs"],
    lr:             float = CBF["lr"],
    batch_size:     int   = CBF["batch_size"],
    weight_decay:   float = CBF["weight_decay"],
) -> TwoTowerModel:

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"[CBF Training] Device: {device}")

    # ── Dataset & DataLoader ────────────────────────────────────────────
    dataset = TwoTowerDataset(data["train"], feature_store, min_rating=3.5)

    loader = DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = True,
        num_workers = 0,
        pin_memory  = device.type == "cuda",
    )

    # ── Model ───────────────────────────────────────────────────────────
    model = TwoTowerModel(
        n_users        = data["n_users"],
        user_feat_dim  = feature_store.user_feature_dim,
        clip_dim       = CBF["clip_embed_dim"],
        user_embed_dim = CBF["user_embed_dim"],
        hidden_dims    = CBF["user_hidden_dims"],
        output_dim     = CBF["output_dim"],
        temperature    = CBF["temperature"],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"[CBF Training] Trainable parameters: {n_params:,}")

    # ── Optimizer & scheduler ────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr           = lr,
        weight_decay = weight_decay,
    )
    # Cosine annealing: gently decays LR to 0 over training
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr / 20
    )

    # ── Training ─────────────────────────────────────────────────────────
    history    = []
    best_ndcg  = -1.0
    best_epoch = -1
    best_state = None

    logger.info(
        f"[CBF Training] Starting | epochs={epochs} | "
        f"lr={lr} | batch={batch_size} | "
        f"output_dim={CBF['output_dim']} | τ={CBF['temperature']}"
    )

    for epoch in range(1, epochs + 1):
        model.train()
        t0         = time.time()
        epoch_loss = 0.0
        n_batches  = 0

        for user_idx, user_feats, movie_idx, movie_emb in loader:
            user_idx   = user_idx.to(device)
            user_feats = user_feats.to(device)
            movie_emb  = movie_emb.to(device)

            optimizer.zero_grad()

            user_vecs, movie_vecs = model(user_idx, user_feats, movie_emb)
            loss                  = model.infonce_loss(user_vecs, movie_vecs)

            loss.backward()
            # Gradient clipping — stabilises early training
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches  += 1

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)

        # Evaluate every 5 epochs (NDCG@10 on val)
        val_ndcg = 0.0
        if epoch % 5 == 0 or epoch == epochs:
            val_metrics = evaluate_cbf(
                model         = model,
                feature_store = feature_store,
                test_df       = data["val"],
                n_movies      = data["n_items"],
                k_values      = [10],
                device        = device,
            )
            val_ndcg = val_metrics.get("ndcg@10", 0.0)

            if val_ndcg > best_ndcg:
                best_ndcg  = val_ndcg
                best_epoch = epoch
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

        history.append({
            "epoch":    epoch,
            "loss":     avg_loss,
            "val_ndcg@10": val_ndcg if epoch % 5 == 0 else None,
            "lr":       scheduler.get_last_lr()[0],
            "temperature": model.temperature,
        })

        logger.info(
            f"[CBF] epoch={epoch:03d}/{epochs} | "
            f"loss={avg_loss:.4f} | "
            f"val_ndcg@10={val_ndcg:.4f} | "
            f"τ={model.temperature:.4f} | "
            f"lr={scheduler.get_last_lr()[0]:.6f} | "
            f"t={time.time()-t0:.1f}s"
        )

    logger.info(f"[CBF Training] Best val_ndcg@10={best_ndcg:.4f} @ epoch {best_epoch}")

    # Restore best weights
    if best_state:
        model.load_state_dict(best_state)

    # ── Save model ───────────────────────────────────────────────────────
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = MODELS_DIR / f"two_tower_d{CBF['output_dim']}_ndcg{best_ndcg:.4f}.pt"
    model.save(save_path)


    return model


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Train Two-Tower CBF model")
    parser.add_argument("--skip-feature-build", action="store_true",
                        help="Skip feature precomputation (use if already cached)")
    parser.add_argument("--force-rebuild", action="store_true",
                        help="Force recompute all features even if cached")
    parser.add_argument("--epochs",     type=int,   default=CBF["epochs"])
    parser.add_argument("--lr",         type=float, default=CBF["lr"])
    parser.add_argument("--batch-size", type=int,   default=CBF["batch_size"])
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("  Content-Based Filtering (Two-Tower) Training")
    logger.info("=" * 60)

    # ── Step 1: Load data ────────────────────────────────────────────────
    data = prepare_data()

    # ── Step 2: Build feature store ──────────────────────────────────────
    feature_store = FeatureStore()

    if not args.skip_feature_build:
        logger.info("\n── Building FeatureStore (CLIP precompute) ───────────────")
        feature_store.build(
            movies_df     = data["movies"],
            users_df      = data["users"],
            movie_enc     = data["movie_enc"],
            user_enc      = data["user_enc"],
            force_rebuild = args.force_rebuild,
        )
    else:
        logger.info("[Main] Skipping feature build — loading from cache")
        feature_store._load_if_needed()

    logger.info(f"[Main] FeatureStore summary: {feature_store.summary()}")

    # ── Step 3: Train ────────────────────────────────────────────────────
    logger.info("\n── Training Two-Tower Model ──────────────────────────────")
    model = train_cbf(
        data          = data,
        feature_store = feature_store,
        epochs        = args.epochs,
        lr            = args.lr,
        batch_size    = args.batch_size,
    )

    # ── Step 4: Final test evaluation ────────────────────────────────────
    logger.info("\n── Final Evaluation on Test Set ──────────────────────────")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_metrics = evaluate_cbf(
        model         = model,
        feature_store = feature_store,
        test_df       = data["test"],
        n_movies      = data["n_items"],
        k_values      = EVAL["k_values"],
        device        = device,
    )

    logger.info("\n" + "=" * 60)
    logger.info("  Two-Tower CBF — Test Results")
    logger.info("=" * 60)
    for metric, val in sorted(test_metrics.items()):
        logger.info(f"  {metric:<25} {val:.4f}")
    logger.info("=" * 60)




if __name__ == "__main__":
    main()