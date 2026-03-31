"""
Training script for the Hybrid Fusion model.

Pipeline:
    1. Load pre-trained CF (ALS) and CBF (Two-Tower) models — both FROZEN
    2. Build hybrid feature dataset: CF scores + embeddings + CBF scores + vectors
    3. Tune α for WeightedFusion on the validation set (grid search, no training)
    4. Train LearnedFusion MLP via MSE on the training set
    5. Evaluate all four modes on the test set:
           CF only | CBF only | Weighted Hybrid | Learned Hybrid
    6. Print and save a comparison table (the README results table)

"""

from __future__ import annotations

import argparse
import json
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

from config import CF, CBF, HYBRID, EVAL, MODELS_DIR, RUNS_DIR, RANDOM_SEED
from services.data.data_loader import prepare_data, load_splits
from services.data.feature_store import FeatureStore
from services.evaluation.metrics import (
    full_evaluation, evaluate_ranking, build_test_user_items
)
from models.cf.matrix_factorization import ALSMatrixFactorization, SGDMatrixFactorization
from models.cbf.two_tower import TwoTowerModel
from models.hybrid.fusion import WeightedFusion, LearnedFusion, HybridRecommender

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt = "%H:%M:%S",
)
logger = logging.getLogger(__name__)

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ══════════════════════════════════════════════════════════════════════════════
# Model loading helpers
# ══════════════════════════════════════════════════════════════════════════════

def load_cf_model(path: Path | None, n_users: int, n_items: int) -> ALSMatrixFactorization:
    """Load the best available ALS model, or initialise a dummy for testing."""
    if path is None:
        # Auto-discover: pick the most recently saved .npz in models/saved/
        candidates = sorted(MODELS_DIR.glob("als_*.npz"))
        if not candidates:
            logger.warning("[load_cf] No ALS checkpoint found — using random init (train CF first)")
            m = ALSMatrixFactorization(n_users, n_items, CF["n_factors"])
            return m
        path = candidates[-1]

    logger.info(f"[load_cf] Loading CF model from {path}")
    return ALSMatrixFactorization.load(path)


def load_cbf_model(
    path:          Path | None,
    n_users:       int,
    user_feat_dim: int,
) -> TwoTowerModel:
    """Load the best available Two-Tower model, or initialise a dummy."""
    if path is None:
        candidates = sorted(MODELS_DIR.glob("two_tower_*.pt"))
        if not candidates:
            logger.warning("[load_cbf] No Two-Tower checkpoint found — using random init (train CBF first)")
            return TwoTowerModel(
                n_users        = n_users,
                user_feat_dim  = user_feat_dim,
                clip_dim       = CBF["clip_embed_dim"],
                user_embed_dim = CBF["user_embed_dim"],
                hidden_dims    = CBF["user_hidden_dims"],
                output_dim     = CBF["output_dim"],
            )
        path = candidates[-1]

    logger.info(f"[load_cbf] Loading CBF model from {path}")
    return TwoTowerModel.load(
        path,
        n_users        = n_users,
        user_feat_dim  = user_feat_dim,
        clip_dim       = CBF["clip_embed_dim"],
        user_embed_dim = CBF["user_embed_dim"],
        hidden_dims    = CBF["user_hidden_dims"],
        output_dim     = CBF["output_dim"],
    )


# ══════════════════════════════════════════════════════════════════════════════
# Hybrid feature extraction
# ══════════════════════════════════════════════════════════════════════════════

def extract_hybrid_features(
    df,
    cf_model:       ALSMatrixFactorization,
    cbf_model:      TwoTowerModel,
    feature_store:  FeatureStore,
    device:         torch.device,
    batch_size:     int = 2048,
    desc:           str = "split",
) -> Dict[str, np.ndarray]:
    """
    Build the full hybrid feature matrix for a ratings DataFrame.

    For each (user, movie) pair returns:
        cf_scores    (N,)          — ALS dot product, clipped to [1,5]
        cbf_scores   (N,)          — CBF cosine similarity
        cf_user_embs (N, cf_dim)   — ALS user latent vectors
        cf_item_embs (N, cf_dim)   — ALS item latent vectors
        cbf_user_vecs (N, cbf_dim) — Two-Tower user projections
        cbf_movie_vecs (N, cbf_dim)— Two-Tower movie projections
        targets      (N,)          — ground-truth ratings
    """
    logger.info(f"[features] Extracting hybrid features for {desc} ({len(df):,} pairs) …")
    t0 = time.time()

    user_ids  = df["user_idx"].values
    movie_ids = df["movie_idx"].values
    targets   = df["rating"].values.astype(np.float32)
    N         = len(user_ids)

    cf_dim  = cf_model.P.shape[1]
    cbf_dim = CBF["output_dim"]

    # Pre-encode all CBF movie vectors (once per call, reused across batches)
    fused_emb = feature_store._fused_emb
    if fused_emb is None:
        feature_store._load_if_needed()
        fused_emb = feature_store._fused_emb

    cbf_model.eval()
    all_cbf_movie_vecs = cbf_model.encode_all_movies(
        fused_emb.to(device), batch_size=batch_size
    ).cpu().numpy()   # (n_movies, cbf_dim)

    # Pre-encode all CBF user vectors for users in this split
    unique_user_ids = np.unique(user_ids)
    cbf_user_map    = {}
    cbf_model.eval()

    with torch.no_grad():
        for i in range(0, len(unique_user_ids), batch_size):
            batch_uids = unique_user_ids[i : i + batch_size]
            u = torch.tensor(batch_uids, dtype=torch.long, device=device)
            f = feature_store.get_user_features_batch(
                torch.tensor(batch_uids, dtype=torch.long)
            ).to(device)
            vecs = cbf_model.user_tower(u, f).cpu().numpy()
            for uid, vec in zip(batch_uids, vecs):
                cbf_user_map[int(uid)] = vec

    # Assemble final arrays
    cf_scores     = np.zeros(N, dtype=np.float32)
    cbf_scores    = np.zeros(N, dtype=np.float32)
    cf_user_embs  = np.zeros((N, cf_dim),  dtype=np.float32)
    cf_item_embs  = np.zeros((N, cf_dim),  dtype=np.float32)
    cbf_user_vecs = np.zeros((N, cbf_dim), dtype=np.float32)
    cbf_movie_vecs_out = np.zeros((N, cbf_dim), dtype=np.float32)

    for idx in range(N):
        u, i = int(user_ids[idx]), int(movie_ids[idx])

        # CF
        cf_u = cf_model.P[u]
        cf_i = cf_model.Q[i]
        cf_scores[idx]     = np.clip(cf_u @ cf_i, 1.0, 5.0)
        cf_user_embs[idx]  = cf_u
        cf_item_embs[idx]  = cf_i

        # CBF
        cbf_u  = cbf_user_map.get(u, np.zeros(cbf_dim, dtype=np.float32))
        cbf_mv = all_cbf_movie_vecs[i]
        cbf_scores[idx]         = float(cbf_mv @ cbf_u)
        cbf_user_vecs[idx]      = cbf_u
        cbf_movie_vecs_out[idx] = cbf_mv

    logger.info(f"[features] Done in {time.time()-t0:.1f}s")

    return dict(
        cf_scores      = cf_scores,
        cbf_scores     = cbf_scores,
        cf_user_embs   = cf_user_embs,
        cf_item_embs   = cf_item_embs,
        cbf_user_vecs  = cbf_user_vecs,
        cbf_movie_vecs = cbf_movie_vecs_out,
        targets        = targets,
        user_ids       = user_ids,
        movie_ids      = movie_ids,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Dataset for LearnedFusion training
# ══════════════════════════════════════════════════════════════════════════════

class HybridDataset(Dataset):
    def __init__(self, features: Dict[str, np.ndarray]):
        self.cf_scores      = torch.tensor(features["cf_scores"],      dtype=torch.float32)
        self.cbf_scores     = torch.tensor(features["cbf_scores"],     dtype=torch.float32)
        self.cf_user_embs   = torch.tensor(features["cf_user_embs"],   dtype=torch.float32)
        self.cf_item_embs   = torch.tensor(features["cf_item_embs"],   dtype=torch.float32)
        self.cbf_user_vecs  = torch.tensor(features["cbf_user_vecs"],  dtype=torch.float32)
        self.cbf_movie_vecs = torch.tensor(features["cbf_movie_vecs"], dtype=torch.float32)
        self.targets        = torch.tensor(features["targets"],        dtype=torch.float32)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return (
            self.cf_scores[idx],
            self.cbf_scores[idx],
            self.cf_user_embs[idx],
            self.cf_item_embs[idx],
            self.cbf_user_vecs[idx],
            self.cbf_movie_vecs[idx],
            self.targets[idx],
        )


# ══════════════════════════════════════════════════════════════════════════════
# Training: LearnedFusion
# ══════════════════════════════════════════════════════════════════════════════

def train_learned_fusion(
    train_features: Dict,
    val_features:   Dict,
    cf_dim:         int,
    cbf_dim:        int,
    device:         torch.device,
) -> LearnedFusion:

    model = LearnedFusion(
        cf_dim      = cf_dim,
        cbf_dim     = cbf_dim,
        hidden_dims = HYBRID["fusion_hidden"],
        dropout     = HYBRID["fusion_dropout"],
    ).to(device)

    train_loader = DataLoader(
        HybridDataset(train_features),
        batch_size = HYBRID["fusion_batch"],
        shuffle    = True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr           = HYBRID["fusion_lr"],
        weight_decay = 1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=HYBRID["fusion_epochs"], eta_min=HYBRID["fusion_lr"] / 10
    )
    criterion = nn.MSELoss()

    best_val_rmse = float("inf")
    best_state    = None
    history       = []

    logger.info(
        f"[LearnedFusion] Training | epochs={HYBRID['fusion_epochs']} | "
        f"lr={HYBRID['fusion_lr']} | batch={HYBRID['fusion_batch']} | "
        f"input_dim={3 + 3*cf_dim + 2*cbf_dim}"
    )

    for epoch in range(1, HYBRID["fusion_epochs"] + 1):
        model.train()
        epoch_loss = 0.0

        for cf_s, cbf_s, cf_u, cf_i, cbf_u, cbf_m, y in train_loader:
            cf_s, cbf_s = cf_s.to(device), cbf_s.to(device)
            cf_u, cf_i  = cf_u.to(device),  cf_i.to(device)
            cbf_u, cbf_m = cbf_u.to(device), cbf_m.to(device)
            y           = y.to(device)

            optimizer.zero_grad()
            preds = model(cf_s, cbf_s, cf_u, cf_i, cbf_u, cbf_m)
            loss  = criterion(preds, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item() * len(y)

        scheduler.step()
        train_rmse = (epoch_loss / len(train_loader.dataset)) ** 0.5

        # Val RMSE
        model.eval()
        val_preds = model.predict_numpy(
            val_features["cf_scores"],    val_features["cbf_scores"],
            val_features["cf_user_embs"], val_features["cf_item_embs"],
            val_features["cbf_user_vecs"],val_features["cbf_movie_vecs"],
            device=device,
        )
        val_rmse = float(np.sqrt(np.mean((val_preds - val_features["targets"]) ** 2)))

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_state    = {k: v.clone() for k, v in model.state_dict().items()}

        history.append({"epoch": epoch, "train_rmse": train_rmse, "val_rmse": val_rmse})
        logger.info(
            f"[LearnedFusion] epoch={epoch:02d}/{HYBRID['fusion_epochs']} | "
            f"train_rmse={train_rmse:.4f} | val_rmse={val_rmse:.4f}"
        )

    logger.info(f"[LearnedFusion] Best val_rmse={best_val_rmse:.4f}")
    model.load_state_dict(best_state)

    # Save
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = MODELS_DIR / f"learned_fusion_rmse{best_val_rmse:.4f}.pt"
    model.save(save_path)

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RUNS_DIR / "hybrid_history.json", "w") as f:
        json.dump({"config": HYBRID, "history": history}, f, indent=2)

    return model


# ══════════════════════════════════════════════════════════════════════════════
# 4-way evaluation
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_all_modes(
    cf_model,
    cbf_model,
    weighted_fusion:   WeightedFusion,
    learned_fusion:    LearnedFusion,
    feature_store:     FeatureStore,
    test_df,
    test_features:     Dict,
    k_values:          List[int],
    device:            torch.device,
) -> Dict[str, Dict]:
    """
    Evaluate all four modes on point-wise (RMSE, MAE) and
    ranking (NDCG@K, MAP@K, Precision@K) metrics.
    Returns a nested dict: {mode: {metric: value}}.
    """

    # Pre-compute CBF movie matrix (shared across all modes)
    fused_emb = feature_store._fused_emb
    cbf_model.eval()
    cbf_movie_vecs_t = cbf_model.encode_all_movies(fused_emb.to(device)).cpu()
    cbf_movie_vecs   = cbf_movie_vecs_t.numpy()   # (n_movies, cbf_dim)

    test_user_items = build_test_user_items(test_df, min_rating=4.0)

    results = {}

    # ── CF only ──────────────────────────────────────────────────────────
    logger.info("[Eval] CF only …")
    cf_preds = np.clip(
        np.sum(
            cf_model.P[test_features["user_ids"]] *
            cf_model.Q[test_features["movie_ids"]], axis=1
        ), 1.0, 5.0
    )
    cf_rmse = float(np.sqrt(np.mean((cf_preds - test_features["targets"]) ** 2)))
    cf_mae  = float(np.mean(np.abs(cf_preds - test_features["targets"])))

    def cf_recommend(user_idx):
        scores = np.clip(cf_model.P[user_idx] @ cf_model.Q.T, 1.0, 5.0)
        top_k  = max(k_values)
        top    = np.argpartition(scores, -top_k)[-top_k:]
        return list(top[np.argsort(scores[top])[::-1]])

    cf_rank = evaluate_ranking(cf_recommend, test_user_items, k_values, verbose=False)
    results["CF (ALS)"] = {"rmse": cf_rmse, "mae": cf_mae, **cf_rank}

    # ── CBF only ─────────────────────────────────────────────────────────
    logger.info("[Eval] CBF only …")
    cbf_preds_raw = np.sum(
        test_features["cbf_user_vecs"] * test_features["cbf_movie_vecs"], axis=1
    )
    # Rescale to [1,5] for RMSE comparison
    cbf_preds = 1.0 + 4.0 * (cbf_preds_raw + 1.0) / 2.0
    cbf_preds = np.clip(cbf_preds, 1.0, 5.0)
    cbf_rmse  = float(np.sqrt(np.mean((cbf_preds - test_features["targets"]) ** 2)))
    cbf_mae   = float(np.mean(np.abs(cbf_preds - test_features["targets"])))

    cbf_user_cache = {}
    def _get_cbf_user(uid):
        if uid not in cbf_user_cache:
            feats = feature_store.get_user_features(uid)
            vec   = cbf_model.encode_user(uid, feats, device).numpy()
            cbf_user_cache[uid] = vec
        return cbf_user_cache[uid]

    def cbf_recommend(user_idx):
        user_vec = _get_cbf_user(user_idx)
        scores   = cbf_movie_vecs @ user_vec
        top_k    = max(k_values)
        top      = np.argpartition(scores, -top_k)[-top_k:]
        return list(top[np.argsort(scores[top])[::-1]])

    cbf_rank = evaluate_ranking(cbf_recommend, test_user_items, k_values, verbose=False)
    results["CBF (Two-Tower)"] = {"rmse": cbf_rmse, "mae": cbf_mae, **cbf_rank}

    # ── Weighted Hybrid ───────────────────────────────────────────────────
    logger.info("[Eval] Weighted Hybrid …")
    w_preds = weighted_fusion.predict(
        test_features["cf_scores"], test_features["cbf_scores"]
    )
    w_rmse = float(np.sqrt(np.mean((w_preds - test_features["targets"]) ** 2)))
    w_mae  = float(np.mean(np.abs(w_preds - test_features["targets"])))

    def weighted_recommend(user_idx):
        cf_s   = np.clip(cf_model.P[user_idx] @ cf_model.Q.T, 1.0, 5.0)
        cbf_u  = _get_cbf_user(user_idx)
        cbf_s  = cbf_movie_vecs @ cbf_u
        scores = weighted_fusion.predict(cf_s, cbf_s)
        top_k  = max(k_values)
        top    = np.argpartition(scores, -top_k)[-top_k:]
        return list(top[np.argsort(scores[top])[::-1]])

    w_rank = evaluate_ranking(weighted_recommend, test_user_items, k_values, verbose=False)
    results[f"Weighted Hybrid (α={weighted_fusion.alpha:.2f})"] = {
        "rmse": w_rmse, "mae": w_mae, **w_rank
    }

    # ── Learned Hybrid ────────────────────────────────────────────────────
    logger.info("[Eval] Learned Hybrid …")
    learned_fusion.eval()
    l_preds = learned_fusion.predict_numpy(
        test_features["cf_scores"],    test_features["cbf_scores"],
        test_features["cf_user_embs"], test_features["cf_item_embs"],
        test_features["cbf_user_vecs"],test_features["cbf_movie_vecs"],
        device=device,
    )
    l_rmse = float(np.sqrt(np.mean((l_preds - test_features["targets"]) ** 2)))
    l_mae  = float(np.mean(np.abs(l_preds - test_features["targets"])))

    def learned_recommend(user_idx):
        return learned_fusion.recommend(
            user_idx     = user_idx,
            cf_model     = cf_model,
            cbf_movie_vecs = cbf_movie_vecs,
            cbf_user_vec = _get_cbf_user(user_idx),
            k            = max(k_values),
            device       = device,
        )

    def learned_recommend_indices(user_idx):
        recs = learned_recommend(user_idx)
        return [idx for idx, _ in recs]

    l_rank = evaluate_ranking(learned_recommend_indices, test_user_items, k_values, verbose=False)
    results["Learned Hybrid (MLP)"] = {"rmse": l_rmse, "mae": l_mae, **l_rank}

    return results


def print_comparison_table(results: Dict[str, Dict], k_values: List[int]) -> None:
    """Print a publication-quality comparison table."""
    metrics_order = (
        ["rmse", "mae"] +
        [f"ndcg@{k}"     for k in k_values] +
        [f"map@{k}"      for k in k_values] +
        [f"precision@{k}" for k in k_values] +
        [f"hit_rate@{k}"  for k in k_values]
    )

    col_w     = 26
    metric_w  = 18
    separator = "─" * (metric_w + col_w * len(results) + 4)

    print("\n" + separator)
    print(f"  {'Metric':<{metric_w}}" + "".join(f"  {m:<{col_w-2}}" for m in results))
    print(separator)

    for metric in metrics_order:
        row = f"  {metric:<{metric_w}}"
        best_val = max(v.get(metric, 0) for v in results.values())
        if metric in ("rmse", "mae"):
            best_val = min(v.get(metric, 9) for v in results.values())

        for model_name, scores in results.items():
            val = scores.get(metric, 0.0)
            marker = " *" if abs(val - best_val) < 1e-6 else "  "
            row += f"  {val:.4f}{marker}" + " " * (col_w - 9)
        print(row)

    print(separator)
    print("  * = best in row\n")


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Train Hybrid Fusion model")
    parser.add_argument("--cf-model",  type=Path, default=None,
                        help="Path to ALS .npz checkpoint (auto-discovers if omitted)")
    parser.add_argument("--cbf-model", type=Path, default=None,
                        help="Path to Two-Tower .pt checkpoint (auto-discovers if omitted)")
    parser.add_argument("--skip-features", action="store_true",
                        help="Load pre-extracted hybrid features from disk")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("  Hybrid Fusion Training")
    logger.info("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # ── Data ─────────────────────────────────────────────────────────────
    data          = prepare_data()
    feature_store = FeatureStore()
    feature_store._load_if_needed()

    train_df, val_df, test_df = data["train"], data["val"], data["test"]

    # ── Load base models ──────────────────────────────────────────────────
    cf_model  = load_cf_model(args.cf_model, data["n_users"], data["n_items"])
    cbf_model = load_cbf_model(args.cbf_model, data["n_users"],
                                feature_store.user_feature_dim)
    cbf_model = cbf_model.to(device)
    cbf_model.eval()

    cf_dim  = cf_model.P.shape[1]
    cbf_dim = CBF["output_dim"]

    # ── Extract hybrid features ───────────────────────────────────────────
    feat_cache = RUNS_DIR / "hybrid_features"
    feat_cache.mkdir(parents=True, exist_ok=True)

    def _cache_path(split): return feat_cache / f"{split}_features.npz"

    def _save_features(feats, split):
        np.savez(_cache_path(split), **feats)

    def _load_features(split):
        d = np.load(_cache_path(split), allow_pickle=False)
        return {k: d[k] for k in d.files}

    if args.skip_features and _cache_path("train").exists():
        logger.info("[Main] Loading cached hybrid features …")
        train_features = _load_features("train")
        val_features   = _load_features("val")
        test_features  = _load_features("test")
    else:
        train_features = extract_hybrid_features(
            train_df, cf_model, cbf_model, feature_store, device, desc="train"
        )
        val_features = extract_hybrid_features(
            val_df, cf_model, cbf_model, feature_store, device, desc="val"
        )
        test_features = extract_hybrid_features(
            test_df, cf_model, cbf_model, feature_store, device, desc="test"
        )
        _save_features(train_features, "train")
        _save_features(val_features,   "val")
        _save_features(test_features,  "test")
        logger.info("[Main] Hybrid features saved to cache")

    # ── Step 1: Tune α for Weighted Fusion ───────────────────────────────
    logger.info("\n── Tuning WeightedFusion α ──────────────────────────────")
    weighted = WeightedFusion(alpha=HYBRID["alpha"])
    best_alpha = weighted.tune_alpha(
        val_features["cf_scores"],
        val_features["cbf_scores"],
        val_features["targets"],
    )
    logger.info(f"[Main] Best α = {best_alpha:.2f}")

    # ── Step 2: Train LearnedFusion ───────────────────────────────────────
    logger.info("\n── Training LearnedFusion MLP ───────────────────────────")
    learned = train_learned_fusion(
        train_features, val_features, cf_dim, cbf_dim, device
    )

    # ── Step 3: Full 4-way evaluation on test set ─────────────────────────
    logger.info("\n── 4-Way Evaluation on Test Set ─────────────────────────")
    results = evaluate_all_modes(
        cf_model       = cf_model,
        cbf_model      = cbf_model,
        weighted_fusion = weighted,
        learned_fusion  = learned,
        feature_store   = feature_store,
        test_df         = test_df,
        test_features   = test_features,
        k_values        = EVAL["k_values"],
        device          = device,
    )

    # ── Step 4: Print comparison table ───────────────────────────────────
    print_comparison_table(results, EVAL["k_values"])

    # ── Step 5: Save results ──────────────────────────────────────────────
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RUNS_DIR / "final_comparison.json", "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"[Main] Results saved → {RUNS_DIR / 'final_comparison.json'}")
    logger.info("=" * 60)
    logger.info("  Phase 3 complete. Run Phase 4 to build the Streamlit app.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()