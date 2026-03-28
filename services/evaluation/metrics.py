"""

All evaluation metrics for the recommender system.

Point-wise metrics (for rating prediction):
    - RMSE   — Root Mean Squared Error
    - MAE    — Mean Absolute Error

Ranking metrics (for top-K recommendation quality):
    - Precision@K   — fraction of top-K that are relevant
    - Recall@K      — fraction of relevant items found in top-K
    - NDCG@K        — Normalised Discounted Cumulative Gain (position-aware)
    - MAP@K         — Mean Average Precision
    - Hit Rate@K    — fraction of users for whom at least one relevant item appears in top-K

All ranking metrics are computed per-user then averaged (macro-average).
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional, Callable, Tuple


# ══════════════════════════════════════════════════════════════════════════════
# Point-wise metrics
# ══════════════════════════════════════════════════════════════════════════════

def compute_rmse(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((predictions - targets) ** 2)))


def compute_mae(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(predictions - targets)))


# ══════════════════════════════════════════════════════════════════════════════
# Per-user ranking metrics
# ══════════════════════════════════════════════════════════════════════════════

def _dcg(relevances: np.ndarray) -> float:
    """Discounted Cumulative Gain for a ranked list of relevance scores."""
    if len(relevances) == 0:
        return 0.0
    positions = np.arange(1, len(relevances) + 1, dtype=np.float64)
    return float(np.sum(relevances / np.log2(positions + 1)))


def _ndcg_at_k(recommended: List[int], relevant: set, k: int) -> float:
    """
    NDCG@K for a single user.

    Args:
        recommended: ordered list of recommended item IDs (up to K)
        relevant:    set of item IDs the user actually interacted with
        k:           cutoff
    """
    top_k = recommended[:k]
    rel   = np.array([1.0 if item in relevant else 0.0 for item in top_k])
    dcg   = _dcg(rel)

    # Ideal DCG: all relevant items at the top
    ideal_rel  = np.ones(min(len(relevant), k))
    idcg       = _dcg(ideal_rel)

    return dcg / idcg if idcg > 0 else 0.0


def _precision_at_k(recommended: List[int], relevant: set, k: int) -> float:
    top_k = recommended[:k]
    hits  = sum(1 for item in top_k if item in relevant)
    return hits / k if k > 0 else 0.0


def _recall_at_k(recommended: List[int], relevant: set, k: int) -> float:
    top_k = recommended[:k]
    hits  = sum(1 for item in top_k if item in relevant)
    return hits / len(relevant) if len(relevant) > 0 else 0.0


def _average_precision_at_k(recommended: List[int], relevant: set, k: int) -> float:
    """Average Precision@K for a single user."""
    top_k   = recommended[:k]
    hits    = 0
    score   = 0.0
    for rank, item in enumerate(top_k, start=1):
        if item in relevant:
            hits  += 1
            score += hits / rank
    return score / min(len(relevant), k) if len(relevant) > 0 else 0.0


def _hit_rate_at_k(recommended: List[int], relevant: set, k: int) -> float:
    """1 if at least one recommended item is relevant, else 0."""
    return 1.0 if any(item in relevant for item in recommended[:k]) else 0.0


# ══════════════════════════════════════════════════════════════════════════════
# Aggregate evaluation
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_ranking(
    recommend_fn: Callable[[int], List[int]],
    test_user_items: Dict[int, set],
    k_values: List[int] = [5, 10, 20],
    verbose: bool = True,
) -> Dict[str, float]:
    """
    Evaluate a recommender system on ranking metrics.

    Args:
        recommend_fn:     fn(user_idx) → ordered List[item_idx] of recommendations
                          Should return at least max(k_values) items.
        test_user_items:  {user_idx: set of relevant item_idx} from the test split
        k_values:         cutoffs to evaluate at
        verbose:          whether to print a summary table

    Returns:
        dict of metric_name → mean value across all users
    """
    K_max = max(k_values)

    accumulators: Dict[str, List[float]] = {
        f"precision@{k}": [] for k in k_values
    }
    accumulators.update({f"recall@{k}":    [] for k in k_values})
    accumulators.update({f"ndcg@{k}":      [] for k in k_values})
    accumulators.update({f"map@{k}":       [] for k in k_values})
    accumulators.update({f"hit_rate@{k}":  [] for k in k_values})

    n_users = len(test_user_items)

    for user_idx, relevant in test_user_items.items():
        if len(relevant) == 0:
            continue

        recs = recommend_fn(user_idx)   # ordered list of item indices

        for k in k_values:
            accumulators[f"precision@{k}"].append(_precision_at_k(recs, relevant, k))
            accumulators[f"recall@{k}"].append(_recall_at_k(recs, relevant, k))
            accumulators[f"ndcg@{k}"].append(_ndcg_at_k(recs, relevant, k))
            accumulators[f"map@{k}"].append(_average_precision_at_k(recs, relevant, k))
            accumulators[f"hit_rate@{k}"].append(_hit_rate_at_k(recs, relevant, k))

    results = {metric: float(np.mean(vals)) for metric, vals in accumulators.items() if vals}

    if verbose:
        _print_metrics(results, k_values)

    return results


def _print_metrics(results: Dict[str, float], k_values: List[int]) -> None:
    """Pretty-print a metrics table."""
    print("\n" + "─" * 58)
    print(f"  {'Metric':<20}  " + "  ".join(f"  @{k:<4}" for k in k_values))
    print("─" * 58)
    for metric_base in ["precision", "recall", "ndcg", "map", "hit_rate"]:
        row = f"  {metric_base:<20}  "
        for k in k_values:
            key = f"{metric_base}@{k}"
            row += f"  {results.get(key, 0.0):.4f}"
        print(row)
    print("─" * 58 + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# Build test user-item ground truth from test split
# ══════════════════════════════════════════════════════════════════════════════

def build_test_user_items(
    test_df,
    min_rating: float = 4.0,
) -> Dict[int, set]:
    """
    Build a dict of {user_idx: set(item_idx)} from the test DataFrame.

    Only items with rating >= min_rating are treated as 'relevant'
    (i.e., we evaluate whether the model recommends things the user liked).
    """
    relevant = (
        test_df[test_df["rating"] >= min_rating]
        .groupby("user_idx")["movie_idx"]
        .apply(set)
        .to_dict()
    )
    return relevant


# ══════════════════════════════════════════════════════════════════════════════
# Full evaluation: point-wise + ranking in one call
# ══════════════════════════════════════════════════════════════════════════════

def full_evaluation(
    predict_fn:      Callable[[np.ndarray, np.ndarray], np.ndarray],
    recommend_fn:    Callable[[int], List[int]],
    test_df,
    k_values:        List[int] = [5, 10, 20],
    relevance_threshold: float = 4.0,
) -> Dict[str, float]:
    """
    Run both point-wise and ranking evaluations.

    Args:
        predict_fn:   fn(user_indices, item_indices) → predicted ratings (np.ndarray)
        recommend_fn: fn(user_idx) → List[item_idx]
        test_df:      test split DataFrame
        k_values:     cutoffs for ranking metrics
        relevance_threshold: min rating to consider an item 'relevant'

    Returns:
        combined metrics dict
    """
    # ── Point-wise ───────────────────────────────────────────────────────
    u = test_df["user_idx"].values
    i = test_df["movie_idx"].values
    r = test_df["rating"].values.astype(np.float32)

    preds   = predict_fn(u, i)
    preds   = np.clip(preds, 1.0, 5.0)
    results = {
        "rmse": compute_rmse(preds, r),
        "mae":  compute_mae(preds, r),
    }

    # ── Ranking ──────────────────────────────────────────────────────────
    test_user_items = build_test_user_items(test_df, min_rating=relevance_threshold)
    ranking_results = evaluate_ranking(recommend_fn, test_user_items, k_values=k_values)
    results.update(ranking_results)

    print(f"\n  RMSE={results['rmse']:.4f}  |  MAE={results['mae']:.4f}")

    return results



