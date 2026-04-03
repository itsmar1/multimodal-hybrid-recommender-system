import urllib.request
import zipfile
from typing import Tuple, Dict

import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
import scipy.sparse as sp



from config import DATA_DIR, MOVIELENS_URL, MOVIELENS_ZIP, MOVIELENS_DIR
from config import TRAIN_PATH, VAL_PATH, TEST_PATH
from config import VAL_RATIO, TEST_RATIO

def download_movielens(force: bool = False) -> None:
    """Download and unzip MovieLens 100K if not already present."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if MOVIELENS_DIR.exists() and not force:
        print(f"[data_loader] Dataset already at {MOVIELENS_DIR}. Skipping download.")
        return

    print(f"[data_loader] Downloading MovieLens 100K …")
    urllib.request.urlretrieve(MOVIELENS_URL, MOVIELENS_ZIP)

    with zipfile.ZipFile(file=MOVIELENS_ZIP, mode="r") as zf:
        zf.extractall(DATA_DIR)

    print(f"[data_loader] Extracted to {MOVIELENS_DIR}")


def load_ratings():
    """Load u.data — the main ratings file"""

    path = MOVIELENS_DIR / "u.data"
    if not path.exists():
        download_movielens()

    df = pd.read_csv(
        path,
        sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"],
        dtype={"user_id": int, "movie_id": int, "rating": float, "timestamp": int}
    )

    # Remap IDs to 0-based contiguous indices
    user_enc = {uid: idx for idx, uid in enumerate(sorted(df["user_id"].unique()))}
    movie_enc = {mid: idx for idx, mid in enumerate(sorted(df["movie_id"].unique()))}

    df["user_idx"] = df["user_id"].map(user_enc)
    df["movie_idx"] = df["movie_id"].map(movie_enc)

    print(
        f"[data_loader] Loaded {len(df):,} ratings | "
        f"{df['user_idx'].nunique()} users | "
        f"{df['movie_idx'].nunique()} movies"
    )

    return df, user_enc, movie_enc


def load_movies() -> pd.DataFrame:
    """
    Load u.item — movie metadata

    Returns a DataFrame with columns:
        movie_id, title, year, genres (pipe-separated string), genre_vector (np.array)
    """

    path = MOVIELENS_DIR / "u.item"

    genre_cols = [
        "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",
        "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
        "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
    ]
    cols = ["movie_id", "title", "release_date", "video_date", "imdb_url"] + genre_cols
    df = pd.read_csv(path, sep="|", names=cols, encoding="latin-1", on_bad_lines="skip")

    # Extract 4-digit year from release_date
    df["year"] = df["release_date"].str.extract(r"(\d{4})").astype("float")

    # Pipe-separated genre string for readability
    df["genres"] = df[genre_cols].apply(
        lambda row: "|".join(g for g, v in zip(genre_cols, row) if v == 1), axis=1
    )

    # Binary genre vector (19-dim) for CBF feature input
    df["genre_vector"] = df[genre_cols].values.tolist()

    return df[["movie_id", "title", "year", "genres", "genre_vector"]]


def load_users() -> pd.DataFrame:
    """
        Load u.user — user demographics.

        Returns a DataFrame with columns:
            user_id, age, gender, occupation, zip_code
        """

    path = MOVIELENS_DIR / "u.user"

    df = pd.read_csv(path, sep="|", names=["user_id", "age", "gender", "occupation", "zip_code"])
    return df


# Train / Val / Test Split
def temporal_split(
    ratings: pd.DataFrame,
    n_test_per_user:  int = 5,
    n_val_per_user:   int = 2,
    min_ratings:      int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Per-user temporal split.

    For each user, hold out their most recent n_test_per_user ratings
    as test, the next most recent n_val_per_user as val, and everything
    older as train.

    Users with fewer than min_ratings interactions are kept only in
    train (cold-start users cannot be meaningfully evaluated).

    This guarantees:
        - Every test/val user appears in train
        - Evaluation reflects real deployment (model sees past, predicts future)
        - No cold-start users contaminate the test RMSE
    """
    ratings = ratings.sort_values(["user_idx", "timestamp"]).reset_index(drop=True)

    train_rows, val_rows, test_rows = [], [], []
    n_held_out = n_test_per_user + n_val_per_user

    for user_idx, group in ratings.groupby("user_idx"):
        # group = group.sort_values("timestamp")
        n = len(group)

        if n < min_ratings:
            # Too few ratings to split — put everything in train
            train_rows.append(group)
            continue

        test_rows.append(group.iloc[-n_test_per_user:])
        val_rows.append(group.iloc[-(n_held_out):-n_test_per_user])
        train_rows.append(group.iloc[:-n_held_out])
        # val_rows.append(group.iloc[-(n_test_per_user + n_val_per_user):-n_test_per_user])
        # train_rows.append(group.iloc[:-(n_test_per_user + n_val_per_user)])

    train = pd.concat(train_rows).reset_index(drop=True)
    val   = pd.concat(val_rows).reset_index(drop=True)
    test  = pd.concat(test_rows).reset_index(drop=True)

    print(
        f"[data_loader] Per-user split → "
        f"train={len(train):,} | val={len(val):,} | test={len(test):,}"
    )
    # Sanity check: no cold-start contamination
    train_users = set(train["user_idx"].unique())
    test_cold = set(test["user_idx"].unique()) - train_users
    val_cold = set(val["user_idx"].unique()) - train_users
    if test_cold or val_cold:
        print(f"  WARNING: {len(test_cold)} cold test users, {len(val_cold)} cold val users")
    else:
        print("  OK: all test/val users appear in train")

    return train, val, test


# def temporal_split(ratings: pd.DataFrame, val_ratio: float = VAL_RATIO, test_ratio: float = TEST_RATIO):
#     """
#     Split ratings by timestamp (temporal split).
#
#     Strategy:
#         - Sort all interactions by timestamp
#         - Last (test_ratio) fraction → test
#         - Next (val_ratio) fraction  → validation
#         - Remainder               → train
#     """
#
#     df = ratings.sort_values("timestamp").reset_index(drop=True)
#     n = len(df)
#
#     n_test = int(n * test_ratio)
#     n_val = int(n * val_ratio)
#     n_train = n - n_val - n_test
#
#     train = df.iloc[:n_train].copy()
#     val = df.iloc[n_train : n_train + n_val].copy()
#     test = df.iloc[n_train + n_val:].copy()
#
#     print(
#         f"[data_loader] Split → train={len(train):,} | "
#         f"val={len(val):,} | test={len(test):,}"
#     )
#     return train, val, test


def save_splits(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_PATH, index=False)
    val.to_csv(VAL_PATH,   index=False)
    test.to_csv(TEST_PATH,  index=False)
    print(f"[data_loader] Splits saved to {DATA_DIR}")


def load_splits():
    """Load pre-saved CSV splits."""
    return (
        pd.read_csv(TRAIN_PATH),
        pd.read_csv(VAL_PATH),
        pd.read_csv(TEST_PATH),
    )



# Sparse Rating Matrix
def build_rating_matrix(df: pd.DataFrame, n_users: int, n_items: int):
    """
    Build a sparse (user × item) rating matrix from a ratings DataFrame.
    Useful for ALS and evaluation.
    """
    rows = df["user_idx"].values
    cols = df["movie_idx"].values
    data = df["rating"].values.astype(np.float32)
    return sp.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))


# PyTorch Dataset
class RatingsDataset(Dataset):
    """
    Simple map-style Dataset for (user_idx, movie_idx, rating) triples.
    Used by the SGD-based Matrix Factorization trainer.
    """

    def __init__(self, df: pd.DataFrame):
        self.users   = torch.tensor(df["user_idx"].values, dtype=torch.long)
        self.movies  = torch.tensor(df["movie_idx"].values, dtype=torch.long)
        self.ratings = torch.tensor(df["rating"].values,   dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.ratings)

    def __getitem__(self, idx):
        return self.users[idx], self.movies[idx], self.ratings[idx]


# Convenience: full pipeline
def prepare_data(force_download: bool = False, force_resplit: bool = False) -> Dict:
    """
    One-call helper used by training scripts and notebooks.

    Args:
        force_download: re-download MovieLens even if already present.
        force_resplit:  regenerate train/val/test splits even if CSVs exist.
                        Always pass True after changing temporal_split logic.

    Note on dimensions:
        n_users/n_items come from the FULL ratings DataFrame so that all
        embedding matrices cover every user/item index consistently.
    """
    download_movielens(force=force_download)
    ratings, user_enc, movie_enc = load_ratings()
    movies = load_movies()
    users = load_users()

    # Derive dimensions from full ratings — not just train — so ALS embedding
    # matrices cover every index that may appear in val/test too.
    n_users = ratings["user_idx"].nunique()
    n_items = ratings["movie_idx"].nunique()

    splits_exist = TRAIN_PATH.exists() and VAL_PATH.exists() and TEST_PATH.exists()
    if splits_exist and not force_resplit:
        print("[data_loader] Loading cached splits (pass force_resplit=True to regenerate)")
        train, val, test = load_splits()
    else:
        train, val, test = temporal_split(ratings)
        save_splits(train, val, test)

    return dict(
        train=train,
        val=val,
        test=test,
        movies=movies,
        users=users,
        n_users=n_users,
        n_items=n_items,
        user_enc=user_enc,
        movie_enc=movie_enc,
        train_matrix=build_rating_matrix(train, n_users, n_items),
        val_matrix=build_rating_matrix(val, n_users, n_items),
        test_matrix=build_rating_matrix(test, n_users, n_items),
    )

# def prepare_data(force_download: bool = False):
#     """
#     One-call helper used by training scripts and notebooks.
#
#     Returns:
#         dict with keys: train, val, test, movies, users,
#                         n_users, n_items, user_enc, movie_enc,
#                         train_matrix, val_matrix, test_matrix
#     """
#     download_movielens(force=force_download)
#     ratings, user_enc, movie_enc = load_ratings()
#     movies = load_movies()
#     users  = load_users()
#
#     train, val, test = temporal_split(ratings)
#     save_splits(train, val, test)
#
#     n_users = ratings["user_idx"].nunique()
#     n_items = ratings["movie_idx"].nunique()
#
#     return dict(
#         train        = train,
#         val          = val,
#         test         = test,
#         movies       = movies,
#         users        = users,
#         n_users      = n_users,
#         n_items      = n_items,
#         user_enc     = user_enc,
#         movie_enc    = movie_enc,
#         train_matrix = build_rating_matrix(train, n_users, n_items),
#         val_matrix   = build_rating_matrix(val,   n_users, n_items),
#         test_matrix  = build_rating_matrix(test,  n_users, n_items),
#     )



