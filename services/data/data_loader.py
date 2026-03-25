import urllib.request
import zipfile
# from pathlib import Path

import pandas as pd

# import sys
# sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import DATA_DIR, MOVIELENS_URL, MOVIELENS_ZIP, MOVIELENS_DIR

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

