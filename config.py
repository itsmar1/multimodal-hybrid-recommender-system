from pathlib import Path
import os
from dotenv import load_dotenv

# Load the .env file
load_dotenv()

TMDB_API_KEY = os.getenv("TMDB_API_KEY")



ROOT_DIR = Path(__file__).parent
MODELS_DIR = ROOT_DIR / "models" / "saved"
DATA_DIR = ROOT_DIR / "services" / "data"
RUNS_DIR   = ROOT_DIR / "runs"

# MovieLens 100K URLs
MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
MOVIELENS_ZIP = DATA_DIR / "ml-100k.zip"
MOVIELENS_DIR = DATA_DIR / "ml-100k"

# Processed splits
TRAIN_PATH = DATA_DIR / "train.csv"
VAL_PATH = DATA_DIR / "val.csv"
TEST_PATH = DATA_DIR / "test.csv"

# Cached features
FEATURES_DIR = DATA_DIR / "features"

# Data
RATING_SCALE = (1.0, 5.0)   # min / max possible rating
VAL_RATIO = 0.10
TEST_RATIO = 0.10
RANDOM_SEED = 42


# Collaborative Filtering (Matrix Factorization)
CF = dict(
    # Latent factor dimensionality — shared by both SGD and ALS solvers
    n_factors = 10,

    # SGD solver
    sgd_lr           = 0.005,      # learning rate
    sgd_reg          = 0.02,       # L2 regularisation λ
    sgd_epochs       = 20,
    sgd_batch_size   = 1024,

    # ALS solver
    als_reg          = 0.05,        # L2 regularisation λ  (higher → stronger)
    als_iterations   = 30,         # alternating least-squares sweeps

    # Shared
    init_std         = 0.01,       # std-dev for random initialisation
    clip_ratings     = True,       # clamp predictions to [1, 5]
)


# Content-Based Filtering (Two-Tower + CLIP)
CBF = dict(
    # CLIP backbone
    clip_model="openai/clip-vit-base-patch32",
    clip_embed_dim=512,  # CLIP output dimensionality

    # User tower MLP
    user_embed_dim=64,  # learned user-ID embedding size
    user_hidden_dims=[256, 128],  # MLP hidden layers

    # Movie tower MLP (receives fused CLIP text + image embeddings)
    movie_hidden_dims=[256, 128],

    # Shared projection head (output of both towers)
    output_dim=64,

    # Training
    # lr=1e-3,
    lr=5e-4,
    weight_decay=1e-4,
    epochs=40,
    batch_size=128,
    temperature=0.07,  # InfoNCE / contrastive temperature

    # Negative sampling
    n_negatives=4,  # in-batch negatives per positive
)

# Hybrid Fusion
HYBRID = dict(
    # Weighted-average blend (α·CF + (1-α)·CBF)
    alpha=0.5,

    # Learned fusion MLP on top of [CF_score, CBF_score, CF_embed, CBF_embed]
    fusion_hidden=[64, 32],
    fusion_dropout=0.2,
    fusion_lr=5e-4,
    fusion_epochs=20,
    fusion_batch=512,
)


# TMDB / Poster Images
TMDB = dict(
    api_key = TMDB_API_KEY,
    image_base_url = "https://image.tmdb.org/t/p/w500",
    poster_dir = DATA_DIR / "posters",
    image_size = (224, 224),    # resize target before CLIP
)


# Evaluation
EVAL = dict(
    k_values         = [5, 10, 20],   # Precision@K, Recall@K, NDCG@K, MAP@K
    primary_metric   = "ndcg@10",
)


