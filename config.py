from pathlib import Path



ROOT_DIR = Path(__file__).parent
MODELS_DIR = ROOT_DIR / "models" / "saved"
DATA_DIR = ROOT_DIR / "services" / "data"

# MovieLens 100K URLs
MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
MOVIELENS_ZIP = DATA_DIR / "ml-100k.zip"
MOVIELENS_DIR = DATA_DIR / "ml-100k"

# Processed splits
TRAIN_PATH = DATA_DIR / "train.csv"
VAL_PATH = DATA_DIR / "val.csv"
TEST_PATH = DATA_DIR / "test.csv"

# Data
RATING_SCALE = (1.0, 5.0)   # min / max possible rating
VAL_RATIO = 0.10
TEST_RATIO = 0.10
RANDOM_SEED = 42