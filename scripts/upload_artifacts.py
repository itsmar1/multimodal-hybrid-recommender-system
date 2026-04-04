from huggingface_hub import HfApi
import os
from dotenv import load_dotenv


# Load the .env file
load_dotenv()

HF_TOKEN = os.getenv("HUGGINFACE_API_TOKEN")


api = HfApi(token=HF_TOKEN)
REPO = "itsmar1/movie-recommender-artifacts"


# Model checkpoints
for fname in os.listdir("models/saved"):
    api.upload_file(
        path_or_fileobj = f"models/saved/{fname}",
        path_in_repo    = f"models/saved/{fname}",
        repo_id         = REPO,
        repo_type       = "model",
    )
    print(f"Uploaded: {fname}")

# Feature store embeddings
for fname in os.listdir("services/data/features"):
    api.upload_file(
        path_or_fileobj = f"services/data/features/{fname}",
        path_in_repo    = f"services/data/features/{fname}",
        repo_id         = REPO,
        repo_type       = "model",
    )
    print(f"Uploaded: {fname}")

# Data splits
for fname in ["train.csv", "val.csv", "test.csv"]:
    api.upload_file(
        path_or_fileobj = f"services/data/{fname}",
        path_in_repo    = f"services/data/{fname}",
        repo_id         = REPO,
        repo_type       = "model",
    )
    print(f"Uploaded: {fname}")

# MovieLens raw files (needed for movie titles)
for fname in os.listdir("services/data/ml-100k"):
    api.upload_file(
        path_or_fileobj = f"services/data/ml-100k/{fname}",
        path_in_repo    = f"services/data/ml-100k/{fname}",
        repo_id         = REPO,
        repo_type       = "model",
    )
    print(f"Uploaded: {fname}")

print("Done.")


