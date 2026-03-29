
import logging
import time
from pathlib import Path
from typing import List, Optional

import requests
import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError

from transformers import CLIPProcessor, CLIPVisionModel

logger = logging.getLogger(__name__)


class CLIPImageEncoder(nn.Module):
    def __init__(
            self,
            model_name: str = "openai/clip-vit-base-patch32",
            device: str = "auto",
            freeze: bool = True,
            normalize: bool = True,
            image_size: tuple = (224, 224)
    ):
        """

        :param model_name:
        :param device:  "cuda" | "cpu" | "auto"
        :param freeze:  freeze backbone weights
        :param normalize:   L2-normalise outputs
        :param image_size:  resize target — CLIP ViT-B/32 expects (224, 224)
        """
        super().__init__()

        self.model_name = model_name
        self.normalize = normalize
        self.image_size = image_size
        self.embed_dim = 512  # ViT-B/32 vision embed dim

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        logger.info(f"[ImageEncoder] Loading CLIP vision model: {model_name}")

        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.clip_vision = CLIPVisionModel.from_pretrained(model_name)
        self.clip_vision = self.clip_vision.to(self.device)

        if freeze:
            self._freeze_backbone()

        logger.info(
            f"[ImageEncoder] Ready | embed_dim={self.embed_dim} | "
            f"frozen={freeze} | device={self.device}"
        )


    # Backbone freezing
    def _freeze_backbone(self):
        for param in self.clip_vision.parameters():
            param.requires_grad = False
        logger.info("[ImageEncoder] CLIP vision backbone frozen")



    # Core encoding — from PIL images
    @torch.no_grad()
    def encode_pil(
            self,
            images: list,    # List[PIL.Image]
            batch_size: int = 32
    ):
        """
        Encode a list of PIL images → (N, 512) float32 tensor.

        :param images:  list of PIL.Image objects (any size/mode)
        :param batch_size:  forward-pass batch size
        :return:    (N, 512) CPU tensor, L2-normalised if self.normalize
        """
        self.clip_vision.eval()
        all_embeddings = []

        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]

            inputs = self.processor(
                images=batch,
                return_tensors="pt",
                do_rescale=True
            ).to(self.device)

            outputs = self.clip_vision(**inputs)
            embeddings = outputs.pooler_output.float()

            if self.normalize:
                embeddings = nn.functional.normalize(embeddings, dim=-1)

            all_embeddings.append(embeddings.cpu())

        return torch.cat(all_embeddings, dim=0)  # (N, 512)

    def forward(self, images: list) -> torch.Tensor:
        """Alias for encode_pil — used when called as nn.Module."""
        return self.encode_pil(images)



    # Encode from file paths
    def encode_from_paths(
            self,
            paths: List[Path],
            batch_size: int = 32,
    ) -> torch.Tensor:
        """
        Load images from disk paths and encode them.
        Missing / corrupt files → zero vector (cold-start fallback).
        """

        images = []
        valid_mask = []

        for p in paths:
            try:
                img = Image.open(p).convert("RGB")
                images.append(img)
                valid_mask.append(True)
            except (FileNotFoundError, UnidentifiedImageError, Exception) as e:
                logger.debug(f"[ImageEncoder] Skipping {p}: {e}")
                images.append(None)
                valid_mask.append(False)

        # Encode only valid images
        valid_images = [img for img, ok in zip(images, valid_mask) if ok]
        result = torch.zeros(len(paths), self.embed_dim)

        if valid_images:
            valid_embeddings = self.encode_pil(valid_images, batch_size=batch_size)
            vi = 0
            for idx, ok in enumerate(valid_mask):
                if ok:
                    result[idx] = valid_embeddings[vi]
                    vi += 1

        return result  # (N, 512)



    # TMDB poster download
    @staticmethod
    def download_poster(
            movie_id: int,
            tmdb_id: int,
            poster_dir: Path,
            api_key: str,
            image_base: str = "https://image.tmdb.org/t/p/w500",
            timeout: int = 10,
            retry_delay: float = 0.5,
    ) -> Optional[Path]:
        """
        Download a movie poster from TMDB and save to disk.

        Args:
            movie_id:   MovieLens movie ID (used as local filename)
            tmdb_id:    TMDB movie ID (used to query the API)
            poster_dir: directory to save posters
            api_key:    TMDB API key
            image_base: TMDB image CDN base URL
            timeout:    HTTP request timeout in seconds
            retry_delay: seconds to wait between retries

        Returns:
            Path to saved poster, or None if download failed
        """

        poster_dir = Path(poster_dir)
        poster_dir.mkdir(parents=True, exist_ok=True)

        save_path = poster_dir / f"{movie_id}.jpg"
        if save_path.exists():
            return save_path  # Already downloaded

        try:
            # Step 1: fetch movie details to get poster_path
            details_url = (
                f"https://api.themoviedb.org/3/movie/{tmdb_id}"
                f"?api_key={api_key}&language=en-US"
            )
            resp = requests.get(details_url, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()

            poster_path = data.get("poster_path")
            if not poster_path:
                logger.debug(f"[ImageEncoder] No poster for TMDB {tmdb_id}")
                return None

            # Step 2: download the actual image
            img_url = f"{image_base}{poster_path}"
            img_resp = requests.get(img_url, timeout=timeout)
            img_resp.raise_for_status()

            with open(save_path, "wb") as f:
                f.write(img_resp.content)

            time.sleep(retry_delay)  # be polite to TMDB's rate limiter
            return save_path

        except Exception as e:
            logger.warning(f"[ImageEncoder] Download failed for movie {movie_id}: {e}")
            return None


    def bulk_download_posters(
            self,
            movies_df,  # DataFrame with columns: movie_id, tmdb_id
            poster_dir: Path,
            api_key: str,
            max_movies: int = 1000,
    ):
        """
        Download posters for all movies in movies_df.
        Skips already-downloaded posters.

        Returns:
            {movie_id: poster_path} for successfully downloaded posters
        """
        poster_dir = Path(poster_dir)
        results = {}
        n = min(len(movies_df), max_movies)

        logger.info(f"[ImageEncoder] Downloading posters for up to {n} movies …")

        for i, row in enumerate(movies_df.head(n).itertuples()):
            if not hasattr(row, "tmdb_id") or not row.tmdb_id:
                continue

            path = self.download_poster(
                movie_id=row.movie_id,
                tmdb_id=int(row.tmdb_id),
                poster_dir=poster_dir,
                api_key=api_key,
            )
            if path:
                results[row.movie_id] = path

            if (i + 1) % 50 == 0:
                logger.info(f"[ImageEncoder] {i + 1}/{n} processed, {len(results)} posters saved")

        logger.info(f"[ImageEncoder] Done — {len(results)}/{n} posters available")
        return results


    # Precompute & cache
    def precompute_movie_embeddings(
            self,
            movie_ids: List[int],
            poster_dir: Path,
            cache_path: Path | None = None,
    ) -> torch.Tensor:
        """
        Precompute image embeddings for all movies (zeros for missing posters).

        Args:
            movie_ids:   ordered list of movie IDs (defines row order in output)
            poster_dir:  directory containing {movie_id}.jpg files
            cache_path:  if provided, save/load from this .pt file

        Returns:
            (n_movies, 512) tensor — zero rows where poster unavailable
        """
        if cache_path and Path(cache_path).exists():
            logger.info(f"[ImageEncoder] Loading cached image embeddings from {cache_path}")
            return torch.load(cache_path, map_location="cpu")

        logger.info(f"[ImageEncoder] Precomputing image embeddings for {len(movie_ids)} movies …")

        poster_dir = Path(poster_dir)
        paths = [poster_dir / f"{mid}.jpg" for mid in movie_ids]
        embeddings = self.encode_from_paths(paths)

        n_available = sum(1 for p in paths if p.exists())
        logger.info(
            f"[ImageEncoder] {n_available}/{len(movie_ids)} posters found "
            f"({100 * n_available / len(movie_ids):.1f}% coverage)"
        )

        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(embeddings, cache_path)
            logger.info(f"[ImageEncoder] Cached image embeddings → {cache_path}")

        return embeddings  # (n_movies, 512)





