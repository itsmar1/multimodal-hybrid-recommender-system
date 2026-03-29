
import logging
from typing import List
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from transformers import CLIPTokenizer, CLIPTextModel

logger = logging.getLogger(__name__)



class CLIPTextEncoder(nn.Module):
    def __init__(
            self,
            model_name: str = "openai/clip-vit-base-patch32",
            device: str = "auto",
            freeze: bool = True,
            normalize: bool = True
    ):
        """

        :param model_name: HuggingFace or OpenAI CLIP model identifier.
        :param device: "cuda" | "cpu" | "auto"
        :param freeze: if True (default), freeze all CLIP parameters.
        :param normalize: L2-normalise output embeddings (for dot-product similarity)
        """
        super().__init__()

        self.model_name = model_name,
        self.normalize = normalize,
        self.embed_dim = 512   # ViT-B/32 text embed dim

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Load CLIP via HuggingFace transformers
        logger.info(f"[TextEncoder] Loading CLIP text model: {model_name}")

        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
        self.clip_text = CLIPTextModel.from_pretrained(model_name)
        self.clip_text = self.clip_text.to(self.device)

        if freeze:
            self._freeze_backbone()

        logger.info(
            f"[TextEncoder] Ready | embed_dim={self.embed_dim} | "
            f"frozen={freeze} | device={self.device}"
        )


    # Backbone freezing
    def _freeze_backbone(self):
        """Freeze all CLIP text encoder parameters."""
        for param in self.clip_text.parameters():
            param.requires_grad = False
        logger.info("[TextEncoder] CLIP backbone frozen (feature-extraction mode)")



    # Core encoding
    @torch.no_grad()
    def encode(
            self,
            texts: List[str],
            batch_size: int = 64
    ) -> torch.Tensor:
        """
        Encode a list of text strings → (N, embed_dim) float32 tensor

        :param texts: list of raw text strings
        :param batch_size: tokenisation / forward-pass batch size
        :return: embeddings: (N, 512) float32 CPU tensor, L2-normalised if normalize=True
        """
        self.clip_text.eval()
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]

            tokens = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors='pt'
            ).to(self.device)

            outputs = self.clip_text(**tokens)
            embeddings = outputs.pooler_output.float()

            if self.normalize:
                embeddings = nn.functional.normalize(embeddings, dim=-1)

            all_embeddings.append(embeddings.cpu())

        return torch.cat(all_embeddings, dim=0)     # (N, 512)


    def forward(self, texts: List[str]) -> torch.Tensor:
        """Alias for encode() — used when called as nn.Module."""
        return self.encode(texts)


    # Text construction for a movie
    @staticmethod
    def build_movie_text(title: str, genres: str, year: float | None  = None) -> str:
        """Construct a single descriptive string for a movie."""
        genres_clean = genres.replace('|', ',') if genres else "Unknown genre"
        if year and not np.isnan(year):
            return f"{title} ({int(year)}): {genres_clean}"
        return f"{title}: {genres_clean}"



    # Precompute & cache
    def precompute_movie_embeddings(self, movies_df, cache_path: Path | None = None):
        """
        Precompute and optionally cache text embeddings for all movies.

        :param movies_df:   DataFrame with columns [movie_id, title, year, genres]
        :param cache_path:   if provided, save/load from this .pt file
        :return:    embeddings: (n_movies, 512) tensor ordered by movie_id
        """
        if cache_path and Path(cache_path).exists():
            return torch.load(cache_path, map_location="cpu")

        logger.info(f"[TextEncoder] Precomputing text embeddings for {len(movies_df)} movies …")

        texts = [self.build_movie_text(row.title, row.genres, row.year) for row in movies_df.itertuples()]

        embeddings = self.encode(texts)

        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(embeddings, cache_path)
            logger.info(f"[TextEncoder] Cached embeddings → {cache_path}")

        return embeddings  # (n_movies, 512)

