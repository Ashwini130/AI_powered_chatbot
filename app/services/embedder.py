from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from app.config import Settings

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover - dependency is installed in the full runtime
    SentenceTransformer = None


class BaseEmbedder(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def embed_query(self, texts: list[str]) -> np.ndarray:
        return self.embed(texts)

class HuggingFaceEmbedder(BaseEmbedder):
    """Embeds text via a local sentence-transformers model."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", device: str = "cpu"):
        if SentenceTransformer is None:
            raise RuntimeError(
                "sentence-transformers is required for Hugging Face embeddings. "
                "Install it in the project venv with: python -m pip install sentence-transformers"
            )
        self.model_name = model_name
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)
        print(f"[EMBED] ✓ Loaded Hugging Face embedding model: {model_name} on {device}")

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        formatted_texts = self._format_texts(texts, prefix="passage: ")
        embeddings = self.model.encode(
            formatted_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 50,
        )
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr

    def embed_query(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        embeddings = self.model.encode(
            self._format_texts(texts, prefix="query: "),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr

    def _format_texts(self, texts: list[str], prefix: str) -> list[str]:
        if self.model_name.startswith("intfloat/e5"):
            return [prefix + text for text in texts]
        return texts


def build_embedder(settings: Settings) -> BaseEmbedder:
    provider = settings.embedding_provider.strip().lower()

    if provider in {"hf", "huggingface", "sentence_transformers", "transformers", "sentence-transformers", "local", "default"}:
        return HuggingFaceEmbedder(
            model_name=settings.hf_embed_model,
            device=settings.hf_embed_device,
        )

    raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {settings.embedding_provider}")
