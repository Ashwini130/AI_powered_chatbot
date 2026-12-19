from __future__ import annotations

import json
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from app.config import Settings


def _import_faiss() -> Any:
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError(
            "FAISS is required for the local vector store. "
            f"Current interpreter: {sys.executable}. "
            "Install dependencies in that interpreter, or run the project with "
            "`.venv\\Scripts\\python.exe`."
        ) from exc
    return faiss


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("Vectors must be a 2D array.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


class BaseVectorStore(ABC):
    @abstractmethod
    def upsert(self, vectors: np.ndarray, texts: list[str]) -> None:
        raise NotImplementedError

    @abstractmethod
    def query(self, vector: np.ndarray, top_k: int) -> list[dict]:
        raise NotImplementedError

    @property
    @abstractmethod
    def is_populated(self) -> bool:
        raise NotImplementedError

    @property
    @abstractmethod
    def item_count(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def clear(self) -> None:
        raise NotImplementedError


class FaissVectorStore(BaseVectorStore):
    """
    Saves a FAISS index to disk (.vector_cache/).
    Loads instantly on subsequent startups — no re-embedding needed.
    """

    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    DEFAULT_INDEX_FILE = PROJECT_ROOT / ".vector_cache/faiss.index"
    DEFAULT_TEXTS_FILE = PROJECT_ROOT / ".vector_cache/texts.json"

    def __init__(
        self,
        index_file: Path | None = None,
        texts_file: Path | None = None,
    ):
        self.index_file = index_file or self.DEFAULT_INDEX_FILE
        self.texts_file = texts_file or self.DEFAULT_TEXTS_FILE
        self.legacy_vectors_file = self.index_file.with_name("vectors.npy")
        self.texts: list[str] = []
        self.index: Any | None = None
        self._dimension: int | None = None
        self._faiss = _import_faiss()
        self._load_from_disk()

    def _load_from_disk(self) -> None:
        if not self.index_file.exists() or not self.texts_file.exists():
            return
        try:
            self.index = self._faiss.read_index(str(self.index_file))
            self._dimension = int(self.index.d)
            self.texts = json.loads(self.texts_file.read_text(encoding="utf-8"))
            if self.index.ntotal != len(self.texts):
                raise ValueError(
                    f"Index/text count mismatch ({self.index.ntotal} != {len(self.texts)})."
                )
            print(f"[STORE] ✓ Loaded {len(self.texts)} cached FAISS embeddings from disk")
        except Exception as exc:
            print(f"[STORE] Cache load failed: {exc} — will re-index.")
            self.clear()

    def _save_to_disk(self) -> None:
        if self.index is None:
            raise RuntimeError("Cannot save an empty FAISS index.")
        self.index_file.parent.mkdir(exist_ok=True)
        self._faiss.write_index(self.index, str(self.index_file))
        self.texts_file.write_text(
            json.dumps(self.texts, ensure_ascii=False),
            encoding="utf-8",
        )
        self.legacy_vectors_file.unlink(missing_ok=True)
        print(f"[STORE] ✓ Saved {len(self.texts)} embeddings to FAISS cache")

    def _ensure_index(self, dimension: int) -> None:
        if self.index is None:
            self.index = self._faiss.IndexFlatIP(dimension)
            self._dimension = dimension
            return
        if self._dimension != dimension:
            raise ValueError(
                f"Vector dimension mismatch: expected {self._dimension}, got {dimension}."
            )

    @property
    def is_populated(self) -> bool:
        return self.index is not None and self.index.ntotal > 0 and len(self.texts) > 0

    @property
    def item_count(self) -> int:
        return len(self.texts)

    def upsert(self, vectors: np.ndarray, texts: list[str]) -> None:
        if not texts:
            return
        if len(texts) != len(vectors):
            raise ValueError("Vector/text count mismatch during upsert.")
        normalized_vectors = _normalize_rows(vectors)
        self._ensure_index(normalized_vectors.shape[1])
        self.index.add(normalized_vectors)
        self.texts.extend(texts)
        self._save_to_disk()

    def query(self, vector: np.ndarray, top_k: int) -> list[dict]:
        if not self.is_populated:
            return []
        query_vector = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        if self._dimension != query_vector.shape[1]:
            raise ValueError(
                f"Query dimension mismatch: expected {self._dimension}, got {query_vector.shape[1]}."
            )
        normalized_query = _normalize_rows(query_vector)
        limit = min(top_k, self.item_count)
        scores, indices = self.index.search(normalized_query, limit)
        results: list[dict] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            results.append({"id": str(idx), "score": float(score), "text": self.texts[idx]})
        return results

    def clear(self) -> None:
        self.index = None
        self._dimension = None
        self.texts = []
        self.index_file.unlink(missing_ok=True)
        self.texts_file.unlink(missing_ok=True)
        self.legacy_vectors_file.unlink(missing_ok=True)
        print("[STORE] Cache cleared")


PersistentVectorStore = FaissVectorStore


def build_vector_store(settings: Settings) -> BaseVectorStore:
    provider = settings.vector_store_provider
    if provider in {"faiss", "persistent", "local"}:
        return FaissVectorStore()
    raise ValueError(f"Unsupported VECTOR_STORE provider: {provider}")
