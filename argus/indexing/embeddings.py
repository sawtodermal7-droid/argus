"""Embedding generator interfaces and implementations (FastEmbed and FakeEmbedder)."""

import asyncio
import hashlib
import math
import random
import threading
from typing import Any, ClassVar, Optional, Protocol


class Embedder(Protocol):
    """Protocol for asynchronous text embedding models."""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate a list of 384-dimensional float embeddings for the input texts."""
        ...


class FastEmbedEmbedder:
    """Local, CPU-based embedding generation using fastembed (BAAI/bge-small-en-v1.5).

    Generates 384-dimensional dense vectors without requiring external API keys or GPUs.
    Executes in a worker thread (asyncio.to_thread) to avoid blocking the asyncio event loop.
    Loads the underlying TextEmbedding ONNX model once per process and caches it across calls.
    """

    _model_cache: ClassVar[dict[str, Any]] = {}
    _cache_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name

    @property
    def model(self) -> Any:
        """Lazy-load and cache the FastEmbed TextEmbedding model once per process."""
        if self.model_name not in self._model_cache:
            with self._cache_lock:
                if self.model_name not in self._model_cache:
                    from fastembed import TextEmbedding

                    self._model_cache[self.model_name] = TextEmbedding(
                        model_name=self.model_name
                    )
        return self._model_cache[self.model_name]

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        """Synchronous CPU computation of embeddings."""
        embeddings = list(self.model.embed(texts))
        return [vector.tolist() for vector in embeddings]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Asynchronously compute embeddings via thread pool."""
        if not texts:
            return []
        return await asyncio.to_thread(self._embed_sync, texts)


class FakeEmbedder:
    """Deterministic, zero-dependency embedder for isolated unit tests.

    Computes reproducible 384-float unit vectors derived from the SHA-256 hash
    of the input text.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _hash_vector(self, text: str) -> list[float]:
        """Produce a normalized 384-dimensional vector deterministically from text."""
        seed = hashlib.sha256(text.encode("utf-8")).digest()
        rng = random.Random(seed)
        raw_vec = [rng.uniform(-1.0, 1.0) for _ in range(self.dim)]

        # L2-normalize vector for cosine similarity consistency
        norm = math.sqrt(sum(x * x for x in raw_vec)) or 1.0
        return [round(x / norm, 6) for x in raw_vec]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return deterministic vectors for input texts."""
        return [self._hash_vector(t) for t in texts]
