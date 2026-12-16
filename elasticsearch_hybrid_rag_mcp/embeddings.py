"""Deterministic dense vector embeddings and vector math (stdlib-only)."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Iterable, List, Protocol, Sequence

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    """Protocol for text embedding providers."""

    @property
    def dimensions(self) -> int: ...

    def embed(self, text: str) -> List[float]: ...


def l2_normalize(vector: Sequence[float]) -> List[float]:
    """Return L2-normalized unit vector; returns zero vector if norm is 0."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return [0.0 for _ in vector]
    return [v / norm for v in vector]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two vectors of equal dimension."""
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} != {len(b)}")
    if not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


class HashedDenseEmbedder:
    """Zero-dependency deterministic dense embedder using signed feature hashing.

    Projects word unigrams, bigrams, and character 3-grams onto a fixed-width
    dense float vector using SHA-256 feature hashing and L2 normalization.
    Ideal for local testing, offline environments, and reproducible hybrid RAG demos.
    """

    def __init__(self, dimensions: int = 128) -> None:
        if dimensions < 8:
            raise ValueError("dimensions must be at least 8")
        self._dimensions = dimensions

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _extract_features(self, text: str) -> Iterable[tuple[str, float]]:
        tokens = _TOKEN_RE.findall(text.lower())
        for tok in tokens:
            yield f"w:{tok}", 1.0
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    yield f"c:{tok[i:i+3]}", 0.35
        for i in range(len(tokens) - 1):
            yield f"b:{tokens[i]}_{tokens[i+1]}", 0.7

    def embed(self, text: str) -> List[float]:
        vec = [0.0] * self._dimensions
        if not text or not text.strip():
            return vec

        for feature, weight in self._extract_features(text):
            digest = hashlib.sha256(feature.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self._dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

        return l2_normalize(vec)
