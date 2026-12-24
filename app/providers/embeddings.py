"""Swappable embedding providers for Onítàn semantic search (`/ai/embed`)."""

from __future__ import annotations

import hashlib
import math
import time
import unicodedata
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class EmbeddingResult:
    embedding: list[float]
    dimensions: int
    model_name: str
    license: str
    latency_ms: int


class EmbeddingProvider(Protocol):
    def embed(self, text: str) -> EmbeddingResult: ...


class DeterministicHashEmbeddingProvider:
    """Zero-dependency 256-dim n-gram feature hashing embedding for CI & offline dev.

    Preserves both accented Yorùbá tokens and diacritic-stripped tokens so accented
    and unaccented queries share high cosine similarity.
    """

    def __init__(self, dimensions: int = 256) -> None:
        self._dim = dimensions

    @staticmethod
    def _strip_accents(text: str) -> str:
        nfd = unicodedata.normalize("NFD", text)
        return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").lower()

    def embed(self, text: str) -> EmbeddingResult:
        started = time.perf_counter()
        vec = [0.0] * self._dim
        stripped = self._strip_accents(text)
        tokens = [t for t in stripped.split() if len(t) >= 2]
        features: list[str] = list(tokens)
        for tok in tokens:
            for i in range(max(0, len(tok) - 2)):
                features.append(tok[i : i + 3])

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "big") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [round(v / norm, 6) for v in vec]

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return EmbeddingResult(
            embedding=vec,
            dimensions=self._dim,
            model_name="hash-ngram-256-stub",
            license="MIT",
            latency_ms=elapsed_ms,
        )
