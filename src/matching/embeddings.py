"""Text embedding module for semantic similarity computation.

Uses sentence-transformers to encode employee profiles and job descriptions
into dense vectors, with a TF-IDF fallback for lightweight environments.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from loguru import logger
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class EmbeddingEngine:
    """Compute text embeddings and cosine similarity scores."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        use_transformer: bool = True,
    ) -> None:
        self.model_name = model_name
        self.use_transformer = use_transformer
        self._model: Any = None
        self._tfidf: TfidfVectorizer | None = None

        if use_transformer:
            try:
                self._load_transformer()
            except Exception:
                logger.warning(
                    "Transformer model unavailable, falling back to TF-IDF",
                )
                self.use_transformer = False

    def _load_transformer(self) -> None:
        """Load sentence-transformers model."""
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.model_name)
        logger.info("Loaded transformer model: {}", self.model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts into embeddings."""
        if self.use_transformer and self._model is not None:
            embeddings: np.ndarray = self._model.encode(
                texts,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return embeddings

        return self._encode_tfidf(texts)

    def _encode_tfidf(self, texts: list[str]) -> np.ndarray:
        """Encode texts using TF-IDF as fallback."""
        if self._tfidf is None:
            self._tfidf = TfidfVectorizer(
                max_features=500,
                stop_words="english",
                sublinear_tf=True,
            )
            matrix = self._tfidf.fit_transform(texts)
        else:
            matrix = self._tfidf.transform(texts)
        result: np.ndarray = matrix.toarray()  # type: ignore[union-attr]
        return result

    def fit_tfidf(self, corpus: list[str]) -> None:
        """Pre-fit the TF-IDF vectoriser on a corpus."""
        self._tfidf = TfidfVectorizer(
            max_features=500,
            stop_words="english",
            sublinear_tf=True,
        )
        self._tfidf.fit(corpus)
        logger.info("TF-IDF fitted on {} documents", len(corpus))

    @staticmethod
    def compute_similarity(
        query_embeddings: np.ndarray,
        candidate_embeddings: np.ndarray,
    ) -> np.ndarray:
        """Compute pairwise cosine similarity matrix."""
        result: np.ndarray = cosine_similarity(query_embeddings, candidate_embeddings)
        return result
