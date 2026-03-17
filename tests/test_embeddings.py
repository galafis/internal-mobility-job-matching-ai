"""Tests for the embedding engine."""

from __future__ import annotations

import numpy as np

from src.matching.embeddings import EmbeddingEngine


class TestEmbeddingEngine:
    """Tests for EmbeddingEngine (TF-IDF mode)."""

    def test_init_tfidf_mode(self) -> None:
        engine = EmbeddingEngine(use_transformer=False)
        assert not engine.use_transformer

    def test_encode_returns_ndarray(self) -> None:
        engine = EmbeddingEngine(use_transformer=False)
        texts = ["Python developer with ML experience", "Java backend engineer"]
        result = engine.encode(texts)
        assert isinstance(result, np.ndarray)
        assert result.shape[0] == 2

    def test_encode_consistent_dimensions(self) -> None:
        engine = EmbeddingEngine(use_transformer=False)
        texts = [
            "Data scientist with Python",
            "ML engineer specialising in NLP",
            "Frontend developer with React",
        ]
        result = engine.encode(texts)
        assert result.shape[0] == 3
        assert result.shape[1] > 0

    def test_fit_tfidf_then_encode(self) -> None:
        engine = EmbeddingEngine(use_transformer=False)
        corpus = [
            "Python machine learning data analysis",
            "Java spring boot microservices",
            "React TypeScript frontend development",
        ]
        engine.fit_tfidf(corpus)
        result = engine.encode(["Python data science"])
        assert isinstance(result, np.ndarray)
        assert result.shape[0] == 1

    def test_compute_similarity_shape(self) -> None:
        engine = EmbeddingEngine(use_transformer=False)
        texts_a = ["Python ML engineer", "Java developer"]
        texts_b = ["Data scientist Python", "Backend Java Spring"]
        emb_a = engine.encode(texts_a)
        # Re-init to transform with same vocabulary
        emb_b = engine._tfidf.transform(texts_b).toarray()  # type: ignore[union-attr]
        sim = EmbeddingEngine.compute_similarity(emb_a, emb_b)
        assert sim.shape == (2, 2)

    def test_similarity_range(self) -> None:
        engine = EmbeddingEngine(use_transformer=False)
        texts = ["Python developer", "Python programmer", "Java developer"]
        embeddings = engine.encode(texts)
        sim = EmbeddingEngine.compute_similarity(embeddings, embeddings)
        assert sim.min() >= -0.01  # cosine can be slightly negative with TF-IDF
        assert sim.max() <= 1.01

    def test_self_similarity_is_one(self) -> None:
        engine = EmbeddingEngine(use_transformer=False)
        texts = ["Python machine learning data science"]
        embeddings = engine.encode(texts)
        sim = EmbeddingEngine.compute_similarity(embeddings, embeddings)
        np.testing.assert_almost_equal(sim[0, 0], 1.0, decimal=5)

    def test_similar_texts_higher_score(self) -> None:
        engine = EmbeddingEngine(use_transformer=False)
        texts = [
            "Python machine learning data science",
            "Python data science machine learning",
            "Legal compliance contract management",
        ]
        embeddings = engine.encode(texts)
        sim = EmbeddingEngine.compute_similarity(embeddings, embeddings)
        # Texts 0 and 1 should be more similar than 0 and 2
        assert sim[0, 1] > sim[0, 2]
