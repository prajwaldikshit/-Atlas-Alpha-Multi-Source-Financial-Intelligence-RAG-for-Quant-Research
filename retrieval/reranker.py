"""
Cross-Encoder Reranker
Reranks search results using a cross-encoder model for improved precision.
"""

from typing import Optional
from loguru import logger
from retrieval.hybrid_search import SearchResult


class CrossEncoderReranker:
    """Reranks results using a cross-encoder model."""

    def __init__(self, config: dict):
        self.model_name = config.get("model_name", "BAAI/bge-reranker-large")
        self.batch_size = config.get("batch_size", 16)
        self.model = None

    def _load_model(self):
        if self.model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder
            logger.info(f"Loading reranker: {self.model_name}")
            self.model = CrossEncoder(self.model_name, max_length=512)
        except ImportError:
            logger.warning("sentence-transformers not available; reranker disabled")

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_n: Optional[int] = None,
    ) -> list[SearchResult]:
        """Rerank search results using cross-encoder scores."""
        if not results:
            return []

        self._load_model()
        if self.model is None:
            return results[:top_n] if top_n else results

        pairs = [(query, r.text) for r in results]

        logger.debug(f"Reranking {len(pairs)} results...")
        scores = self.model.predict(pairs, batch_size=self.batch_size)

        for result, score in zip(results, scores):
            result.score = float(score)

        reranked = sorted(results, key=lambda r: r.score, reverse=True)

        if top_n:
            reranked = reranked[:top_n]

        return reranked