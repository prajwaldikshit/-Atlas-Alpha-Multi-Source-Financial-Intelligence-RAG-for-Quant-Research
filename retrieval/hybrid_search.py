"""
Hybrid Search Engine
Combines vector similarity search with BM25 keyword search.
"""

import numpy as np
from typing import Optional
from dataclasses import dataclass, field
from loguru import logger

try:
    import faiss
except ImportError:
    faiss = None

from rank_bm25 import BM25Okapi


@dataclass
class SearchResult:
    """A single search result with combined score."""
    chunk_id: str
    text: str
    score: float
    vector_score: float = 0.0
    bm25_score: float = 0.0
    metadata: dict = field(default_factory=dict)


class VectorIndex:
    """FAISS-based vector index for similarity search."""

    def __init__(self, dimension: int, index_type: str = "Flat"):
        if faiss is None:
            raise ImportError("faiss-cpu required: pip install faiss-cpu")
        self.dimension = dimension
        if index_type == "IVFFlat":
            quantizer = faiss.IndexFlatIP(dimension)
            self.index = faiss.IndexIVFFlat(quantizer, dimension, 100)
            self._needs_training = True
        else:
            self.index = faiss.IndexFlatIP(dimension)
            self._needs_training = False
        self.texts: list[str] = []
        self.metadata: list[dict] = []
        self._is_trained = False

    def add(self, embeddings: np.ndarray, texts: list[str], metadata: list[dict]):
        embeddings = embeddings.astype(np.float32)
        faiss.normalize_L2(embeddings)
        if self._needs_training and not self._is_trained:
            if len(embeddings) >= 100:
                self.index.train(embeddings)
                self._is_trained = True
            else:
                self.index = faiss.IndexFlatIP(self.dimension)
                self._needs_training = False
        self.index.add(embeddings)
        self.texts.extend(texts)
        self.metadata.extend(metadata)

    def search(self, query_embedding: np.ndarray, top_k: int = 20) -> list[tuple[int, float]]:
        query = query_embedding.astype(np.float32).reshape(1, -1)
        faiss.normalize_L2(query)
        k = min(top_k, self.index.ntotal)
        if k == 0:
            return []
        scores, indices = self.index.search(query, k)
        return [(int(idx), float(sc)) for sc, idx in zip(scores[0], indices[0]) if idx >= 0]

    def save(self, path: str):
        faiss.write_index(self.index, path)

    def load(self, path: str):
        self.index = faiss.read_index(path)


class BM25Index:
    """BM25 keyword search index."""

    def __init__(self):
        self.corpus: list[list[str]] = []
        self.texts: list[str] = []
        self.metadata: list[dict] = []
        self.bm25: Optional[BM25Okapi] = None

    def add(self, texts: list[str], metadata: list[dict]):
        tokenized = [text.lower().split() for text in texts]
        self.corpus.extend(tokenized)
        self.texts.extend(texts)
        self.metadata.extend(metadata)
        self.bm25 = BM25Okapi(self.corpus)

    def search(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        if self.bm25 is None:
            return []
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in top_idx if scores[i] > 0]


class HybridSearchEngine:
    """Combines vector and BM25 search with configurable weighting."""

    def __init__(self, config: dict, dimension: int):
        self.alpha = config.get("hybrid_alpha", 0.6)
        self.beta = config.get("hybrid_beta", 0.4)
        self.top_k = config.get("top_k", 20)
        self.vector_index = VectorIndex(dimension=dimension, index_type=config.get("index_type", "Flat"))
        self.bm25_index = BM25Index()

    def add_documents(self, embeddings: np.ndarray, texts: list[str], metadata: list[dict]):
        self.vector_index.add(embeddings, texts, metadata)
        self.bm25_index.add(texts, metadata)

    def search(
        self,
        query_embedding: np.ndarray,
        query_text: str,
        top_k: Optional[int] = None,
        metadata_filter: Optional[dict] = None,
    ) -> list[SearchResult]:
        k = top_k or self.top_k

        vec_results = self.vector_index.search(query_embedding, top_k=k * 2)
        bm25_results = self.bm25_index.search(query_text, top_k=k * 2)

        vec_norm = self._normalize_scores(vec_results)
        bm25_norm = self._normalize_scores(bm25_results)

        combined: dict[int, float] = {}
        vec_raw: dict[int, float] = {}
        bm25_raw: dict[int, float] = {}

        for idx, score in vec_norm.items():
            combined[idx] = combined.get(idx, 0) + self.alpha * score
            vec_raw[idx] = score
        for idx, score in bm25_norm.items():
            combined[idx] = combined.get(idx, 0) + self.beta * score
            bm25_raw[idx] = score

        sorted_results = sorted(combined.items(), key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in sorted_results[:k]:
            meta = self.vector_index.metadata[idx] if idx < len(self.vector_index.metadata) else {}
            if metadata_filter and not self._matches_filter(meta, metadata_filter):
                continue
            text = self.vector_index.texts[idx] if idx < len(self.vector_index.texts) else ""
            results.append(SearchResult(
                chunk_id=meta.get("chunk_id", f"idx_{idx}"),
                text=text,
                score=score,
                vector_score=vec_raw.get(idx, 0),
                bm25_score=bm25_raw.get(idx, 0),
                metadata=meta,
            ))
        return results

    def _normalize_scores(self, results: list[tuple[int, float]]) -> dict[int, float]:
        if not results:
            return {}
        scores = [s for _, s in results]
        min_s, max_s = min(scores), max(scores)
        spread = max_s - min_s if max_s != min_s else 1.0
        return {idx: (s - min_s) / spread for idx, s in results}

    def _matches_filter(self, metadata: dict, filters: dict) -> bool:
        for key, value in filters.items():
            if key not in metadata:
                return False
            if isinstance(value, list):
                if metadata[key] not in value:
                    return False
            elif metadata[key] != value:
                return False
        return True