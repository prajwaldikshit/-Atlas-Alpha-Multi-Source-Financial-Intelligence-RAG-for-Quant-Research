"""
Embedding Model Registry
Manages multiple embedding models for financial text.
"""

from abc import ABC, abstractmethod
from typing import Optional
import numpy as np
from loguru import logger


class BaseEmbeddingModel(ABC):
    """Abstract base class for embedding models."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed a list of texts into vectors."""
        ...

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query (may use different prompt)."""
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        ...


class BGEEmbeddingModel(BaseEmbeddingModel):
    """BAAI/bge-large-en-v1.5 embedding model."""

    def __init__(self, model_name: str = "BAAI/bge-large-en-v1.5", device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.device = device
        logger.info(f"Loading embedding model: {model_name} on {device}")
        self.model = SentenceTransformer(model_name, device=device)
        self._dimension = self.model.get_sentence_embedding_dimension()

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Embed documents (no query prefix)."""
        embeddings = self.model.encode(
            texts, batch_size=batch_size, show_progress_bar=len(texts) > 100,
            normalize_embeddings=True,
        )
        return np.array(embeddings)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed query with instruction prefix for BGE models."""
        prefixed = f"Represent this sentence for searching relevant passages: {query}"
        embedding = self.model.encode([prefixed], normalize_embeddings=True)
        return np.array(embedding[0])

    @property
    def dimension(self) -> int:
        return self._dimension


class FinBERTEmbeddingModel(BaseEmbeddingModel):
    """FinBERT-based embeddings for financial sentiment context."""

    def __init__(self, model_name: str = "ProsusAI/finbert", device: str = "cpu"):
        import torch
        from transformers import AutoTokenizer, AutoModel

        self.device = device
        logger.info(f"Loading FinBERT: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.model.eval()
        self._dimension = self.model.config.hidden_size

    def _mean_pooling(self, model_output, attention_mask):
        import torch
        token_embeddings = model_output[0]
        mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * mask_expanded, 1) / torch.clamp(
            mask_expanded.sum(1), min=1e-9
        )

    def embed_texts(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        import torch
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encoded = self.tokenizer(
                batch, padding=True, truncation=True, max_length=512, return_tensors="pt"
            ).to(self.device)
            with torch.no_grad():
                output = self.model(**encoded)
            emb = self._mean_pooling(output, encoded["attention_mask"])
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            all_embeddings.append(emb.cpu().numpy())
        return np.vstack(all_embeddings)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]

    @property
    def dimension(self) -> int:
        return self._dimension


class EmbeddingModelRegistry:
    """Registry to load and manage embedding models."""

    MODELS = {
        "bge-large": BGEEmbeddingModel,
        "finbert": FinBERTEmbeddingModel,
    }

    @classmethod
    def get_model(cls, model_key: str, **kwargs) -> BaseEmbeddingModel:
        if model_key not in cls.MODELS:
            raise ValueError(f"Unknown model: {model_key}. Available: {list(cls.MODELS.keys())}")
        return cls.MODELS[model_key](**kwargs)