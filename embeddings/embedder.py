"""
Embedding Pipeline
Generates and stores embeddings for document chunks.
"""

import json
import pickle
from pathlib import Path
from typing import Optional
import numpy as np
from loguru import logger

from embeddings.embedding_models import EmbeddingModelRegistry, BaseEmbeddingModel
from preprocessing.chunking import DocumentChunk


class EmbeddingPipeline:
    """Generates embeddings for document chunks and manages the vector store."""

    def __init__(self, config: dict):
        self.config = config
        model_name = config.get("model_name", "BAAI/bge-large-en-v1.5")
        device = config.get("device", "cpu")

        # Select model based on name
        if "bge" in model_name.lower():
            self.model = EmbeddingModelRegistry.get_model(
                "bge-large", model_name=model_name, device=device
            )
        elif "finbert" in model_name.lower():
            self.model = EmbeddingModelRegistry.get_model(
                "finbert", model_name=model_name, device=device
            )
        else:
            self.model = EmbeddingModelRegistry.get_model(
                "bge-large", model_name=model_name, device=device
            )

        self.batch_size = config.get("batch_size", 32)
        logger.info(f"Embedding pipeline initialized: dim={self.model.dimension}")

    def embed_chunks(self, chunks: list[DocumentChunk]) -> tuple[np.ndarray, list[dict]]:
        """Embed a list of document chunks, returning vectors and metadata."""
        texts = [chunk.text for chunk in chunks]
        metadata_list = []

        for chunk in chunks:
            meta = {**chunk.metadata, "chunk_id": chunk.chunk_id, "token_count": chunk.token_count}
            metadata_list.append(meta)

        logger.info(f"Embedding {len(texts)} chunks...")
        embeddings = self.model.embed_texts(texts, batch_size=self.batch_size)
        logger.info(f"Generated embeddings: shape={embeddings.shape}")

        return embeddings, metadata_list

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a search query."""
        return self.model.embed_query(query)

    def save_embeddings(
        self,
        embeddings: np.ndarray,
        metadata: list[dict],
        output_dir: str = "./data/embeddings",
    ):
        """Save embeddings and metadata to disk."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        np.save(out / "vectors.npy", embeddings)
        with open(out / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2, default=str)

        logger.info(f"Saved {len(metadata)} embeddings to {output_dir}")

    def load_embeddings(
        self, input_dir: str = "./data/embeddings"
    ) -> tuple[np.ndarray, list[dict]]:
        """Load embeddings and metadata from disk."""
        inp = Path(input_dir)
        embeddings = np.load(inp / "vectors.npy")
        with open(inp / "metadata.json") as f:
            metadata = json.load(f)

        logger.info(f"Loaded {len(metadata)} embeddings from {input_dir}")
        return embeddings, metadata