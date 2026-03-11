"""
Multi-Hop Retriever
Performs iterative retrieval to gather evidence from multiple sources.
"""

from typing import Optional
from dataclasses import dataclass, field
from loguru import logger

from retrieval.hybrid_search import HybridSearchEngine, SearchResult
from retrieval.reranker import CrossEncoderReranker
from retrieval.time_weighting import TimeWeightedRetrieval
from embeddings.embedder import EmbeddingPipeline


@dataclass
class RetrievalContext:
    """Accumulated context from multi-hop retrieval."""
    query: str
    hops: list[dict] = field(default_factory=list)
    all_results: list[SearchResult] = field(default_factory=list)
    evidence_sources: list[str] = field(default_factory=list)

    @property
    def combined_context(self) -> str:
        seen = set()
        texts = []
        for r in self.all_results:
            if r.chunk_id not in seen:
                seen.add(r.chunk_id)
                source = r.metadata.get("source", "unknown")
                date = r.metadata.get("date", "")
                company = r.metadata.get("company", "")
                header = f"[{source} | {company} | {date}]"
                texts.append(f"{header}\n{r.text}")
        return "\n\n---\n\n".join(texts)

    @property
    def source_summary(self) -> dict:
        sources = {}
        for r in self.all_results:
            src = r.metadata.get("source", "unknown")
            sources[src] = sources.get(src, 0) + 1
        return sources


class MultiHopRetriever:
    """Iteratively retrieves and refines evidence across multiple sources."""

    def __init__(
        self,
        search_engine: HybridSearchEngine,
        embedding_pipeline: EmbeddingPipeline,
        reranker: CrossEncoderReranker,
        time_weighter: TimeWeightedRetrieval,
        config: dict,
    ):
        self.search = search_engine
        self.embedder = embedding_pipeline
        self.reranker = reranker
        self.time_weighter = time_weighter
        self.max_hops = config.get("max_hops", 3)
        self.min_relevance = config.get("min_relevance_score", 0.3)
        self.results_per_hop = config.get("top_k", 10)

    def retrieve(
        self,
        query: str,
        metadata_filter: Optional[dict] = None,
        max_hops: Optional[int] = None,
    ) -> RetrievalContext:
        """Perform multi-hop retrieval for a financial query."""
        hops = max_hops or self.max_hops
        context = RetrievalContext(query=query)
        current_query = query
        seen_ids: set[str] = set()

        for hop in range(hops):
            logger.info(f"Hop {hop + 1}/{hops}: '{current_query[:80]}...'")

            query_emb = self.embedder.embed_query(current_query)
            results = self.search.search(
                query_embedding=query_emb,
                query_text=current_query,
                top_k=self.results_per_hop * 2,
                metadata_filter=metadata_filter,
            )

            # Rerank
            results = self.reranker.rerank(current_query, results, top_n=self.results_per_hop)
            # Time-weight
            results = self.time_weighter.apply_time_weights(results)

            # Filter already-seen and low-relevance
            new_results = []
            for r in results:
                if r.chunk_id not in seen_ids and r.score >= self.min_relevance:
                    new_results.append(r)
                    seen_ids.add(r.chunk_id)

            if not new_results:
                logger.info(f"No new results at hop {hop + 1}, stopping.")
                break

            context.all_results.extend(new_results)
            context.hops.append({
                "hop": hop + 1,
                "query": current_query,
                "num_results": len(new_results),
                "sources": list({r.metadata.get("source", "") for r in new_results}),
            })

            # Generate follow-up query from gaps
            if hop < hops - 1:
                current_query = self._generate_followup(query, new_results, hop)

        logger.info(
            f"Multi-hop complete: {len(context.all_results)} results "
            f"across {len(context.hops)} hops"
        )
        return context

    def _generate_followup(
        self, original_query: str, results: list[SearchResult], hop: int
    ) -> str:
        """Generate a follow-up query to fill evidence gaps."""
        sources_found = {r.metadata.get("document_type", "") for r in results}
        all_types = {"earnings_call", "sec_filing", "news", "macro_report"}
        missing = all_types - sources_found

        if "macro_report" in missing:
            return f"{original_query} macroeconomic data indicators"
        elif "news" in missing:
            return f"{original_query} recent news developments"
        elif "earnings_call" in missing:
            return f"{original_query} earnings call commentary"
        else:
            topics = set()
            for r in results:
                topics.update(r.metadata.get("topics", []))
            if topics:
                return f"{original_query} {' '.join(list(topics)[:3])}"
            return original_query