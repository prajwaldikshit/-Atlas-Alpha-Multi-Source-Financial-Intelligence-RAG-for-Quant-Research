"""
Atlas Alpha FastAPI Server
REST API for financial intelligence queries.
"""

import yaml
from pathlib import Path
from typing import Optional
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from loguru import logger


# ── Pydantic Models ─────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str = Field(..., description="Financial research query")
    insight_type: str = Field("research_summary")
    max_hops: int = Field(3, ge=1, le=5)
    top_k: int = Field(10, ge=1, le=50)
    filters: Optional[dict] = None


class QueryResponse(BaseModel):
    query: str
    signal: str
    analysis: str
    confidence: str
    evidence: list[dict]
    sources_used: dict
    generated_at: str
    metadata: dict


class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(20, ge=1, le=100)
    filters: Optional[dict] = None


class SearchResponse(BaseModel):
    results: list[dict]
    total: int


class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: str
    components: dict


# ── Engine Initialization ───────────────────────────────────────

def _initialize_engine(app: FastAPI):
    """Lazy-load the full RAG engine."""
    try:
        config = app.state.config

        from embeddings.embedder import EmbeddingPipeline
        from retrieval.hybrid_search import HybridSearchEngine
        from retrieval.reranker import CrossEncoderReranker
        from retrieval.time_weighting import TimeWeightedRetrieval
        from rag_engine.multi_hop_retriever import MultiHopRetriever
        from rag_engine.reasoning_llm import FinancialReasoningLLM
        from rag_engine.insight_generator import InsightGenerator

        emb_config = config.get("embedding", {})
        embedder = EmbeddingPipeline(emb_config)

        ret_config = config.get("retrieval", {})
        search_engine = HybridSearchEngine(ret_config, dimension=emb_config.get("dimension", 1024))
        reranker = CrossEncoderReranker(config.get("reranker", {}))
        time_weighter = TimeWeightedRetrieval(ret_config.get("time_decay", {}))

        retriever = MultiHopRetriever(search_engine, embedder, reranker, time_weighter, ret_config)
        llm = FinancialReasoningLLM(config.get("llm", {}))
        engine = InsightGenerator(retriever, llm)

        # Load existing embeddings if available
        emb_path = Path(config.get("vector_db", {}).get("index_path", "./data/vector_index"))
        if (emb_path / "vectors.npy").exists():
            import numpy as np
            import json
            vectors = np.load(emb_path / "vectors.npy")
            with open(emb_path / "metadata.json") as f:
                metadata = json.load(f)
            texts = [m.get("text", "") for m in metadata]
            search_engine.add_documents(vectors, texts, metadata)
            logger.info(f"Loaded {len(metadata)} vectors from index")

        app.state.engine = engine
        app.state.embedder = embedder
        app.state.search_engine = search_engine
        app.state.initialized = True
        logger.info("RAG engine initialized successfully")

    except Exception as e:
        logger.error(f"Failed to initialize engine: {e}")
        app.state.engine = None
        app.state.initialized = False


# ── App Factory ─────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title="Atlas Alpha",
        description="Multi-Source Financial Intelligence RAG API",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://localhost:8080"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    config_path = Path("configs/model_config.yaml")
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
    else:
        config = {}
        logger.warning("Config not found, using defaults")

    app.state.config = config
    app.state.initialized = False
    app.state.engine = None

    # ── Routes ───────────────────────────────────────────────

    @app.get("/health", response_model=HealthResponse)
    async def health_check():
        return HealthResponse(
            status="healthy",
            version="1.0.0",
            timestamp=datetime.now().isoformat(),
            components={
                "vector_db": "ready" if app.state.initialized else "not_loaded",
                "llm": "ready" if app.state.initialized else "not_loaded",
                "embeddings": "ready" if app.state.initialized else "not_loaded",
            },
        )

    @app.post("/api/v1/query", response_model=QueryResponse)
    async def run_query(request: QueryRequest):
        """Run a financial intelligence query through the full RAG pipeline."""
        if not app.state.initialized:
            _initialize_engine(app)
        if app.state.engine is None:
            raise HTTPException(503, "Engine not initialized. Check model config.")
        try:
            insight = app.state.engine.generate_insight(
                query=request.query,
                insight_type=request.insight_type,
                metadata_filter=request.filters,
                max_hops=request.max_hops,
            )
            return QueryResponse(**insight.to_dict())
        except Exception as e:
            logger.error(f"Query error: {e}")
            raise HTTPException(500, str(e))

    @app.post("/api/v1/search", response_model=SearchResponse)
    async def search_documents(request: SearchRequest):
        """Search the document index without LLM reasoning."""
        if not app.state.initialized:
            _initialize_engine(app)
        if app.state.engine is None:
            raise HTTPException(503, "Engine not initialized")
        try:
            query_emb = app.state.embedder.embed_query(request.query)
            results = app.state.search_engine.search(
                query_embedding=query_emb,
                query_text=request.query,
                top_k=request.top_k,
                metadata_filter=request.filters,
            )
            return SearchResponse(
                results=[
                    {
                        "chunk_id": r.chunk_id,
                        "text": r.text[:500],
                        "score": round(r.score, 4),
                        "metadata": r.metadata,
                    }
                    for r in results
                ],
                total=len(results),
            )
        except Exception as e:
            logger.error(f"Search error: {e}")
            raise HTTPException(500, str(e))

    @app.get("/api/v1/sources")
    async def list_sources():
        """List available data sources."""
        return {
            "sources": [
                {"name": "SEC Filings", "types": ["10-K", "10-Q", "8-K"]},
                {"name": "Earnings Calls", "types": ["quarterly_transcript"]},
                {"name": "Financial News", "types": ["article"]},
                {"name": "Macro Reports", "types": ["fed_statement", "pmi", "employment"]},
                {"name": "Alternative Data", "types": ["shipping", "satellite"]},
            ]
        }

    @app.get("/api/v1/insight-types")
    async def list_insight_types():
        """List available insight generation types."""
        return {
            "types": [
                {"key": "research_summary", "label": "Research Summary"},
                {"key": "risk_alert", "label": "Risk Alert"},
                {"key": "trade_hypothesis", "label": "Trade Hypothesis"},
                {"key": "macro_brief", "label": "Macro Brief"},
                {"key": "sector_outlook", "label": "Sector Outlook"},
                {"key": "earnings_analysis", "label": "Earnings Analysis"},
            ]
        }

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.fastapi_server:app", host="0.0.0.0", port=8000, reload=True)