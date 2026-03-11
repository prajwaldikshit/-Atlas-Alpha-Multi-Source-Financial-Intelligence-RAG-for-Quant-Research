# Atlas Alpha: Multi-Source Financial Intelligence RAG for Quant Research

Atlas Alpha is an AI-powered research system used by hedge fund analysts to detect hidden macroeconomic signals and generate trade hypotheses from large-scale financial documents and market data.

## Problem Statement

Hedge fund analysts must analyze massive volumes of financial information daily — earnings transcripts, regulatory filings, central bank reports, macroeconomic indicators, market data, and news. The challenge is not just retrieving documents, but **connecting signals across multiple sources and time periods**.

Traditional RAG systems cannot perform cross-document financial reasoning. Atlas Alpha solves this by building a multi-layer financial intelligence RAG system that:

- Integrates structured + unstructured data
- Retrieves financial signals across time
- Performs multi-hop reasoning
- Produces analyst-grade insights

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    DATA SOURCES                         │
│  SEC Filings │ Earnings Calls │ News │ Macro │ Alt Data │
└──────────────────────┬──────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────┐
│              DATA INGESTION LAYER                       │
│  sec_ingestion.py │ earnings_scraper.py │ news_pipeline │
└──────────────────────┬──────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────┐
│            DOCUMENT PROCESSING                          │
│  cleaning.py │ chunking.py │ metadata.py                │
└──────────────────────┬──────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────┐
│              EMBEDDING LAYER                            │
│  BGE-Large │ Instructor-XL │ FinBERT                    │
└──────────────────────┬──────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────┐
│             VECTOR DATABASE                             │
│  FAISS │ Chroma │ Pinecone (with metadata filters)      │
└──────────────────────┬──────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────┐
│            HYBRID RETRIEVAL                             │
│  Vector Search + BM25 + Time Weighting + Reranking      │
└──────────────────────┬──────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────┐
│           RAG ENGINE                                    │
│  Multi-Hop Retriever │ LLM Reasoning │ Insight Generator│
└──────────────────────┬──────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────┐
│              OUTPUT                                     │
│  Research Summaries │ Risk Alerts │ Trade Hypotheses     │
└─────────────────────────────────────────────────────────┘
```

## Data Sources

| Source | Examples | Purpose |
|--------|----------|---------|
| Corporate Filings | SEC 10-K, 10-Q, 8-K | Company risks, revenue, guidance |
| Earnings Calls | Quarterly transcripts, Q&A | Sentiment, supply chain, outlook |
| Financial News | Bloomberg, Reuters, CNBC | Breaking events, sentiment |
| Macro Reports | Fed statements, PMI, CPI | Macro regime changes |
| Hedge Fund Letters | Quarterly investor letters | Institutional narratives |
| Market Data | Prices, ETF flows, VIX | Price context |
| Alternative Data | Shipping, satellite, web traffic | Early signals |

## Tech Stack

- **Backend**: Python, FastAPI, LangChain / LlamaIndex
- **Embeddings**: HuggingFace, SentenceTransformers (BGE-Large, FinBERT)
- **Vector DB**: FAISS, Chroma, Pinecone
- **LLMs**: Llama 3, Mixtral, Qwen, FinGPT (via llama.cpp / GGUF)
- **Data Pipelines**: Airflow / Prefect
- **Frontend**: React / Next.js dashboard

## Setup

```bash
# Clone the repository
git clone https://github.com/your-org/atlas-alpha-rag.git
cd atlas-alpha-rag

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure
cp configs/model_config.yaml.example configs/model_config.yaml
# Edit config with your API keys and model paths

# Run the API server
python -m api.fastapi_server

# Run the dashboard
cd dashboard/react_frontend && npm install && npm run dev
```

## Example Queries

| Category | Query |
|----------|-------|
| Macro | What macro risks could affect semiconductor stocks this quarter? |
| Earnings | Summarize key risks from the latest Tesla earnings call |
| Alt Data | What signals suggest a slowdown in global shipping demand? |
| Market | Are consumer discretionary companies warning about weak demand? |
| Trade Ideas | Identify potential long opportunities in AI infrastructure companies |

## Project Structure

```
atlas-alpha-rag/
├── data_pipeline/          # Data ingestion from multiple sources
├── preprocessing/          # Document cleaning, chunking, metadata
├── embeddings/             # Embedding generation and model configs
├── retrieval/              # Hybrid search, reranking, time weighting
├── rag_engine/             # Multi-hop retrieval, LLM reasoning, insights
├── api/                    # FastAPI server
├── dashboard/              # React frontend
├── configs/                # Model and pipeline configuration
├── notebooks/              # Research experiments
└── data/                   # Raw and processed data store
```

## License

MIT