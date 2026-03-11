"""
Metadata Extraction
Extracts and enriches document metadata for retrieval filtering.
"""

import re
from datetime import datetime
from typing import Optional
from loguru import logger


class MetadataExtractor:
    """Extracts structured metadata from financial documents."""

    SECTOR_MAP = {
        "AAPL": "technology", "MSFT": "technology", "GOOGL": "technology",
        "AMZN": "consumer_cyclical", "NVDA": "semiconductors", "META": "technology",
        "TSLA": "automotive", "JPM": "financials", "BAC": "financials",
        "GS": "financials", "WMT": "consumer_defensive", "XOM": "energy",
        "CVX": "energy", "JNJ": "healthcare", "PFE": "healthcare",
        "INTC": "semiconductors", "AMD": "semiconductors", "TSM": "semiconductors",
    }

    TOPIC_KEYWORDS = {
        "supply_chain": ["supply chain", "logistics", "shipping", "inventory", "backlog"],
        "inflation": ["inflation", "CPI", "price pressure", "cost increase", "pricing power"],
        "interest_rates": ["interest rate", "fed funds", "monetary policy", "rate hike", "rate cut"],
        "ai_ml": ["artificial intelligence", "machine learning", "AI", "neural", "LLM", "GPT"],
        "geopolitical": ["tariff", "sanction", "geopolitical", "trade war", "China"],
        "consumer_demand": ["consumer spending", "demand", "retail sales", "discretionary"],
        "earnings": ["revenue", "EPS", "earnings", "profit", "margin", "EBITDA"],
        "guidance": ["guidance", "outlook", "forecast", "expect", "anticipate"],
        "risk": ["risk", "headwind", "challenge", "uncertainty", "downturn", "recession"],
    }

    def extract(self, text: str, doc_info: dict) -> dict:
        """Extract full metadata for a document chunk."""
        metadata = {
            "company": doc_info.get("company", ""),
            "ticker": doc_info.get("ticker", ""),
            "date": doc_info.get("date", ""),
            "quarter": doc_info.get("quarter", ""),
            "source": doc_info.get("source", ""),
            "document_type": doc_info.get("document_type", ""),
            "section": doc_info.get("section", ""),
        }

        # Enrich with extracted fields
        metadata["sector"] = self._get_sector(metadata["ticker"])
        metadata["topics"] = self._extract_topics(text)
        metadata["sentiment_keywords"] = self._extract_sentiment_keywords(text)
        metadata["financial_figures"] = self._extract_figures_summary(text)
        metadata["time_references"] = self._extract_time_references(text)
        metadata["companies_mentioned"] = self._extract_company_mentions(text)

        # Compute recency score
        metadata["recency_score"] = self._compute_recency(metadata["date"])

        return metadata

    def _get_sector(self, ticker: str) -> str:
        return self.SECTOR_MAP.get(ticker.upper(), "unknown")

    def _extract_topics(self, text: str) -> list[str]:
        """Identify topics discussed in the text."""
        text_lower = text.lower()
        found = []
        for topic, keywords in self.TOPIC_KEYWORDS.items():
            if any(kw.lower() in text_lower for kw in keywords):
                found.append(topic)
        return found

    def _extract_sentiment_keywords(self, text: str) -> dict:
        """Count positive and negative financial keywords."""
        positive = [
            "growth", "strong", "exceeded", "beat", "record", "robust",
            "accelerated", "improved", "optimistic", "tailwind", "upside",
        ]
        negative = [
            "decline", "weak", "miss", "below", "deteriorat", "headwind",
            "slowdown", "risk", "uncertain", "pressure", "downturn",
        ]
        text_lower = text.lower()
        return {
            "positive_count": sum(1 for w in positive if w in text_lower),
            "negative_count": sum(1 for w in negative if w in text_lower),
        }

    def _extract_figures_summary(self, text: str) -> list[str]:
        """Extract key financial figures mentioned."""
        figures = []
        # Dollar amounts
        for m in re.finditer(r"\$[\d,.]+\s*(billion|million|B|M)?", text, re.IGNORECASE):
            figures.append(m.group(0))
        # Percentages
        for m in re.finditer(r"[\d.]+%", text):
            figures.append(m.group(0))
        return figures[:10]  # cap at 10

    def _extract_time_references(self, text: str) -> list[str]:
        """Extract temporal references."""
        refs = []
        patterns = [
            r"Q[1-4]\s*\d{4}",
            r"FY\s*\d{4}",
            r"\d{4}-\d{2}-\d{2}",
            r"(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}",
        ]
        for pat in patterns:
            for m in re.finditer(pat, text, re.IGNORECASE):
                refs.append(m.group(0))
        return list(set(refs))

    def _extract_company_mentions(self, text: str) -> list[str]:
        """Find other companies mentioned in the text."""
        companies = {
            "Apple": "AAPL", "Microsoft": "MSFT", "Google": "GOOGL",
            "Amazon": "AMZN", "NVIDIA": "NVDA", "Meta": "META",
            "Tesla": "TSLA", "Intel": "INTC", "AMD": "AMD",
            "TSMC": "TSM", "Samsung": "SMSN", "Qualcomm": "QCOM",
        }
        found = []
        for name, ticker in companies.items():
            if name in text or ticker in text:
                found.append(ticker)
        return found

    def _compute_recency(self, date_str: str) -> float:
        """Compute recency score (1.0 = today, decays over time)."""
        if not date_str:
            return 0.5
        try:
            doc_date = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
            days_old = (datetime.now() - doc_date.replace(tzinfo=None)).days
            if days_old <= 7:
                return 1.0
            elif days_old <= 30:
                return 0.9
            elif days_old <= 90:
                return 0.7
            elif days_old <= 365:
                return 0.5
            else:
                return 0.3
        except Exception:
            return 0.5