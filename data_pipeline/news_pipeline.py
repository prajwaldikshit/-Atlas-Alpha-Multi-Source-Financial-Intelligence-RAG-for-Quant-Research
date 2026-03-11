"""
Financial News Pipeline
Collects and processes financial news from RSS feeds and APIs.
"""

import json
import hashlib
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field, asdict
from loguru import logger

try:
    import feedparser
except ImportError:
    feedparser = None

try:
    import aiohttp
    import asyncio
except ImportError:
    aiohttp = None

from bs4 import BeautifulSoup


@dataclass
class NewsArticle:
    """Represents a processed news article."""
    title: str
    source: str
    url: str
    published_date: str
    content: str
    summary: str = ""
    tickers: list = field(default_factory=list)
    sectors: list = field(default_factory=list)
    sentiment: Optional[float] = None
    metadata: dict = field(default_factory=dict)

    @property
    def article_id(self) -> str:
        return hashlib.md5(self.url.encode()).hexdigest()[:12]


class NewsPipeline:
    """Collects and processes financial news articles."""

    # Major financial tickers for entity detection
    MAJOR_TICKERS = {
        "AAPL": "Apple", "MSFT": "Microsoft", "GOOGL": "Google",
        "AMZN": "Amazon", "NVDA": "NVIDIA", "META": "Meta",
        "TSLA": "Tesla", "JPM": "JPMorgan", "BAC": "Bank of America",
        "GS": "Goldman Sachs", "WMT": "Walmart", "XOM": "Exxon",
        "CVX": "Chevron", "JNJ": "Johnson & Johnson", "PFE": "Pfizer",
        "INTC": "Intel", "AMD": "AMD", "TSM": "TSMC",
        "BRK": "Berkshire", "V": "Visa", "MA": "Mastercard",
    }

    SECTOR_KEYWORDS = {
        "technology": ["tech", "software", "semiconductor", "chip", "AI", "cloud"],
        "healthcare": ["pharma", "biotech", "drug", "FDA", "medical"],
        "finance": ["bank", "interest rate", "fed", "lending", "mortgage"],
        "energy": ["oil", "gas", "renewable", "solar", "wind", "crude"],
        "consumer": ["retail", "consumer", "spending", "discretionary"],
        "industrial": ["manufacturing", "PMI", "factory", "industrial"],
        "real_estate": ["housing", "real estate", "REIT", "mortgage"],
    }

    def __init__(self, config: dict, output_dir: str = "./data/news"):
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.rss_feeds = config.get("rss_feeds", [])

    def fetch_rss_articles(self, max_per_feed: int = 50) -> list[NewsArticle]:
        """Fetch articles from configured RSS feeds."""
        if feedparser is None:
            logger.error("feedparser not installed")
            return []

        all_articles = []

        for feed_url in self.rss_feeds:
            try:
                logger.info(f"Fetching RSS feed: {feed_url}")
                feed = feedparser.parse(feed_url)
                source = feed.feed.get("title", feed_url)

                for entry in feed.entries[:max_per_feed]:
                    article = self._parse_rss_entry(entry, source, feed_url)
                    if article:
                        all_articles.append(article)

                logger.info(f"Fetched {len(feed.entries[:max_per_feed])} from {source}")

            except Exception as e:
                logger.error(f"Error fetching feed {feed_url}: {e}")

        # Deduplicate
        seen_urls = set()
        unique_articles = []
        for article in all_articles:
            if article.url not in seen_urls:
                seen_urls.add(article.url)
                unique_articles.append(article)

        logger.info(f"Total unique articles: {len(unique_articles)}")
        return unique_articles

    def _parse_rss_entry(self, entry: dict, source: str, feed_url: str) -> Optional[NewsArticle]:
        """Parse a single RSS feed entry."""
        try:
            title = entry.get("title", "").strip()
            url = entry.get("link", "").strip()
            published = entry.get("published", entry.get("updated", ""))

            # Parse date
            if hasattr(entry, "published_parsed") and entry.published_parsed:
                pub_date = datetime(*entry.published_parsed[:6]).isoformat()
            else:
                pub_date = datetime.now().isoformat()

            # Get content/summary
            content = ""
            if "content" in entry:
                content = entry.content[0].get("value", "")
            summary = entry.get("summary", entry.get("description", ""))

            # Clean HTML
            if content:
                content = BeautifulSoup(content, "html.parser").get_text(strip=True)
            if summary:
                summary = BeautifulSoup(summary, "html.parser").get_text(strip=True)

            if not content:
                content = summary

            if not title or not url:
                return None

            # Detect tickers and sectors
            combined_text = f"{title} {content}"
            tickers = self._detect_tickers(combined_text)
            sectors = self._detect_sectors(combined_text)

            return NewsArticle(
                title=title,
                source=source,
                url=url,
                published_date=pub_date,
                content=content,
                summary=summary[:500] if summary else "",
                tickers=tickers,
                sectors=sectors,
                metadata={
                    "feed_url": feed_url,
                    "document_type": "news",
                    "ingestion_date": datetime.now().isoformat(),
                },
            )

        except Exception as e:
            logger.warning(f"Error parsing RSS entry: {e}")
            return None

    def _detect_tickers(self, text: str) -> list[str]:
        """Detect company tickers mentioned in text."""
        found = []
        text_upper = text.upper()

        for ticker, company in self.MAJOR_TICKERS.items():
            if ticker in text_upper or company.upper() in text_upper:
                found.append(ticker)

        return found

    def _detect_sectors(self, text: str) -> list[str]:
        """Detect sectors mentioned in text."""
        found = []
        text_lower = text.lower()

        for sector, keywords in self.SECTOR_KEYWORDS.items():
            if any(kw.lower() in text_lower for kw in keywords):
                found.append(sector)

        return found

    def save_articles(self, articles: list[NewsArticle]):
        """Save articles to disk organized by date."""
        for article in articles:
            try:
                date_str = article.published_date[:10]
                date_dir = self.output_dir / date_str
                date_dir.mkdir(parents=True, exist_ok=True)

                filename = f"{article.article_id}.json"
                filepath = date_dir / filename

                with open(filepath, "w", encoding="utf-8") as f:
                    json.dump(asdict(article), f, indent=2, ensure_ascii=False)

            except Exception as e:
                logger.error(f"Error saving article {article.title[:50]}: {e}")

        logger.info(f"Saved {len(articles)} articles")

    def run_ingestion(self, max_per_feed: int = 50) -> list[NewsArticle]:
        """Run full news ingestion pipeline."""
        logger.info("Starting news ingestion...")
        articles = self.fetch_rss_articles(max_per_feed)

        if articles:
            self.save_articles(articles)

        return articles


class MacroReportIngestion:
    """Ingest macroeconomic reports and data."""

    MACRO_SOURCES = {
        "fed_statements": {
            "url": "https://www.federalreserve.gov/newsevents/pressreleases.htm",
            "type": "central_bank",
        },
        "bls_employment": {
            "url": "https://www.bls.gov/news.release/empsit.toc.htm",
            "type": "employment",
        },
        "ism_pmi": {
            "url": "https://www.ismworld.org/supply-management-news-and-reports/",
            "type": "manufacturing",
        },
    }

    def __init__(self, output_dir: str = "./data/macro_reports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_macro_report(
        self,
        title: str,
        content: str,
        report_type: str,
        source: str,
        date: str,
    ) -> dict:
        """Save a macro report document."""
        report = {
            "title": title,
            "content": content,
            "report_type": report_type,
            "source": source,
            "date": date,
            "metadata": {
                "document_type": "macro_report",
                "ingestion_date": datetime.now().isoformat(),
            },
        }

        filename = f"{report_type}_{date}_{hashlib.md5(title.encode()).hexdigest()[:8]}.json"
        filepath = self.output_dir / filename

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved macro report: {title}")
        return report


if __name__ == "__main__":
    import yaml

    with open("configs/model_config.yaml") as f:
        config = yaml.safe_load(f)

    pipeline = NewsPipeline(config["data_sources"]["news"])
    articles = pipeline.run_ingestion()
    print(f"Ingested {len(articles)} news articles")