"""
SEC Filing Ingestion Pipeline
Downloads and processes 10-K, 10-Q, and 8-K filings from SEC EDGAR.
"""

import os
import json
import time
import requests
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field, asdict
from loguru import logger
from bs4 import BeautifulSoup


@dataclass
class SECDocument:
    """Represents a parsed SEC filing document."""
    company: str
    ticker: str
    cik: str
    filing_type: str  # 10-K, 10-Q, 8-K
    filing_date: str
    accession_number: str
    content: str
    sections: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)


class SECIngestionPipeline:
    """Ingests SEC filings from EDGAR API."""

    BASE_URL = "https://efts.sec.gov/LATEST"
    FILING_URL = "https://www.sec.gov/cgi-bin/browse-edgar"
    ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data"

    def __init__(self, config: dict, output_dir: str = "./data/sec_filings"):
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.headers = {
            "User-Agent": config.get("user_agent", "AtlasAlpha research@atlasalpha.ai"),
            "Accept-Encoding": "gzip, deflate",
        }
        self.rate_limit = config.get("rate_limit", 10)
        self._last_request_time = 0

    def _rate_limit_wait(self):
        """Respect SEC EDGAR rate limits."""
        elapsed = time.time() - self._last_request_time
        min_interval = 1.0 / self.rate_limit
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)
        self._last_request_time = time.time()

    def _make_request(self, url: str, params: Optional[dict] = None) -> requests.Response:
        """Make rate-limited request to SEC."""
        self._rate_limit_wait()
        response = requests.get(url, headers=self.headers, params=params, timeout=30)
        response.raise_for_status()
        return response

    def get_company_cik(self, ticker: str) -> str:
        """Look up CIK number for a ticker symbol."""
        url = f"{self.BASE_URL}/submissions/CIK{ticker}.json"
        try:
            # Use company tickers endpoint
            tickers_url = "https://www.sec.gov/files/company_tickers.json"
            response = self._make_request(tickers_url)
            data = response.json()
            for entry in data.values():
                if entry.get("ticker", "").upper() == ticker.upper():
                    cik = str(entry["cik_str"]).zfill(10)
                    logger.info(f"Found CIK {cik} for ticker {ticker}")
                    return cik
        except Exception as e:
            logger.error(f"Error looking up CIK for {ticker}: {e}")
        return ""

    def get_filings_list(
        self,
        cik: str,
        filing_type: str = "10-K",
        num_filings: int = 10,
        start_date: Optional[str] = None,
    ) -> list[dict]:
        """Get list of filings for a company."""
        url = f"https://data.sec.gov/submissions/CIK{cik}.json"
        try:
            response = self._make_request(url)
            data = response.json()

            company_name = data.get("name", "")
            ticker = data.get("tickers", [""])[0] if data.get("tickers") else ""

            recent = data.get("filings", {}).get("recent", {})
            forms = recent.get("form", [])
            dates = recent.get("filingDate", [])
            accessions = recent.get("accessionNumber", [])
            primary_docs = recent.get("primaryDocument", [])

            filings = []
            for i, form in enumerate(forms):
                if form == filing_type:
                    filing_date = dates[i]
                    if start_date and filing_date < start_date:
                        continue
                    filings.append({
                        "company": company_name,
                        "ticker": ticker,
                        "cik": cik,
                        "filing_type": form,
                        "filing_date": filing_date,
                        "accession_number": accessions[i],
                        "primary_document": primary_docs[i],
                    })
                    if len(filings) >= num_filings:
                        break

            logger.info(f"Found {len(filings)} {filing_type} filings for CIK {cik}")
            return filings

        except Exception as e:
            logger.error(f"Error fetching filings for CIK {cik}: {e}")
            return []

    def download_filing(self, filing: dict) -> Optional[SECDocument]:
        """Download and parse a single SEC filing."""
        accession_clean = filing["accession_number"].replace("-", "")
        url = (
            f"{self.ARCHIVES_URL}/{filing['cik'].lstrip('0')}/"
            f"{accession_clean}/{filing['primary_document']}"
        )

        try:
            response = self._make_request(url)
            raw_html = response.text

            # Parse HTML content
            soup = BeautifulSoup(raw_html, "lxml")

            # Remove script and style elements
            for tag in soup(["script", "style", "meta", "link"]):
                tag.decompose()

            content = soup.get_text(separator="\n", strip=True)

            # Extract sections based on filing type
            sections = self._extract_sections(content, filing["filing_type"])

            doc = SECDocument(
                company=filing["company"],
                ticker=filing.get("ticker", ""),
                cik=filing["cik"],
                filing_type=filing["filing_type"],
                filing_date=filing["filing_date"],
                accession_number=filing["accession_number"],
                content=content,
                sections=sections,
                metadata={
                    "url": url,
                    "download_date": datetime.now().isoformat(),
                    "source": "sec_edgar",
                    "document_type": filing["filing_type"],
                },
            )

            # Save to disk
            self._save_document(doc)
            logger.info(f"Downloaded {filing['filing_type']} for {filing['company']} ({filing['filing_date']})")
            return doc

        except Exception as e:
            logger.error(f"Error downloading filing: {e}")
            return None

    def _extract_sections(self, content: str, filing_type: str) -> dict:
        """Extract key sections from filing content."""
        sections = {}

        if filing_type in ("10-K", "10-Q"):
            section_markers = {
                "risk_factors": ["Item 1A", "Risk Factors"],
                "business": ["Item 1.", "Business"],
                "md_and_a": ["Item 7", "Management's Discussion"],
                "financial_statements": ["Item 8", "Financial Statements"],
                "forward_looking": ["Forward-Looking Statements"],
            }

            for key, markers in section_markers.items():
                for marker in markers:
                    start = content.find(marker)
                    if start != -1:
                        # Extract ~5000 chars after marker
                        end = min(start + 5000, len(content))
                        sections[key] = content[start:end]
                        break

        elif filing_type == "8-K":
            section_markers = {
                "entry_into_agreement": ["Item 1.01"],
                "results_of_operations": ["Item 2.02"],
                "creation_of_obligation": ["Item 2.03"],
                "other_events": ["Item 8.01"],
            }
            for key, markers in section_markers.items():
                for marker in markers:
                    start = content.find(marker)
                    if start != -1:
                        end = min(start + 3000, len(content))
                        sections[key] = content[start:end]
                        break

        return sections

    def _save_document(self, doc: SECDocument):
        """Save parsed document to disk as JSON."""
        ticker_dir = self.output_dir / doc.ticker.upper()
        ticker_dir.mkdir(parents=True, exist_ok=True)

        filename = f"{doc.filing_type}_{doc.filing_date}_{doc.accession_number}.json"
        filepath = ticker_dir / filename

        save_data = asdict(doc)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(save_data, f, indent=2, ensure_ascii=False)

    def ingest_company(
        self,
        ticker: str,
        filing_types: list[str] = None,
        num_filings: int = 5,
        start_date: Optional[str] = None,
    ) -> list[SECDocument]:
        """Ingest all filings for a company."""
        if filing_types is None:
            filing_types = ["10-K", "10-Q", "8-K"]

        cik = self.get_company_cik(ticker)
        if not cik:
            logger.error(f"Could not find CIK for {ticker}")
            return []

        all_docs = []
        for filing_type in filing_types:
            filings = self.get_filings_list(cik, filing_type, num_filings, start_date)
            for filing in filings:
                doc = self.download_filing(filing)
                if doc:
                    all_docs.append(doc)

        logger.info(f"Ingested {len(all_docs)} documents for {ticker}")
        return all_docs

    def ingest_watchlist(
        self,
        tickers: list[str],
        filing_types: list[str] = None,
        num_filings: int = 3,
    ) -> dict[str, list[SECDocument]]:
        """Ingest filings for a list of tickers."""
        results = {}
        for ticker in tickers:
            logger.info(f"Ingesting filings for {ticker}...")
            docs = self.ingest_company(ticker, filing_types, num_filings)
            results[ticker] = docs
        return results


if __name__ == "__main__":
    import yaml

    with open("configs/model_config.yaml") as f:
        config = yaml.safe_load(f)

    pipeline = SECIngestionPipeline(config["data_sources"]["sec_api"])

    # Example: Ingest filings for major tech companies
    watchlist = ["AAPL", "NVDA", "MSFT", "TSLA", "AMZN"]
    results = pipeline.ingest_watchlist(watchlist, num_filings=3)

    for ticker, docs in results.items():
        print(f"{ticker}: {len(docs)} documents ingested")