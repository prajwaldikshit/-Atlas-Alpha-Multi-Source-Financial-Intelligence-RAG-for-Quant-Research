"""
Time-Aware Retrieval
Applies recency weighting to search results for financial relevance.
"""

from datetime import datetime, timedelta
from typing import Optional
from loguru import logger
from retrieval.hybrid_search import SearchResult


class TimeWeightedRetrieval:
    """Applies time-based weighting to prioritize recent financial data."""

    def __init__(self, config: dict):
        self.recent_weight = config.get("recent_weight", 1.5)
        self.older_weight = config.get("older_weight", 0.7)
        self.recency_days = config.get("recency_days", 90)

    def apply_time_weights(
        self,
        results: list[SearchResult],
        reference_date: Optional[datetime] = None,
    ) -> list[SearchResult]:
        """Apply time-decay weighting to search results."""
        if not results:
            return []

        ref = reference_date or datetime.now()

        for result in results:
            doc_date = self._parse_date(result.metadata.get("date", ""))
            if doc_date is None:
                weight = 1.0
            else:
                days_old = (ref - doc_date).days
                weight = self._compute_weight(days_old)

            result.score *= weight
            result.metadata["time_weight"] = weight
            result.metadata["days_old"] = (ref - doc_date).days if doc_date else None

        reweighted = sorted(results, key=lambda r: r.score, reverse=True)
        return reweighted

    def _compute_weight(self, days_old: int) -> float:
        """Compute time-decay weight based on document age."""
        if days_old <= 7:
            return self.recent_weight * 1.2  # very recent boost
        elif days_old <= 30:
            return self.recent_weight
        elif days_old <= self.recency_days:
            # Linear decay from recent_weight to 1.0
            progress = (days_old - 30) / (self.recency_days - 30)
            return self.recent_weight - progress * (self.recent_weight - 1.0)
        elif days_old <= 365:
            return self.older_weight
        else:
            return self.older_weight * 0.5

    def _parse_date(self, date_str: str) -> Optional[datetime]:
        if not date_str:
            return None
        formats = ["%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%m/%d/%Y"]
        for fmt in formats:
            try:
                return datetime.strptime(date_str[:len(fmt.replace("%", "0"))], fmt)
            except (ValueError, IndexError):
                continue
        try:
            return datetime.fromisoformat(date_str.replace("Z", "+00:00")).replace(tzinfo=None)
        except Exception:
            return None

    def filter_by_date_range(
        self,
        results: list[SearchResult],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> list[SearchResult]:
        """Filter results to a specific date range."""
        filtered = []
        start = self._parse_date(start_date) if start_date else None
        end = self._parse_date(end_date) if end_date else None

        for r in results:
            doc_date = self._parse_date(r.metadata.get("date", ""))
            if doc_date is None:
                filtered.append(r)
                continue
            if start and doc_date < start:
                continue
            if end and doc_date > end:
                continue
            filtered.append(r)

        return filtered