"""
Document Cleaning Pipeline
Standardizes and cleans financial documents for processing.
"""

import re
import unicodedata
from loguru import logger


class DocumentCleaner:
    """Cleans and standardizes financial documents."""

    NOISE_PATTERNS = [
        r"<[^>]+>",                        # HTML tags
        r"&[a-zA-Z]+;",                    # HTML entities
        r"(?:\r\n|\r|\n){3,}",             # Excessive newlines
        r"[ \t]{3,}",                       # Excessive spaces/tabs
        r"_{10,}",                          # Long underscores
        r"-{10,}",                          # Long dashes
        r"={10,}",                          # Long equals
        r"\*{5,}",                          # Long asterisks
        r"Page\s+\d+\s+of\s+\d+",          # Page numbers
        r"Table of Contents",               # TOC markers
    ]

    def __init__(self):
        self.compiled_noise = [re.compile(p) for p in self.NOISE_PATTERNS]

    def clean(self, text: str, doc_type: str = "generic") -> str:
        """Full cleaning pipeline for a document."""
        if not text:
            return ""

        text = unicodedata.normalize("NFKD", text)
        text = self._strip_html(text)
        text = self._remove_noise(text)
        text = self._normalize_whitespace(text)

        if doc_type == "sec_filing":
            text = self._clean_sec_filing(text)
        elif doc_type == "earnings_call":
            text = self._clean_earnings_call(text)
        elif doc_type == "news":
            text = self._clean_news(text)

        return text.strip()

    def _strip_html(self, text: str) -> str:
        """Remove HTML tags and entities."""
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"&nbsp;", " ", text)
        text = re.sub(r"&amp;", "&", text)
        text = re.sub(r"&lt;", "<", text)
        text = re.sub(r"&gt;", ">", text)
        text = re.sub(r"&[a-zA-Z]+;", " ", text)
        return text

    def _remove_noise(self, text: str) -> str:
        """Remove noise patterns."""
        for pattern in self.compiled_noise:
            text = pattern.sub(" ", text)
        return text

    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace while preserving paragraph breaks."""
        lines = text.split("\n")
        cleaned_lines = []
        for line in lines:
            line = re.sub(r"[ \t]+", " ", line).strip()
            cleaned_lines.append(line)
        text = "\n".join(cleaned_lines)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text

    def _clean_sec_filing(self, text: str) -> str:
        """SEC-filing-specific cleaning."""
        # Remove common SEC boilerplate
        boilerplate = [
            r"UNITED STATES\s+SECURITIES AND EXCHANGE COMMISSION.*?FORM \d+-[KQ]",
            r"Pursuant to Section 13 or 15\(d\).*?Act of 1934",
            r"Commission [Ff]ile [Nn]umber.*?\n",
        ]
        for pattern in boilerplate:
            text = re.sub(pattern, "", text, flags=re.DOTALL | re.IGNORECASE)
        return text

    def _clean_earnings_call(self, text: str) -> str:
        """Earnings-call-specific cleaning."""
        # Remove operator instructions
        text = re.sub(
            r"(?i)operator instructions.*?(?=\n[A-Z])", "", text, flags=re.DOTALL
        )
        # Remove legal disclaimers
        text = re.sub(
            r"(?i)this call (contains|includes) forward-looking.*?(?=\n\n)",
            "", text, flags=re.DOTALL,
        )
        return text

    def _clean_news(self, text: str) -> str:
        """News-article-specific cleaning."""
        # Remove common footer patterns
        text = re.sub(r"(?i)subscribe to our newsletter.*$", "", text)
        text = re.sub(r"(?i)related articles?:.*$", "", text)
        text = re.sub(r"(?i)share this article.*$", "", text)
        return text

    def extract_financial_numbers(self, text: str) -> list[dict]:
        """Extract financial figures from text."""
        numbers = []
        # Dollar amounts
        for match in re.finditer(
            r"\$\s*([\d,]+\.?\d*)\s*(million|billion|thousand|[MBK])?", text, re.IGNORECASE
        ):
            value = float(match.group(1).replace(",", ""))
            multiplier = match.group(2) or ""
            if multiplier.lower() in ("billion", "b"):
                value *= 1e9
            elif multiplier.lower() in ("million", "m"):
                value *= 1e6
            elif multiplier.lower() in ("thousand", "k"):
                value *= 1e3
            numbers.append({"value": value, "raw": match.group(0), "type": "currency"})

        # Percentages
        for match in re.finditer(r"([\d,]+\.?\d*)\s*%", text):
            numbers.append({
                "value": float(match.group(1).replace(",", "")),
                "raw": match.group(0),
                "type": "percentage",
            })

        return numbers