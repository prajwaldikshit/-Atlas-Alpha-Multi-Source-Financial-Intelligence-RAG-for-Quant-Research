"""
Smart Document Chunking
Semantic chunking strategies for financial documents.
"""

import re
from dataclasses import dataclass, field
from typing import Optional
from loguru import logger

try:
    import tiktoken
    _tokenizer = tiktoken.get_encoding("cl100k_base")
except Exception:
    _tokenizer = None


@dataclass
class DocumentChunk:
    """A single chunk of a financial document."""
    chunk_id: str
    text: str
    token_count: int
    metadata: dict = field(default_factory=dict)


def count_tokens(text: str) -> int:
    """Count tokens using tiktoken or fallback to word estimate."""
    if _tokenizer:
        return len(_tokenizer.encode(text))
    return len(text.split()) * 4 // 3  # rough estimate


class FinancialChunker:
    """Semantic chunking engine for financial documents."""

    def __init__(self, config: dict):
        self.min_tokens = config.get("min_tokens", 300)
        self.max_tokens = config.get("max_tokens", 800)
        self.overlap_tokens = config.get("overlap_tokens", 50)

    def chunk_document(
        self,
        text: str,
        doc_type: str,
        base_metadata: Optional[dict] = None,
    ) -> list[DocumentChunk]:
        """Route to appropriate chunking strategy."""
        if base_metadata is None:
            base_metadata = {}

        if doc_type == "earnings_call":
            return self._chunk_earnings_call(text, base_metadata)
        elif doc_type in ("10-K", "10-Q", "sec_filing"):
            return self._chunk_sec_filing(text, base_metadata)
        elif doc_type == "news":
            return self._chunk_news(text, base_metadata)
        else:
            return self._chunk_recursive(text, base_metadata)

    # ── Earnings Call Chunking ──────────────────────────────────────

    def _chunk_earnings_call(self, text: str, meta: dict) -> list[DocumentChunk]:
        """Chunk earnings calls by speaker sections and Q&A."""
        chunks = []
        sections = self._split_earnings_sections(text)

        for i, (section_name, section_text) in enumerate(sections):
            section_meta = {**meta, "section": section_name, "doc_type": "earnings_call"}

            if count_tokens(section_text) <= self.max_tokens:
                chunks.append(DocumentChunk(
                    chunk_id=f"{meta.get('ticker', 'UNK')}_{meta.get('quarter', '')}_{i:03d}",
                    text=section_text.strip(),
                    token_count=count_tokens(section_text),
                    metadata=section_meta,
                ))
            else:
                sub_chunks = self._split_by_size(section_text, section_meta, prefix=f"{i:03d}")
                chunks.extend(sub_chunks)

        logger.info(f"Earnings call → {len(chunks)} chunks")
        return chunks

    def _split_earnings_sections(self, text: str) -> list[tuple[str, str]]:
        """Split earnings call into named sections."""
        section_patterns = [
            (r"(?i)(operator|moderator)[\s:]+", "operator_intro"),
            (r"(?i)(ceo|chief executive|president)[\s\w]*:", "ceo_remarks"),
            (r"(?i)(cfo|chief financial|finance)[\s\w]*:", "cfo_remarks"),
            (r"(?i)(question|q\s*&\s*a|q&a)", "analyst_qa"),
            (r"(?i)(guidance|outlook|forward)", "guidance"),
        ]

        positions = []
        for pattern, name in section_patterns:
            match = re.search(pattern, text)
            if match:
                positions.append((match.start(), name))

        if not positions:
            return [("full_transcript", text)]

        positions.sort(key=lambda x: x[0])
        sections = []
        for i, (pos, name) in enumerate(positions):
            end = positions[i + 1][0] if i + 1 < len(positions) else len(text)
            section_text = text[pos:end]
            if section_text.strip():
                sections.append((name, section_text))

        return sections

    # ── SEC Filing Chunking ─────────────────────────────────────────

    def _chunk_sec_filing(self, text: str, meta: dict) -> list[DocumentChunk]:
        """Chunk SEC filings by Item sections."""
        chunks = []
        item_pattern = re.compile(
            r"(?i)(Item\s+\d+[A-Za-z]?\.?\s*[-–]?\s*[A-Za-z\s']+)"
        )

        splits = item_pattern.split(text)
        section_name = "preamble"

        for i, segment in enumerate(splits):
            if item_pattern.match(segment):
                section_name = segment.strip()
                continue

            if not segment.strip():
                continue

            section_meta = {**meta, "section": section_name, "doc_type": "sec_filing"}

            if count_tokens(segment) <= self.max_tokens:
                chunks.append(DocumentChunk(
                    chunk_id=f"{meta.get('ticker', 'UNK')}_sec_{i:03d}",
                    text=segment.strip(),
                    token_count=count_tokens(segment),
                    metadata=section_meta,
                ))
            else:
                sub_chunks = self._split_by_size(segment, section_meta, prefix=f"sec_{i:03d}")
                chunks.extend(sub_chunks)

        logger.info(f"SEC filing → {len(chunks)} chunks")
        return chunks

    # ── News Chunking ───────────────────────────────────────────────

    def _chunk_news(self, text: str, meta: dict) -> list[DocumentChunk]:
        """Chunk news articles by paragraphs, merging small ones."""
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks = []
        buffer = ""
        buffer_tokens = 0

        news_meta = {**meta, "doc_type": "news"}

        for para in paragraphs:
            para_tokens = count_tokens(para)

            if buffer_tokens + para_tokens <= self.max_tokens:
                buffer += ("\n\n" + para) if buffer else para
                buffer_tokens += para_tokens
            else:
                if buffer and buffer_tokens >= self.min_tokens:
                    chunks.append(DocumentChunk(
                        chunk_id=f"news_{len(chunks):03d}",
                        text=buffer,
                        token_count=buffer_tokens,
                        metadata=news_meta,
                    ))
                elif buffer:
                    buffer += "\n\n" + para
                    buffer_tokens += para_tokens
                    continue
                buffer = para
                buffer_tokens = para_tokens

        if buffer:
            chunks.append(DocumentChunk(
                chunk_id=f"news_{len(chunks):03d}",
                text=buffer,
                token_count=buffer_tokens,
                metadata=news_meta,
            ))

        return chunks

    # ── Generic Recursive Chunking ──────────────────────────────────

    def _chunk_recursive(self, text: str, meta: dict) -> list[DocumentChunk]:
        """Fallback recursive chunking strategy."""
        return self._split_by_size(text, meta, prefix="chunk")

    def _split_by_size(
        self, text: str, meta: dict, prefix: str = "chunk"
    ) -> list[DocumentChunk]:
        """Split text into chunks by token size with overlap."""
        sentences = re.split(r"(?<=[.!?])\s+", text)
        chunks = []
        current_text = ""
        current_tokens = 0

        for sentence in sentences:
            sent_tokens = count_tokens(sentence)

            if current_tokens + sent_tokens > self.max_tokens and current_text:
                chunks.append(DocumentChunk(
                    chunk_id=f"{prefix}_{len(chunks):03d}",
                    text=current_text.strip(),
                    token_count=current_tokens,
                    metadata=meta,
                ))
                # Overlap: keep last portion
                overlap_text = current_text.split(".")[-2] + "." if "." in current_text else ""
                current_text = overlap_text + " " + sentence
                current_tokens = count_tokens(current_text)
            else:
                current_text += " " + sentence
                current_tokens += sent_tokens

        if current_text.strip():
            chunks.append(DocumentChunk(
                chunk_id=f"{prefix}_{len(chunks):03d}",
                text=current_text.strip(),
                token_count=current_tokens,
                metadata=meta,
            ))

        return chunks