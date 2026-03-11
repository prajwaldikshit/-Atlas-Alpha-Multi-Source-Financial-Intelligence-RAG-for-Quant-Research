"""
Earnings Call Transcript Scraper
Collects and processes quarterly earnings call transcripts.
"""

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field, asdict
from loguru import logger


@dataclass
class EarningsTranscript:
    """Represents a parsed earnings call transcript."""
    company: str
    ticker: str
    quarter: str  # e.g., "2025-Q1"
    date: str
    participants: list = field(default_factory=list)
    sections: dict = field(default_factory=dict)
    full_text: str = ""
    metadata: dict = field(default_factory=dict)


class EarningsTranscriptParser:
    """Parses and structures earnings call transcripts."""

    # Common section headers in earnings calls
    SECTION_PATTERNS = {
        "operator_intro": [
            r"(?i)operator[:\s]",
            r"(?i)good\s+(morning|afternoon|evening)",
            r"(?i)welcome\s+to",
        ],
        "ceo_remarks": [
            r"(?i)(chief executive|ceo|president)\s*(officer)?",
            r"(?i)opening\s+remarks",
        ],
        "cfo_remarks": [
            r"(?i)(chief financial|cfo|finance)\s*(officer)?",
            r"(?i)financial\s+(overview|review|results)",
        ],
        "qa_session": [
            r"(?i)question[s]?\s*(and|&)\s*answer",
            r"(?i)q\s*(&|and)\s*a",
            r"(?i)we\s+will\s+now\s+(take|open|begin)",
        ],
        "guidance": [
            r"(?i)guidance",
            r"(?i)outlook",
            r"(?i)forward[- ]looking",
            r"(?i)expectations?\s+for",
        ],
        "closing": [
            r"(?i)closing\s+remarks",
            r"(?i)that\s+concludes",
            r"(?i)thank\s+you\s+for\s+(joining|participating)",
        ],
    }

    def __init__(self, output_dir: str = "./data/earnings_calls"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def parse_transcript(
        self,
        raw_text: str,
        ticker: str,
        quarter: str,
        date: str,
        company: str = "",
    ) -> EarningsTranscript:
        """Parse a raw earnings call transcript into structured format."""

        # Extract participants
        participants = self._extract_participants(raw_text)

        # Identify and extract sections
        sections = self._extract_sections(raw_text)

        # Extract Q&A pairs
        if "qa_session" in sections:
            sections["qa_pairs"] = self._extract_qa_pairs(sections["qa_session"])

        transcript = EarningsTranscript(
            company=company or ticker,
            ticker=ticker.upper(),
            quarter=quarter,
            date=date,
            participants=participants,
            sections=sections,
            full_text=raw_text,
            metadata={
                "source": "earnings_transcript",
                "document_type": "earnings_call",
                "parse_date": datetime.now().isoformat(),
                "word_count": len(raw_text.split()),
                "has_qa": "qa_session" in sections,
            },
        )

        self._save_transcript(transcript)
        return transcript

    def _extract_participants(self, text: str) -> list[dict]:
        """Extract call participants and their roles."""
        participants = []
        # Look for participant listing section
        participant_section = re.search(
            r"(?i)(participants?|attendees?|presenters?)[:\s]*\n(.*?)(?=\n\n|\n[A-Z])",
            text,
            re.DOTALL,
        )

        if participant_section:
            lines = participant_section.group(2).strip().split("\n")
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                # Try to parse "Name - Title" or "Name, Title"
                match = re.match(r"(.+?)\s*[-–,]\s*(.+)", line)
                if match:
                    participants.append({
                        "name": match.group(1).strip(),
                        "role": match.group(2).strip(),
                    })
                elif line:
                    participants.append({"name": line, "role": "Unknown"})

        return participants

    def _extract_sections(self, text: str) -> dict:
        """Extract major sections from the transcript."""
        sections = {}
        text_lower = text.lower()

        # Find section boundaries
        section_positions = []
        for section_name, patterns in self.SECTION_PATTERNS.items():
            for pattern in patterns:
                matches = list(re.finditer(pattern, text))
                if matches:
                    # Use the first match
                    pos = matches[0].start()
                    section_positions.append((pos, section_name))
                    break

        # Sort by position
        section_positions.sort(key=lambda x: x[0])

        # Extract text between sections
        for i, (pos, name) in enumerate(section_positions):
            if name in sections:
                continue
            if i + 1 < len(section_positions):
                end = section_positions[i + 1][0]
            else:
                end = len(text)
            sections[name] = text[pos:end].strip()

        return sections

    def _extract_qa_pairs(self, qa_text: str) -> list[dict]:
        """Extract individual Q&A pairs from the Q&A section."""
        pairs = []

        # Split by analyst questions (typically formatted as "Analyst Name -- Firm")
        qa_pattern = re.split(
            r"\n\s*([A-Z][a-zA-Z\s]+(?:--|—|-)[\s]*[A-Za-z\s&]+)\s*\n",
            qa_text,
        )

        current_speaker = None
        current_text = []

        for segment in qa_pattern:
            segment = segment.strip()
            if not segment:
                continue

            # Check if this is a speaker identifier
            if re.match(r"[A-Z][a-zA-Z\s]+(?:--|—|-)", segment):
                if current_speaker and current_text:
                    pairs.append({
                        "speaker": current_speaker,
                        "text": " ".join(current_text),
                    })
                current_speaker = segment
                current_text = []
            else:
                current_text.append(segment)

        if current_speaker and current_text:
            pairs.append({
                "speaker": current_speaker,
                "text": " ".join(current_text),
            })

        return pairs

    def _save_transcript(self, transcript: EarningsTranscript):
        """Save transcript to disk."""
        ticker_dir = self.output_dir / transcript.ticker
        ticker_dir.mkdir(parents=True, exist_ok=True)

        filename = f"{transcript.quarter}_{transcript.date}.json"
        filepath = ticker_dir / filename

        save_data = asdict(transcript)
        # Don't save full text twice if sections cover it
        if save_data["sections"]:
            save_data["full_text"] = f"[{len(transcript.full_text)} chars - see sections]"

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(save_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved transcript: {filepath}")

    def load_from_file(self, filepath: str) -> Optional[EarningsTranscript]:
        """Load a transcript from a text file and parse it."""
        path = Path(filepath)
        if not path.exists():
            logger.error(f"File not found: {filepath}")
            return None

        with open(path, "r", encoding="utf-8") as f:
            raw_text = f.read()

        # Try to extract metadata from filename
        # Expected: TICKER_QUARTER_DATE.txt (e.g., NVDA_2025-Q1_2025-04-15.txt)
        parts = path.stem.split("_")
        ticker = parts[0] if len(parts) > 0 else "UNKNOWN"
        quarter = parts[1] if len(parts) > 1 else "UNKNOWN"
        date = parts[2] if len(parts) > 2 else datetime.now().strftime("%Y-%m-%d")

        return self.parse_transcript(raw_text, ticker, quarter, date)


class EarningsBatchProcessor:
    """Batch process multiple earnings transcripts."""

    def __init__(self, parser: EarningsTranscriptParser):
        self.parser = parser

    def process_directory(self, input_dir: str) -> list[EarningsTranscript]:
        """Process all transcript files in a directory."""
        input_path = Path(input_dir)
        transcripts = []

        for filepath in sorted(input_path.glob("**/*.txt")):
            logger.info(f"Processing: {filepath}")
            transcript = self.parser.load_from_file(str(filepath))
            if transcript:
                transcripts.append(transcript)

        logger.info(f"Processed {len(transcripts)} transcripts")
        return transcripts


if __name__ == "__main__":
    parser = EarningsTranscriptParser()

    # Example: Parse a sample transcript
    sample_text = """
    Operator: Good afternoon and welcome to NVIDIA's Q1 2025 Earnings Conference Call.

    Participants:
    Jensen Huang - Chief Executive Officer
    Colette Kress - Chief Financial Officer

    Jensen Huang - CEO Opening Remarks:
    Thank you. We had an extraordinary quarter with record revenue driven by
    unprecedented demand for accelerated computing and AI infrastructure.
    Data center revenue grew significantly as cloud providers expanded their
    AI capabilities. We're seeing strong demand across all our platforms.

    Colette Kress - CFO Financial Overview:
    Revenue for Q1 was $26 billion, up 18% sequentially and 262% year-over-year.
    Data Center revenue was $22.6 billion. Gaming revenue was $2.6 billion.
    Gross margin was 78.4%. Operating expenses were well controlled.

    Questions and Answers:

    Analyst Name -- Goldman Sachs
    Can you talk about the supply chain situation and whether you're seeing
    any constraints on your ability to meet demand?

    Jensen Huang:
    We continue to work closely with our supply chain partners. Demand remains
    very strong and we're working to increase supply. We expect supply to
    improve throughout the year.
    """

    transcript = parser.parse_transcript(
        raw_text=sample_text,
        ticker="NVDA",
        quarter="2025-Q1",
        date="2025-04-15",
        company="NVIDIA Corporation",
    )

    print(f"Parsed: {transcript.ticker} {transcript.quarter}")
    print(f"Participants: {len(transcript.participants)}")
    print(f"Sections: {list(transcript.sections.keys())}")