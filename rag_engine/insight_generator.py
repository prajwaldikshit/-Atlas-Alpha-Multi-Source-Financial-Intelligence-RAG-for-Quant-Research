"""
Insight Generator
Produces analyst-grade financial insights from retrieved evidence.
"""

from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional
from loguru import logger

from rag_engine.multi_hop_retriever import MultiHopRetriever, RetrievalContext
from rag_engine.reasoning_llm import FinancialReasoningLLM, INSIGHT_TEMPLATE


@dataclass
class FinancialInsight:
    """Structured financial insight output."""
    query: str
    analysis: str
    signal: str = ""
    evidence: list[dict] = field(default_factory=list)
    confidence: str = "Medium"
    sources_used: dict = field(default_factory=dict)
    generated_at: str = ""
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "signal": self.signal,
            "analysis": self.analysis,
            "evidence": self.evidence,
            "confidence": self.confidence,
            "sources_used": self.sources_used,
            "generated_at": self.generated_at,
            "metadata": self.metadata,
        }


class InsightGenerator:
    """Generates structured financial insights using retrieval + LLM."""

    INSIGHT_TYPES = {
        "research_summary": "Provide a comprehensive research summary.",
        "risk_alert": "Identify and assess key risks. Format as a risk alert.",
        "trade_hypothesis": "Generate a trade hypothesis with entry rationale and risk factors.",
        "macro_brief": "Summarize the macroeconomic outlook and key indicators.",
        "sector_outlook": "Analyze sector trends and provide a forward outlook.",
        "earnings_analysis": "Analyze earnings data for key signals and surprises.",
    }

    def __init__(self, retriever: MultiHopRetriever, llm: FinancialReasoningLLM):
        self.retriever = retriever
        self.llm = llm

    def generate_insight(
        self,
        query: str,
        insight_type: str = "research_summary",
        metadata_filter: Optional[dict] = None,
        max_hops: int = 3,
    ) -> FinancialInsight:
        """Full pipeline: retrieve evidence → reason → generate insight."""
        logger.info(f"Generating {insight_type} for: '{query[:80]}'")

        # Step 1: Multi-hop retrieval
        context = self.retriever.retrieve(
            query=query,
            metadata_filter=metadata_filter,
            max_hops=max_hops,
        )

        # Step 2: Build prompt
        type_instruction = self.INSIGHT_TYPES.get(insight_type, "")
        sources_str = "\n".join(
            f"- {src}: {count} chunks" for src, count in context.source_summary.items()
        )

        prompt = INSIGHT_TEMPLATE.format(
            query=query,
            context=context.combined_context[:12000],  # cap context length
            sources=sources_str,
        )
        if type_instruction:
            prompt += f"\n\nSpecific instruction: {type_instruction}"

        # Step 3: LLM generation
        analysis = self.llm.generate(prompt)

        # Step 4: Extract signal summary (first line or paragraph)
        signal = self._extract_signal(analysis)

        # Step 5: Build evidence list
        evidence = []
        for r in context.all_results[:10]:
            evidence.append({
                "chunk_id": r.chunk_id,
                "source": r.metadata.get("source", ""),
                "company": r.metadata.get("company", ""),
                "date": r.metadata.get("date", ""),
                "relevance_score": round(r.score, 3),
                "snippet": r.text[:200] + "..." if len(r.text) > 200 else r.text,
            })

        # Step 6: Estimate confidence
        confidence = self._estimate_confidence(context, analysis)

        insight = FinancialInsight(
            query=query,
            analysis=analysis,
            signal=signal,
            evidence=evidence,
            confidence=confidence,
            sources_used=context.source_summary,
            generated_at=datetime.now().isoformat(),
            metadata={
                "insight_type": insight_type,
                "num_hops": len(context.hops),
                "total_chunks_retrieved": len(context.all_results),
            },
        )

        logger.info(f"Insight generated: confidence={confidence}, sources={context.source_summary}")
        return insight

    def generate_risk_alert(self, query: str, **kwargs) -> FinancialInsight:
        return self.generate_insight(query, insight_type="risk_alert", **kwargs)

    def generate_trade_idea(self, query: str, **kwargs) -> FinancialInsight:
        return self.generate_insight(query, insight_type="trade_hypothesis", **kwargs)

    def generate_macro_brief(self, query: str = "Current macroeconomic outlook", **kwargs) -> FinancialInsight:
        return self.generate_insight(query, insight_type="macro_brief", **kwargs)

    def _extract_signal(self, analysis: str) -> str:
        """Extract the key signal from the analysis."""
        lines = [l.strip() for l in analysis.split("\n") if l.strip()]
        for line in lines:
            if any(kw in line.lower() for kw in ["signal", "finding", "key"]):
                clean = line.lstrip("#*- ").strip()
                if len(clean) > 10:
                    return clean
        return lines[0][:200] if lines else ""

    def _estimate_confidence(self, context: RetrievalContext, analysis: str) -> str:
        """Estimate confidence based on evidence quality."""
        num_sources = len(context.source_summary)
        num_results = len(context.all_results)
        avg_score = (
            sum(r.score for r in context.all_results) / num_results
            if num_results > 0 else 0
        )

        if num_sources >= 3 and num_results >= 8 and avg_score > 0.6:
            return "High"
        elif num_sources >= 2 and num_results >= 4:
            return "Medium"
        else:
            return "Low"