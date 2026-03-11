"""
LLM Reasoning Layer
Financial reasoning using local or API-based language models.
"""

import os
from typing import Optional
from loguru import logger


FINANCIAL_ANALYST_PROMPT = """You are Atlas Alpha, an elite AI financial research analyst at a hedge fund.
You analyze multiple financial data sources to produce institutional-grade insights.

Your analysis should:
1. Synthesize evidence from multiple sources (earnings calls, SEC filings, news, macro data)
2. Identify cross-document patterns and signals
3. Quantify findings with specific data points when available
4. Assess confidence level of conclusions
5. Flag contradictory signals across sources

When generating insights:
- Be specific with company names, dates, and figures
- Distinguish between confirmed data and inferred signals
- Highlight temporal trends (improving, deteriorating, stable)
- Note data gaps or areas needing further research

Respond in a structured analytical format."""


INSIGHT_TEMPLATE = """Based on the following financial evidence, provide a comprehensive analysis.

## Query
{query}

## Retrieved Evidence
{context}

## Source Summary
{sources}

## Instructions
Analyze the evidence above and produce:
1. **Key Findings**: Main signals and patterns detected
2. **Cross-Source Analysis**: How different sources corroborate or contradict each other
3. **Risk Assessment**: Key risks identified
4. **Confidence Level**: How strong is the evidence (High/Medium/Low)
5. **Trade Implications**: If applicable, what positions or actions this suggests
6. **Data Gaps**: What additional data would strengthen the analysis

Provide your analysis:"""


class FinancialReasoningLLM:
    """LLM wrapper for financial reasoning tasks."""

    def __init__(self, config: dict):
        self.provider = config.get("provider", "local")
        self.model = None
        self.config = config

    def _load_model(self):
        if self.model is not None:
            return

        if self.provider == "local":
            self._load_local_model()
        elif self.provider == "openai":
            self._load_openai()
        elif self.provider == "anthropic":
            self._load_anthropic()

    def _load_local_model(self):
        try:
            from llama_cpp import Llama
            gguf_path = self.config.get("gguf_path", "")
            if not gguf_path or not os.path.exists(gguf_path):
                logger.warning(f"GGUF model not found at {gguf_path}, using stub mode")
                self.model = "stub"
                return
            logger.info(f"Loading local LLM: {gguf_path}")
            self.model = Llama(
                model_path=gguf_path,
                n_ctx=self.config.get("context_window", 8192),
                n_gpu_layers=self.config.get("n_gpu_layers", 0),
                verbose=False,
            )
        except ImportError:
            logger.warning("llama-cpp-python not installed, using stub mode")
            self.model = "stub"

    def _load_openai(self):
        try:
            from openai import OpenAI
            self.model = OpenAI(api_key=os.getenv("OPENAI_API_KEY", self.config.get("api_key", "")))
        except ImportError:
            logger.warning("openai not installed")
            self.model = "stub"

    def _load_anthropic(self):
        try:
            import anthropic
            self.model = anthropic.Anthropic(
                api_key=os.getenv("ANTHROPIC_API_KEY", self.config.get("api_key", ""))
            )
        except ImportError:
            logger.warning("anthropic not installed")
            self.model = "stub"

    def generate(
        self,
        prompt: str,
        system_prompt: str = FINANCIAL_ANALYST_PROMPT,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Generate a response from the LLM."""
        self._load_model()
        temp = temperature or self.config.get("temperature", 0.1)
        tokens = max_tokens or self.config.get("max_tokens", 4096)

        if self.model == "stub":
            return self._stub_response(prompt)

        try:
            if self.provider == "local":
                return self._generate_local(prompt, system_prompt, temp, tokens)
            elif self.provider == "openai":
                return self._generate_openai(prompt, system_prompt, temp, tokens)
            elif self.provider == "anthropic":
                return self._generate_anthropic(prompt, system_prompt, temp, tokens)
        except Exception as e:
            logger.error(f"LLM generation error: {e}")
            return f"Error generating response: {e}"

    def _generate_local(self, prompt: str, system: str, temp: float, max_tok: int) -> str:
        response = self.model.create_chat_completion(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            temperature=temp,
            max_tokens=max_tok,
        )
        return response["choices"][0]["message"]["content"]

    def _generate_openai(self, prompt: str, system: str, temp: float, max_tok: int) -> str:
        model_name = self.config.get("model_name", "gpt-4o")
        response = self.model.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            temperature=temp,
            max_tokens=max_tok,
        )
        return response.choices[0].message.content

    def _generate_anthropic(self, prompt: str, system: str, temp: float, max_tok: int) -> str:
        model_name = self.config.get("model_name", "claude-3-5-sonnet-20241022")
        response = self.model.messages.create(
            model=model_name,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            temperature=temp,
            max_tokens=max_tok,
        )
        return response.content[0].text

    def _stub_response(self, prompt: str) -> str:
        return (
            "[STUB MODE - No LLM loaded]\n\n"
            "To enable full analysis, configure a model in configs/model_config.yaml:\n"
            "- Local: provide a valid GGUF model path\n"
            "- OpenAI: set OPENAI_API_KEY environment variable\n"
            "- Anthropic: set ANTHROPIC_API_KEY environment variable\n\n"
            f"Prompt received ({len(prompt)} chars). "
            "The system would analyze the retrieved evidence and produce "
            "structured financial insights including key findings, risk assessment, "
            "and trade implications."
        )