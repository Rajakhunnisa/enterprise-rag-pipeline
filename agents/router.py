"""
agents/router.py
Classifies incoming queries to route them appropriately.
Types: factual | analytical | summarization | comparison | unknown
"""

import logging
from openai import OpenAI

logger = logging.getLogger("RAG.Router")

ROUTER_PROMPT = """Classify the following query into exactly one category:
- factual: direct fact lookup
- analytical: requires reasoning over multiple facts
- summarization: asks to summarize content
- comparison: compares multiple items
- unknown: cannot determine

Query: {query}
Category (one word only):"""


class RouterAgent:
    def __init__(self, config):
        self.client = OpenAI(api_key=config.openai_api_key)
        self.model = config.gpt_model

    def classify(self, query: str) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": ROUTER_PROMPT.format(query=query)}],
                max_tokens=10,
                temperature=0
            )
            label = response.choices[0].message.content.strip().lower()
            valid = {"factual", "analytical", "summarization", "comparison"}
            return label if label in valid else "unknown"
        except Exception as e:
            logger.error(f"Router error: {e}")
            return "unknown"
