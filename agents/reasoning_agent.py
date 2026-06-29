"""
agents/reasoning_agent.py
Multi-step reasoning over retrieved documents using GPT-4o.
Implements chain-of-thought prompting with explicit reasoning steps.
"""

import logging
from typing import List, Tuple
from openai import OpenAI

logger = logging.getLogger("RAG.ReasoningAgent")

SYSTEM_PROMPT = """You are an expert research assistant. 
Answer questions using ONLY the provided context documents.
Think step by step. If the answer is not in the context, say so clearly.
Never fabricate information."""

REASONING_PROMPT = """Context Documents:
{context}

Question: {query}

Think through this step by step:
1. What key information from the documents is relevant?
2. How do these pieces connect to answer the question?
3. What is the final, grounded answer?

Format your response as:
REASONING:
<your step by step thinking>

ANSWER:
<final answer>"""


class ReasoningAgent:
    def __init__(self, config):
        self.client = OpenAI(api_key=config.openai_api_key)
        self.model = config.gpt_model
        self.max_tokens = config.max_tokens

    def reason(self, query: str, docs: List[dict]) -> Tuple[str, List[str]]:
        context = self._format_context(docs)
        prompt = REASONING_PROMPT.format(context=context, query=query)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=self.max_tokens,
                temperature=0.2
            )
            full_response = response.choices[0].message.content.strip()
            reasoning, answer = self._parse_response(full_response)
            return answer, reasoning

        except Exception as e:
            logger.error(f"Reasoning error: {e}")
            return "I encountered an error generating a response.", []

    def _format_context(self, docs: List[dict]) -> str:
        parts = []
        for i, doc in enumerate(docs, 1):
            source = doc.get("source", f"Document {i}")
            text = doc.get("text", "")
            parts.append(f"[{i}] Source: {source}\n{text}")
        return "\n\n".join(parts)

    def _parse_response(self, text: str) -> Tuple[List[str], str]:
        reasoning_steps = []
        answer = text

        if "REASONING:" in text and "ANSWER:" in text:
            parts = text.split("ANSWER:")
            reasoning_part = parts[0].replace("REASONING:", "").strip()
            answer = parts[1].strip()
            reasoning_steps = [s.strip() for s in reasoning_part.split("\n") if s.strip()]

        return reasoning_steps, answer
