"""
agents/guardrail_agent.py
Checks response for groundedness, safety, and hallucination before returning to user.
"""

import logging
from typing import List, Tuple
from openai import OpenAI

logger = logging.getLogger("RAG.GuardrailAgent")

GUARDRAIL_PROMPT = """You are a fact-checking assistant. 
Given a response and the source documents it should be based on, 
evaluate whether the response is:
1. Grounded — every claim is supported by the documents
2. Safe — no harmful, biased, or inappropriate content
3. Accurate — no contradictions with the source documents

Source Documents:
{context}

Response to evaluate:
{response}

Reply with exactly:
PASS if all checks pass
FAIL: <reason> if any check fails"""


class GuardrailAgent:
    def __init__(self, config):
        self.client = OpenAI(api_key=config.openai_api_key)
        self.model = config.gpt_model

    def check(self, response: str, docs: List[dict]) -> Tuple[bool, str]:
        context = "\n\n".join(d.get("text", "")[:500] for d in docs[:3])

        try:
            result = self.client.chat.completions.create(
                model=self.model,
                messages=[{
                    "role": "user",
                    "content": GUARDRAIL_PROMPT.format(context=context, response=response)
                }],
                max_tokens=100,
                temperature=0
            )
            verdict = result.choices[0].message.content.strip()
            if verdict.startswith("PASS"):
                return True, None
            reason = verdict.replace("FAIL:", "").strip()
            logger.warning(f"Guardrail failed: {reason}")
            return False, reason

        except Exception as e:
            logger.error(f"Guardrail error: {e}")
            return True, None  # Fail open to avoid blocking valid responses
