"""
evaluation/metrics.py
LLM evaluation metrics: groundedness, relevance, faithfulness, answer correctness.
Uses GPT-4o as the evaluator (LLM-as-judge pattern).
"""

import logging
from typing import List, Dict
from openai import OpenAI

logger = logging.getLogger("RAG.Evaluation")

EVAL_PROMPT = """You are an expert evaluator for RAG systems.
Score the following response on a scale of 0.0 to 1.0 for each metric.

Question: {question}
Context: {context}
Response: {response}

Score each metric:
1. Groundedness (0-1): Is every claim in the response supported by the context?
2. Relevance (0-1): Does the response directly address the question?
3. Faithfulness (0-1): Does the response avoid adding information not in context?

Reply in this exact format:
groundedness: <score>
relevance: <score>
faithfulness: <score>"""


class RAGEvaluator:
    def __init__(self, config):
        self.client = OpenAI(api_key=config.openai_api_key)
        self.model = config.gpt_model

    def evaluate(self, question: str, context: str, response: str) -> Dict[str, float]:
        try:
            result = self.client.chat.completions.create(
                model=self.model,
                messages=[{
                    "role": "user",
                    "content": EVAL_PROMPT.format(
                        question=question, context=context, response=response
                    )
                }],
                max_tokens=100,
                temperature=0
            )
            return self._parse_scores(result.choices[0].message.content)
        except Exception as e:
            logger.error(f"Evaluation error: {e}")
            return {"groundedness": 0.0, "relevance": 0.0, "faithfulness": 0.0}

    def _parse_scores(self, text: str) -> Dict[str, float]:
        scores = {}
        for line in text.strip().split("\n"):
            if ":" in line:
                key, val = line.split(":", 1)
                try:
                    scores[key.strip()] = float(val.strip())
                except ValueError:
                    pass
        return scores

    def batch_evaluate(self, samples: List[Dict]) -> Dict[str, float]:
        """Run evaluation over a batch and return average scores."""
        all_scores = []
        for sample in samples:
            scores = self.evaluate(
                sample["question"], sample["context"], sample["response"]
            )
            all_scores.append(scores)

        if not all_scores:
            return {}
        keys = all_scores[0].keys()
        return {k: sum(s.get(k, 0) for s in all_scores) / len(all_scores) for k in keys}
