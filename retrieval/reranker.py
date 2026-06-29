"""
retrieval/reranker.py
Cross-encoder re-ranking using sentence-transformers.
Improves precision by scoring each (query, doc) pair jointly.
"""

import logging
from typing import List

logger = logging.getLogger("RAG.Reranker")


class CrossEncoderReranker:
    def __init__(self, config):
        self.model_name = getattr(config, "reranker_model",
                                  "cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.model = None
        self._load_model()

    def _load_model(self):
        try:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(self.model_name)
            logger.info(f"Cross-encoder loaded: {self.model_name}")
        except Exception as e:
            logger.warning(f"Cross-encoder unavailable: {e}. Skipping re-ranking.")

    def rerank(self, query: str, docs: List[dict], top_n: int = 5) -> List[dict]:
        if not self.model or not docs:
            return docs[:top_n]

        pairs = [(query, doc.get("text", "")) for doc in docs]
        scores = self.model.predict(pairs)

        scored = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
        reranked = [doc for _, doc in scored[:top_n]]
        logger.info(f"Re-ranked {len(docs)} → {len(reranked)} docs")
        return reranked
