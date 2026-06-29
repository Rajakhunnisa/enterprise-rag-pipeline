"""
retrieval/hybrid_search.py
Hybrid retrieval: dense (Pinecone embeddings) + sparse (BM25 keyword).
Results merged using Reciprocal Rank Fusion (RRF).
"""

import logging
from typing import List
from openai import OpenAI

logger = logging.getLogger("RAG.HybridSearch")


class HybridSearcher:
    def __init__(self, config):
        self.config = config
        self.client = OpenAI(api_key=config.openai_api_key)
        self.embed_model = config.embed_model
        self._init_pinecone()

    def _init_pinecone(self):
        try:
            import pinecone
            pinecone.init(api_key=self.config.pinecone_api_key,
                          environment=self.config.pinecone_env)
            self.index = pinecone.Index(self.config.pinecone_index)
            logger.info("Pinecone index connected.")
        except Exception as e:
            logger.warning(f"Pinecone init failed: {e}. Dense search unavailable.")
            self.index = None

    def _embed(self, text: str) -> List[float]:
        response = self.client.embeddings.create(
            model=self.embed_model,
            input=text
        )
        return response.data[0].embedding

    def _dense_search(self, query: str, top_k: int) -> List[dict]:
        if not self.index:
            return []
        try:
            vector = self._embed(query)
            results = self.index.query(vector=vector, top_k=top_k, include_metadata=True)
            return [
                {"id": m.id, "score": m.score,
                 "text": m.metadata.get("text", ""),
                 "source": m.metadata.get("source", ""),
                 "rank_source": "dense"}
                for m in results.matches
            ]
        except Exception as e:
            logger.error(f"Dense search error: {e}")
            return []

    def _bm25_search(self, query: str, top_k: int) -> List[dict]:
        """BM25 sparse keyword search over indexed document store."""
        try:
            from rank_bm25 import BM25Okapi
            # In production this would query a pre-built BM25 index
            # Placeholder returns empty list if no local corpus available
            logger.debug("BM25 search called (requires local corpus).")
            return []
        except ImportError:
            logger.warning("rank_bm25 not installed.")
            return []

    def _reciprocal_rank_fusion(self, dense: List[dict], sparse: List[dict],
                                 k: int = 60) -> List[dict]:
        """Merge dense + sparse results using RRF scoring."""
        scores = {}
        for rank, doc in enumerate(dense):
            did = doc["id"]
            scores[did] = scores.get(did, {"doc": doc, "score": 0})
            scores[did]["score"] += 1 / (k + rank + 1)

        for rank, doc in enumerate(sparse):
            did = doc["id"]
            scores[did] = scores.get(did, {"doc": doc, "score": 0})
            scores[did]["score"] += 1 / (k + rank + 1)

        merged = sorted(scores.values(), key=lambda x: x["score"], reverse=True)
        return [item["doc"] for item in merged]

    def search(self, query: str, top_k: int = 10) -> List[dict]:
        dense = self._dense_search(query, top_k)
        sparse = self._bm25_search(query, top_k)

        if dense and sparse:
            return self._reciprocal_rank_fusion(dense, sparse)
        return dense or sparse
