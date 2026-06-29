"""
agents/retrieval_agent.py
Hybrid semantic search: dense (Pinecone) + sparse (BM25) + cross-encoder re-ranking.
"""

import logging
from typing import List
from retrieval.hybrid_search import HybridSearcher
from retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger("RAG.RetrievalAgent")


class RetrievalAgent:
    def __init__(self, config):
        self.searcher = HybridSearcher(config)
        self.reranker = CrossEncoderReranker(config)
        self.top_k = config.retrieval_top_k
        self.rerank_top_n = config.rerank_top_n

    def retrieve(self, query: str, query_type: str) -> List[dict]:
        """
        1. Hybrid search: dense + sparse retrieval
        2. Merge and deduplicate results
        3. Cross-encoder re-ranking for precision
        """
        # Adjust retrieval strategy based on query type
        top_k = self.top_k * 2 if query_type == "analytical" else self.top_k

        raw_results = self.searcher.search(query, top_k=top_k)
        logger.info(f"Raw results: {len(raw_results)}")

        reranked = self.reranker.rerank(query, raw_results, top_n=self.rerank_top_n)
        logger.info(f"After re-ranking: {len(reranked)}")
        return reranked
