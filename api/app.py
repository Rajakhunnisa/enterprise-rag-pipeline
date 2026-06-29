"""
api/app.py
FastAPI REST interface for the Enterprise RAG pipeline.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import logging
import time

logger = logging.getLogger("RAG.API")

app = FastAPI(
    title="Enterprise RAG Pipeline",
    description="Multi-agent RAG system with hybrid search, re-ranking, and guardrails",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)


class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 5


class QueryResponse(BaseModel):
    query: str
    response: str
    sources: List[str]
    reasoning_steps: List[str]
    guardrail_passed: bool
    latency_ms: float


class IngestRequest(BaseModel):
    texts: List[str]
    sources: List[str]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    from utils.config import get_config
    from agents.orchestrator import MultiAgentOrchestrator

    config = get_config()
    orchestrator = MultiAgentOrchestrator(config)

    start = time.time()
    try:
        result = orchestrator.run(request.query)
        latency = (time.time() - start) * 1000
        return QueryResponse(
            query=request.query,
            response=result["response"],
            sources=result["sources"],
            reasoning_steps=result["reasoning_steps"],
            guardrail_passed=result["guardrail_passed"],
            latency_ms=round(latency, 2)
        )
    except Exception as e:
        logger.error(f"Query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest")
def ingest(request: IngestRequest):
    """Ingest documents into the vector store."""
    from utils.config import get_config
    from retrieval.hybrid_search import HybridSearcher
    from openai import OpenAI

    config = get_config()
    searcher = HybridSearcher(config)
    client = OpenAI(api_key=config.openai_api_key)

    if len(request.texts) != len(request.sources):
        raise HTTPException(400, "texts and sources must have the same length")

    ingested = 0
    for text, source in zip(request.texts, request.sources):
        try:
            vector = searcher._embed(text)
            doc_id = f"doc_{hash(text) % 10**8}"
            searcher.index.upsert([(doc_id, vector, {"text": text, "source": source})])
            ingested += 1
        except Exception as e:
            logger.error(f"Ingest error for {source}: {e}")

    return {"ingested": ingested, "total": len(request.texts)}
