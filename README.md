# 🔍 Enterprise RAG Pipeline with Multi-Agent Orchestration

> Production-style agentic RAG system with multi-step reasoning, hybrid semantic search, cross-encoder re-ranking, guardrails, and LLM evaluation — served via FastAPI and containerized with Docker.

---

## 🏗️ Architecture

```
User Query
    ↓
[Router Agent]        — classifies query type (factual / analytical / summarization)
    ↓
[Retrieval Agent]     — hybrid dense (Pinecone) + sparse (BM25) search
    ↓                   + cross-encoder re-ranking
[Reasoning Agent]     — chain-of-thought over retrieved docs via GPT-4o
    ↓
[Guardrail Agent]     — groundedness + safety check before returning response
    ↓
FastAPI Response      — with sources, reasoning steps, latency
```

---

## ✨ Features

- **LangGraph multi-agent orchestration** — stateful agent graph with conditional routing
- **Hybrid search** — dense (Pinecone embeddings) + sparse (BM25) merged via Reciprocal Rank Fusion
- **Cross-encoder re-ranking** — `ms-marco-MiniLM` model for precision improvement
- **Chain-of-thought reasoning** — explicit step-by-step reasoning over retrieved context
- **Guardrail layer** — LLM-as-judge groundedness + safety check on every response
- **LLM evaluation metrics** — groundedness, relevance, faithfulness scores per response
- **FastAPI REST interface** — `/query` and `/ingest` endpoints with Pydantic validation
- **Docker + docker-compose** — one-command deployment
- **GitHub Actions CI/CD** — automated regression tests before every deployment

---

## 🗂️ Project Structure

```
enterprise-rag/
├── main.py
├── agents/
│   ├── orchestrator.py      # LangGraph state machine
│   ├── router.py            # Query type classifier
│   ├── retrieval_agent.py   # Hybrid search orchestration
│   ├── reasoning_agent.py   # GPT-4o chain-of-thought
│   └── guardrail_agent.py   # Groundedness + safety check
├── retrieval/
│   ├── hybrid_search.py     # Pinecone dense + BM25 sparse + RRF merge
│   └── reranker.py          # Cross-encoder re-ranking
├── api/
│   └── app.py               # FastAPI endpoints
├── evaluation/
│   └── metrics.py           # LLM-as-judge evaluation
├── utils/
│   └── config.py
├── Dockerfile
├── docker-compose.yml
├── .github/workflows/ci.yml
└── requirements.txt
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/Rajakhunnisa/enterprise-rag-pipeline.git
cd enterprise-rag-pipeline
cp .env.example .env   # Add your API keys

# Run with Docker
docker-compose up --build

# Or run locally
pip install -r requirements.txt
python main.py
```

### API Usage

```bash
# Query the RAG system
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the key findings in the Q3 report?"}'

# Ingest documents
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"texts": ["doc content..."], "sources": ["report.pdf"]}'
```

---

## ⚙️ Configuration (.env)

```env
OPENAI_API_KEY=your_key
PINECONE_API_KEY=your_key
PINECONE_ENV=us-east-1-aws
PINECONE_INDEX=rag-index
GPT_MODEL=gpt-4o
EMBED_MODEL=text-embedding-3-small
RETRIEVAL_TOP_K=10
RERANK_TOP_N=5
```

---

## 🛠️ Tech Stack

**LangGraph** · **LangChain** · **GPT-4o** · **Pinecone** · **BM25** · **sentence-transformers** · **FastAPI** · **Docker** · **GitHub Actions**
