"""
agents/orchestrator.py
Multi-Agent Orchestration using LangGraph.

Agent graph:
  User Query
      ↓
  [Router Agent]  — classifies query type
      ↓
  [Retrieval Agent] — hybrid semantic search + re-ranking
      ↓
  [Reasoning Agent] — multi-step chain-of-thought over retrieved docs
      ↓
  [Guardrail Agent] — checks response safety + groundedness
      ↓
  Final Response
"""

import logging
from typing import TypedDict, List, Optional
from langgraph.graph import StateGraph, END
from agents.router import RouterAgent
from agents.retrieval_agent import RetrievalAgent
from agents.reasoning_agent import ReasoningAgent
from agents.guardrail_agent import GuardrailAgent

logger = logging.getLogger("RAG.Orchestrator")


class RAGState(TypedDict):
    query: str
    query_type: str
    retrieved_docs: List[dict]
    reasoning_steps: List[str]
    response: str
    guardrail_passed: bool
    guardrail_reason: Optional[str]


class MultiAgentOrchestrator:
    def __init__(self, config):
        self.config = config
        self.router = RouterAgent(config)
        self.retriever = RetrievalAgent(config)
        self.reasoner = ReasoningAgent(config)
        self.guardrail = GuardrailAgent(config)
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        graph = StateGraph(RAGState)

        graph.add_node("route", self._route_node)
        graph.add_node("retrieve", self._retrieve_node)
        graph.add_node("reason", self._reason_node)
        graph.add_node("guardrail", self._guardrail_node)

        graph.set_entry_point("route")
        graph.add_edge("route", "retrieve")
        graph.add_edge("retrieve", "reason")
        graph.add_edge("reason", "guardrail")

        graph.add_conditional_edges(
            "guardrail",
            lambda state: "end" if state["guardrail_passed"] else "retrieve",
            {"end": END, "retrieve": "retrieve"}
        )

        return graph.compile()

    def _route_node(self, state: RAGState) -> RAGState:
        query_type = self.router.classify(state["query"])
        logger.info(f"Query type: {query_type}")
        return {**state, "query_type": query_type}

    def _retrieve_node(self, state: RAGState) -> RAGState:
        docs = self.retriever.retrieve(state["query"], state["query_type"])
        logger.info(f"Retrieved {len(docs)} docs")
        return {**state, "retrieved_docs": docs}

    def _reason_node(self, state: RAGState) -> RAGState:
        response, steps = self.reasoner.reason(state["query"], state["retrieved_docs"])
        return {**state, "response": response, "reasoning_steps": steps}

    def _guardrail_node(self, state: RAGState) -> RAGState:
        passed, reason = self.guardrail.check(state["response"], state["retrieved_docs"])
        return {**state, "guardrail_passed": passed, "guardrail_reason": reason}

    def run(self, query: str) -> dict:
        initial_state = RAGState(
            query=query, query_type="", retrieved_docs=[],
            reasoning_steps=[], response="", guardrail_passed=False,
            guardrail_reason=None
        )
        final_state = self.graph.invoke(initial_state)
        return {
            "response": final_state["response"],
            "reasoning_steps": final_state["reasoning_steps"],
            "sources": [d.get("source", "") for d in final_state["retrieved_docs"]],
            "guardrail_passed": final_state["guardrail_passed"],
        }
