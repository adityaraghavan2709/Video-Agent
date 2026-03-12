"""
LangGraph definition for the VASTRA cost-aware video retrieval agent.

Flow:
  query_analyzer → [route] → finalize          (all confident)
                           → tool_planner
                             → tool_executor
                               → re_ranker
"""

from __future__ import annotations
from typing import Literal

from langgraph.graph import StateGraph, END

from .state import AgentState, VideoCandidate
from .nodes import (
    query_analyzer,
    tool_planner,
    tool_executor,
    re_ranker,
    finalize,
    CONFIDENCE_THRESHOLD,
)


# ── Routing logic ─────────────────────────────────────────────────────────────

def route_after_analysis(state: AgentState) -> Literal["finalize", "tool_planner"]:
    """
    After query_analyzer runs: if enough candidates are already confident,
    skip tools entirely. Otherwise, plan tool usage.
    """
    candidates = state["candidates"]
    top_k = state["top_k"]

    # Count how many candidates clear the confidence threshold
    confident = sorted(
        [c for c in candidates if c.confidence >= CONFIDENCE_THRESHOLD],
        key=lambda c: c.confidence,
        reverse=True,
    )

    if len(confident) >= top_k:
        return "finalize"
    return "tool_planner"


def route_after_planning(state: AgentState) -> Literal["tool_executor", "re_ranker"]:
    """
    If the tool plan is empty (agent decided no tools needed), go straight
    to re-ranking with what we have.
    """
    tool_plan = state.get("tool_plan", {})
    # Filter out videos that got an empty tool list
    has_work = any(tools for tools in tool_plan.values())
    if has_work:
        return "tool_executor"
    return "re_ranker"


# ── Build the graph ───────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    builder = StateGraph(AgentState)

    builder.add_node("query_analyzer", query_analyzer)
    builder.add_node("tool_planner", tool_planner)
    builder.add_node("tool_executor", tool_executor)
    builder.add_node("re_ranker", re_ranker)
    builder.add_node("finalize", finalize)

    builder.set_entry_point("query_analyzer")

    builder.add_conditional_edges(
        "query_analyzer",
        route_after_analysis,
        {"finalize": "finalize", "tool_planner": "tool_planner"},
    )

    builder.add_conditional_edges(
        "tool_planner",
        route_after_planning,
        {"tool_executor": "tool_executor", "re_ranker": "re_ranker"},
    )

    builder.add_edge("tool_executor", "re_ranker")
    builder.add_edge("re_ranker", END)
    builder.add_edge("finalize", END)

    return builder.compile()


# Singleton compiled graph
retrieval_agent = build_graph()
