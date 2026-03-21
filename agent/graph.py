"""
LangGraph definition for the VASTRA cost-aware video retrieval agent.

Flow (linear, no routing):
  tool_planner → tool_executor → re_ranker

The agent explores each candidate video through up to 5 tool paths,
stopping early per video once confident. No description scoring —
purely tool-driven.
"""

from __future__ import annotations

from langgraph.graph import StateGraph, END

from .state import AgentState
from .tool import ToolCard, Tool
from .tool_registry import ToolRegistry
from .tools import (
    call_audio_ast,
    call_vlm_gemini,
    call_vlm_qwen,
    call_yolo_detector,
    COST_AUDIO_AST,
    COST_VLM_GEMINI,
    COST_VLM_QWEN,
    COST_YOLO,
)
from .nodes import (
    tool_planner,
    tool_executor,
    re_ranker,
)


# ── Initialize tool registry ──────────────────────────────────────────────────

def _create_tool_registry() -> ToolRegistry:
    """Create and populate the tool registry with available tools."""
    registry = ToolRegistry()

    # Tool 1: Audio Spectrogram Transformer (Local, Cheap)
    registry.register(
        Tool(
            card=ToolCard(
                name="audio",
                description="Audio Spectrogram Transformer. Detects sounds in video (sneezing, coughing, speech, music, etc.) and judges relevance to query via LLM. Fast local inference.",
                cost=COST_AUDIO_AST,
                latency_estimate=5.0,
                suitable_for=["audio_queries", "mixed_queries"],
                success_rate=0.85,
                false_positive_rate=0.15,
            ),
            executor=call_audio_ast,
        )
    )

    # Tool 2: Gemini VLM (Expensive, High Quality)
    registry.register(
        Tool(
            card=ToolCard(
                name="vlm_gemini",
                description="Gemini 2.5 Flash Vision-Language Model via OpenRouter. High-quality visual analysis of video frames. Analyzes appearance, scene, objects, people, and actions. Expensive but very accurate.",
                cost=COST_VLM_GEMINI,
                latency_estimate=8.0,
                suitable_for=["visual_queries", "mixed_queries"],
                success_rate=0.90,
                false_positive_rate=0.10,
            ),
            executor=call_vlm_gemini,
        )
    )

    # Tool 3: Qwen VLM (Cheap, Fast Alternative)
    registry.register(
        Tool(
            card=ToolCard(
                name="vlm_qwen",
                description="Qwen 2.5 VL Vision-Language Model via OpenRouter. Fast and cheap alternative to Gemini. Good for quick verification and cost-conscious checks.",
                cost=COST_VLM_QWEN,
                latency_estimate=4.0,
                suitable_for=["visual_queries", "mixed_queries"],
                success_rate=0.78,
                false_positive_rate=0.22,
            ),
            executor=call_vlm_qwen,
        )
    )

    # Tool 4: YOLO Object Detection (Local, Fast)
    registry.register(
        Tool(
            card=ToolCard(
                name="yolo",
                description="YOLOv8 Object Detection. Detects objects, people, animals, vehicles, and scenes in video frames. Fast local inference. Good for object/scene identification.",
                cost=COST_YOLO,
                latency_estimate=3.0,
                suitable_for=["visual_queries", "object_queries", "scene_queries", "mixed_queries"],
                success_rate=0.88,
                false_positive_rate=0.12,
            ),
            executor=call_yolo_detector,
        )
    )

    return registry


# ── Build the graph ───────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    builder = StateGraph(AgentState)

    builder.add_node("tool_planner", tool_planner)
    builder.add_node("tool_executor", tool_executor)
    builder.add_node("re_ranker", re_ranker)

    builder.set_entry_point("tool_planner")

    builder.add_edge("tool_planner", "tool_executor")
    builder.add_edge("tool_executor", "re_ranker")
    builder.add_edge("re_ranker", END)

    return builder.compile()


# Singleton compiled graph
_graph = build_graph()

# Global registry (initialized once)
_tool_registry = _create_tool_registry()


def retrieval_agent(state: AgentState):
    """
    Execute the retrieval agent with the given state.
    Automatically injects the tool registry if not present.
    """
    if "tool_registry" not in state:
        state["tool_registry"] = _tool_registry

    return _graph.invoke(state)
