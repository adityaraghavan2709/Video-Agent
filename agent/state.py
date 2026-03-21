from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
from typing_extensions import TypedDict

from .tool_registry import ToolRegistry


@dataclass
class VideoCandidate:
    video_id: str
    video_path: str          # local path or URL to the video file
    description: str         # pre-computed text description (kept for reference, not scored)
    similarity_score: float  # score from initial vector search
    confidence: float = 0.0  # final score after tool exploration
    tool_results: dict[str, Any] = field(default_factory=dict)
    # e.g. {"audio": {"match_score": 0.85, ...}, "yolo": {"match_score": 0.72, ...}}


class AgentState(TypedDict):
    query: str
    top_k: int
    candidates: list[VideoCandidate]

    # tool registry (passed through all nodes)
    tool_registry: ToolRegistry

    # filled by tool_planner — query-level paths applied to ALL candidates
    # e.g. [["audio"], ["yolo"], ["vlm_qwen"], ["audio", "vlm_gemini"], ["vlm_gemini"]]
    # ordered cheapest/most-likely first; executor stops early per video when confident
    tool_plan: list[list[str]]

    # final output
    results: list[VideoCandidate]

    # budget tracking
    total_cost: float
