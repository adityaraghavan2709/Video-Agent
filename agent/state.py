from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
from typing_extensions import TypedDict


@dataclass
class VideoCandidate:
    video_id: str
    video_path: str          # local path or URL to the video file
    description: str         # pre-computed text description
    similarity_score: float  # score from initial vector search
    confidence: float = 0.0  # agent-assigned confidence that this matches query
    tool_results: dict[str, Any] = field(default_factory=dict)
    # e.g. {"vlm": "detailed analysis...", "audio": {"label": "dog_bark", "score": 0.92}}


class AgentState(TypedDict):
    query: str
    top_k: int
    candidates: list[VideoCandidate]

    # filled by query_analyzer
    is_audio_query: bool

    # filled by tool_planner
    # maps video_id -> list of tool names to run: "vlm" | "audio"
    tool_plan: dict[str, list[str]]

    # final output
    results: list[VideoCandidate]

    # budget tracking
    total_cost: float
