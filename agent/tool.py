"""
Tool abstraction layer for the agent.

Provides ToolCard (metadata) and Tool (executable wrapper) classes.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ToolCard:
    """Metadata card for a tool."""

    name: str
    description: str
    cost: float  # $ per call
    latency_estimate: float  # seconds
    suitable_for: list[str]  # ["audio_queries", "visual_queries", "mixed_queries"]
    success_rate: float = 0.9
    false_positive_rate: float = 0.1
    learned_patterns: dict = field(default_factory=dict)  # topic -> list[float]


@dataclass
class Tool:
    """Executable tool wrapper."""

    card: ToolCard
    executor: Callable[[str, str], dict]  # (video_path, query) -> result dict

    def call(self, video_path: str, query: str) -> dict:
        """
        Call the tool executor and ensure the result has a tool_name field.

        Args:
            video_path: Path to the video file
            query: The query string

        Returns:
            Result dict with at minimum: {match_score, cost, tool_name, ...}
        """
        result = self.executor(video_path, query)
        result.setdefault("tool_name", self.card.name)
        return result
