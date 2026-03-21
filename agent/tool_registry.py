"""
Tool registry for tracking, registering, and querying available tools.
"""

from __future__ import annotations
from .tool import Tool


class ToolRegistry:
    """Registry for managing tools with cost tracking and performance learning."""

    def __init__(self):
        """Initialize empty tool registry."""
        self.tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """
        Register a new tool by its card name.

        Args:
            tool: Tool instance to register
        """
        self.tools[tool.card.name] = tool

    def get_suitable_tools(self, query_type: str) -> list[Tool]:
        """
        Get all tools suitable for a given query type.

        Args:
            query_type: One of "audio_queries", "visual_queries", "mixed_queries"

        Returns:
            List of suitable tools
        """
        return [t for t in self.tools.values() if query_type in t.card.suitable_for]

    def estimate_cost(self, tool_names: list[str]) -> float:
        """
        Estimate total cost for calling a list of tools once each.

        Args:
            tool_names: List of tool names

        Returns:
            Total estimated cost in dollars
        """
        total = 0.0
        for name in tool_names:
            if name in self.tools:
                total += self.tools[name].card.cost
        return total

    def record_performance(self, tool_name: str, topic: str, score: float) -> None:
        """
        Record the performance of a tool on a specific topic.

        Args:
            tool_name: Name of the tool
            topic: Topic/query type the tool was used for
            score: Performance score (0.0–1.0)
        """
        if tool_name in self.tools:
            tool = self.tools[tool_name]
            if topic not in tool.card.learned_patterns:
                tool.card.learned_patterns[topic] = []
            tool.card.learned_patterns[topic].append(score)

    def to_planner_description(self) -> str:
        """
        Generate a formatted description of all tools for LLM prompts.

        Returns:
            Formatted string describing available tools
        """
        lines = ["Available tools (use the cheapest sufficient one):"]
        for i, tool in enumerate(self.tools.values(), 1):
            lines.append(
                f'{i}. "{tool.card.name}" — {tool.card.description} '
                f'Cost: ${tool.card.cost:.5f}/video. '
                f'Suitable for: {", ".join(tool.card.suitable_for)}.'
            )
        return "\n".join(lines)
