# Tool Implementation Guide

## Overview

VASTRA uses an **agent-driven tool selection** system. The LLM planner sees tool metadata via the `ToolRegistry` and generates exploration paths. No hardcoded escalation logic — the planner decides tool order based on query analysis.

---

## 1. Tool Abstraction Layer

### ToolCard (`agent/tool.py`)

Metadata describing a tool's capabilities and cost:

```python
@dataclass
class ToolCard:
    name: str                    # unique identifier
    description: str             # human-readable, shown to planner LLM
    cost: float                  # $ per call
    latency_estimate: float      # seconds
    suitable_for: list[str]      # ["audio_queries", "visual_queries", "mixed_queries"]
    success_rate: float          # estimated accuracy
    false_positive_rate: float   # estimated false positive rate
    learned_patterns: dict       # topic -> list[float] (accumulated scores)
```

### Tool (`agent/tool.py`)

Wraps a ToolCard with an executable function:

```python
@dataclass
class Tool:
    card: ToolCard
    executor: Callable[[str, str], dict]  # (video_path, query) -> result dict

    def call(self, video_path: str, query: str) -> dict:
        result = self.executor(video_path, query)
        result.setdefault("tool_name", self.card.name)
        return result
```

### ToolRegistry (`agent/tool_registry.py`)

Manages all registered tools:

```python
registry = ToolRegistry()
registry.register(tool)                          # add a tool
registry.get_suitable_tools("audio_queries")     # filter by query type
registry.estimate_cost(["audio", "yolo"])         # sum costs
registry.record_performance("audio", "sneezing", 0.85)  # track scores
registry.to_planner_description()                # formatted text for LLM
```

---

## 2. Current Tool Registry (graph.py)

All 4 tools are registered in `agent/graph.py:_create_tool_registry()`:

| Tool | Function | Cost | Suitable For |
|------|----------|------|-------------|
| `audio` | `call_audio_ast` | $0.0001 | audio_queries, mixed_queries |
| `vlm_gemini` | `call_vlm_gemini` | $0.0015 | visual_queries, mixed_queries |
| `vlm_qwen` | `call_vlm_qwen` | $0.00015 | visual_queries, mixed_queries |
| `yolo` | `call_yolo_detector` | $0.00005 | visual_queries, object_queries, scene_queries, mixed_queries |

---

## 3. How Tools Are Used

### Planning (tool_planner node)

The planner LLM sees `registry.to_planner_description()` which formats all tool metadata. It generates 5 exploration paths — ordered cheapest-first, escalating in breadth.

### Execution (tool_executor node)

For each candidate video, paths are tried in order. Tools already run in a prior path are skipped. Early stop when `best_score >= 0.80`.

### Performance Tracking

After each tool call, `registry.record_performance(tool_name, query, score)` stores the score in `tool.card.learned_patterns`. This data persists within a session (not across sessions).

---

## 4. Tool Contract

Every tool function must follow this interface:

```python
def my_tool(video_path: str, query: str) -> dict:
    return {
        "match_score": float,  # 0.0–1.0 (REQUIRED)
        "cost": float,         # actual cost in $ (REQUIRED)
        # ... tool-specific fields (optional)
    }
```

---

## 5. How to Add a New Tool

1. **Implement the function** in `agent/tools.py`:
```python
COST_MY_TOOL = 0.001

def call_my_tool(video_path: str, query: str) -> dict:
    # ... your logic ...
    return {
        "match_score": relevance_score,
        "cost": COST_MY_TOOL,
        "my_detail": "...",
    }
```

2. **Register in `agent/graph.py:_create_tool_registry()`**:
```python
registry.register(
    Tool(
        card=ToolCard(
            name="my_tool",
            description="What this tool does. Shown to planner LLM.",
            cost=COST_MY_TOOL,
            latency_estimate=3.0,
            suitable_for=["visual_queries", "mixed_queries"],
            success_rate=0.85,
            false_positive_rate=0.15,
        ),
        executor=call_my_tool,
    )
)
```

3. **That's it.** The planner LLM will automatically see the new tool via the registry and may include it in exploration paths.

---

## 6. Cost Hierarchy

```
$0.00005  yolo          (YOLOv8 nano, 3.2M params, local)
$0.0001   audio         (Audio AST, 83M params, local)
$0.00015  vlm_qwen      (Qwen 3.5 Flash, OpenRouter API)
$0.0015   vlm_gemini    (Gemini 2.5 Flash, OpenRouter API)
```

The planner is prompted to order paths cheapest-first, so cheaper tools are tried before expensive ones.
