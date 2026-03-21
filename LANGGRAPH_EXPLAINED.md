# LangGraph Explained — VASTRA Agent

This file explains every LangGraph concept used in this project and how the pieces connect.

---

## What is LangGraph?

LangGraph is a framework for building stateful agents as **graphs**. Instead of writing a linear script, you define:
- **Nodes** — functions that do work
- **Edges** — connections between nodes
- **State** — a shared data structure that every node reads from and writes to

The graph engine handles calling nodes in order, passing state between them, and deciding which path to take at branching points.

---

## The State — `AgentState`

```python
class AgentState(TypedDict):
    query: str
    top_k: int
    candidates: list[VideoCandidate]
    tool_registry: ToolRegistry
    tool_plan: list[list[str]]
    results: list[VideoCandidate]
    total_cost: float
```

`AgentState` is a `TypedDict` — a plain Python dict with type hints. This is the **single source of truth** that flows through the entire graph.

Every node receives the full state as input and returns a **partial dict** of only the fields it changed. LangGraph merges that partial dict back into the state automatically before passing it to the next node.

For example, `tool_planner` returns:
```python
return {"tool_plan": paths}
# query, top_k, candidates, tool_registry, results, total_cost are untouched
```

This means nodes are **isolated** — they only declare what they change, not the full state.

---

## Building the Graph — `StateGraph`

```python
builder = StateGraph(AgentState)
```

`StateGraph` is the graph builder. You pass it the state type so it knows the shape of data flowing through the graph.

---

## Adding Nodes — `add_node`

```python
builder.add_node("tool_planner", tool_planner)
builder.add_node("tool_executor", tool_executor)
builder.add_node("re_ranker", re_ranker)
```

Each call registers a **name → function** pair. The name is what you use when drawing edges. The function is what runs when the graph reaches that node.

A node function always has this signature:
```python
def my_node(state: AgentState) -> dict:
    ...
    return {"field_to_update": new_value}
```

---

## Entry Point — `set_entry_point`

```python
builder.set_entry_point("tool_planner")
```

Tells the graph which node to run first when `.invoke()` is called.

---

## Fixed Edges — `add_edge`

```python
builder.add_edge("tool_planner", "tool_executor")
builder.add_edge("tool_executor", "re_ranker")
builder.add_edge("re_ranker", END)
```

A fixed edge means: *"after this node finishes, always go to that node"*. No decision, no branching.

`END` is a special LangGraph constant that terminates the graph. Any node with an edge to `END` will cause the graph to stop when reached.

The current VASTRA agent uses **only fixed edges** — the graph is a simple linear pipeline with no conditional routing.

---

## Compiling the Graph — `compile`

```python
_graph = builder.compile()
```

`compile()` validates the graph (checks all edges connect to registered nodes, no dead ends, etc.) and returns a **runnable** object. After this you cannot add more nodes or edges.

The compiled graph is stored as a module-level singleton in `graph.py` so it is built once and reused across calls.

---

## Running the Graph — `invoke`

```python
final_state = _graph.invoke(initial_state)
```

`invoke` runs the graph to completion and returns the final state. It:
1. Starts at the entry point node (`tool_planner`)
2. Runs each node, merging its return dict into the state
3. Follows edges to the next node
4. Stops when it reaches `END`
5. Returns the final merged state dict

The initial state you pass in is the starting value — it must contain all required fields defined in `AgentState`.

---

## How the Full Graph Executes

Here is the complete execution path:

```
invoke(initial_state)
        │
        ▼
tool_planner(state)
  → LLM analyzes query + available tools
  → generates 5 exploration paths ordered cheapest-first
  → sets tool_plan
        │
        ▼
tool_executor(state)
  → for each candidate video:
       iterate through paths in order
       run tools (skip if already run)
       track best_score = max(match_scores)
       early stop if best_score >= 0.80
  → updates candidates with tool_results + confidence
  → updates total_cost
        │
        ▼
re_ranker(state)
  → builds evidence block from all tool scores
  → LLM produces final top-k ordering
  → falls back to score sort if LLM fails
  → sets results
        │
        ▼
       END
        │
        ▼
  returns final state
```

---

## Why LangGraph vs a Plain Python Script?

| | Plain Script | LangGraph |
|---|---|---|
| State passing | Manual — pass variables between functions | Automatic — state dict merged after each node |
| Branching | `if/else` buried in logic | Explicit routing functions, visible in graph |
| Visualisation | None | Can render the graph as a diagram |
| Resumability | Would need to rewrite | Built-in checkpointing (not used here yet) |
| Error isolation | One try/except for everything | Per-node retry policies possible |

For a pipeline this size, LangGraph makes the control flow explicit and inspectable — you can look at `graph.py` and immediately see the execution path without reading through node logic.

---

## Key Imports Reference

```python
from langgraph.graph import StateGraph, END
# StateGraph — the builder class
# END        — sentinel value meaning "stop the graph"

from typing_extensions import TypedDict
# Used to define AgentState with typed fields
```
