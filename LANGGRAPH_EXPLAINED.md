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
    is_audio_query: bool
    tool_plan: dict[str, list[str]]
    results: list[VideoCandidate]
    total_cost: float
```

`AgentState` is a `TypedDict` — a plain Python dict with type hints. This is the **single source of truth** that flows through the entire graph.

Every node receives the full state as input and returns a **partial dict** of only the fields it changed. LangGraph merges that partial dict back into the state automatically before passing it to the next node.

For example, `query_analyzer` returns:
```python
return {
    "candidates": updated_candidates,   # updated field
    "is_audio_query": True,             # new field
}
# query, top_k, tool_plan, results, total_cost are untouched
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
builder.add_node("query_analyzer", query_analyzer)
builder.add_node("tool_planner", tool_planner)
builder.add_node("tool_executor", tool_executor)
builder.add_node("re_ranker", re_ranker)
builder.add_node("finalize", finalize)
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
builder.set_entry_point("query_analyzer")
```

Tells the graph which node to run first when `.invoke()` is called.

---

## Fixed Edges — `add_edge`

```python
builder.add_edge("tool_executor", "re_ranker")
builder.add_edge("re_ranker", END)
builder.add_edge("finalize", END)
```

A fixed edge means: *"after this node finishes, always go to that node"*. No decision, no branching.

`END` is a special LangGraph constant that terminates the graph. Any node with an edge to `END` will cause the graph to stop when reached.

---

## Conditional Edges — `add_conditional_edges`

This is where the agent makes decisions. Instead of always going to the same next node, a **routing function** inspects the state and returns the name of which node to go to next.

```python
builder.add_conditional_edges(
    "query_analyzer",           # from this node
    route_after_analysis,       # call this function to decide
    {
        "finalize": "finalize",         # if function returns "finalize" → go there
        "tool_planner": "tool_planner", # if function returns "tool_planner" → go there
    },
)
```

The routing function:
```python
def route_after_analysis(state: AgentState) -> Literal["finalize", "tool_planner"]:
    confident = [c for c in state["candidates"] if c.confidence >= 0.75]
    if len(confident) >= state["top_k"]:
        return "finalize"       # enough confident videos → skip tools
    return "tool_planner"       # need more evidence
```

It reads the current state and returns a string that maps to a node name. The `Literal` type hint documents what strings are valid return values.

The second conditional edge:
```python
builder.add_conditional_edges(
    "tool_planner",
    route_after_planning,
    {"tool_executor": "tool_executor", "re_ranker": "re_ranker"},
)
```

```python
def route_after_planning(state: AgentState) -> Literal["tool_executor", "re_ranker"]:
    has_work = any(tools for tools in state["tool_plan"].values())
    if has_work:
        return "tool_executor"  # tools to run
    return "re_ranker"          # planner decided no tools needed
```

---

## Compiling the Graph — `compile`

```python
retrieval_agent = builder.compile()
```

`compile()` validates the graph (checks all edges connect to registered nodes, no dead ends, etc.) and returns a **runnable** object. After this you cannot add more nodes or edges.

The compiled graph is stored as a module-level singleton in `graph.py` so it is built once and reused across calls.

---

## Running the Graph — `invoke`

```python
final_state = retrieval_agent.invoke(initial_state)
```

`invoke` runs the graph to completion and returns the final state. It:
1. Starts at the entry point node (`query_analyzer`)
2. Runs each node, merging its return dict into the state
3. Follows edges (fixed or conditional) to the next node
4. Stops when it reaches `END`
5. Returns the final merged state dict

The initial state you pass in is the starting value — it must contain all required fields defined in `AgentState`.

---

## How the Full Graph Executes

Here is the complete execution path for a typical run:

```
invoke(initial_state)
        │
        ▼
query_analyzer(state)
  → scores all descriptions, sets confidence per candidate
  → sets is_audio_query
        │
        ▼
route_after_analysis(state)
  → "finalize" if enough confident candidates
  → "tool_planner" otherwise
        │
   ┌────┴──────────────────────┐
   ▼                           ▼
finalize(state)           tool_planner(state)
  → sort by confidence      → LLM assigns tools per uncertain video
  → pick top-k              → sets tool_plan
   │                            │
   ▼                            ▼
  END              route_after_planning(state)
                     → "tool_executor" if any tools assigned
                     → "re_ranker" if all plans are empty
                            │
                   ┌────────┴──────────┐
                   ▼                   ▼
            tool_executor        re_ranker (directly)
              → runs audio
              → escalates to VLM if needed
              → updates tool_results, total_cost
                   │
                   ▼
              re_ranker(state)
                → fuses scores
                → LLM final ordering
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

For a pipeline this size, LangGraph makes the control flow explicit and inspectable — you can look at `graph.py` and immediately see all possible execution paths without reading through node logic.

---

## Key Imports Reference

```python
from langgraph.graph import StateGraph, END
# StateGraph — the builder class
# END        — sentinel value meaning "stop the graph"

from typing import Literal
# Used in routing functions to document valid return values

from typing_extensions import TypedDict
# Used to define AgentState with typed fields
```
