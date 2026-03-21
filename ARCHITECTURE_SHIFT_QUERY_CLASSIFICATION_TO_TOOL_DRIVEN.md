# Architecture Shift: Query Classification → Tool-Driven Decision Making

> **⚠️ HISTORICAL DOCUMENT**: This describes an intermediate architecture change (2026-03-15) that removed `is_audio_query` classification. The architecture was further redesigned on 2026-03-16 to a 3-node linear pipeline (`tool_planner → tool_executor → re_ranker`) with multi-path exploration. See `ERRORS_AND_UPDATES.md` entry #10 for the full redesign. The current architecture has **no `query_analyzer` node, no router, no `finalize` node, and no score fusion formula**.

**Date**: 2026-03-15
**Status**: ✅ Complete (superseded by multi-path redesign)
**Problem Solved**: Scalable tool selection without query type classification

---

## The Problem with Query Classification

### Old Approach
```
query_analyzer:
  - Detects: is_audio_query (true/false)
  - Limits: Binary classification (audio vs visual)

tool_planner:
  - Uses: is_audio_query flag
  - Rule: "if audio_query → recommend audio, else → recommend vlm"
  - Problem: Doesn't scale
    • What if we add 10 tools? (semantic, motion, speech, OCR, etc.)
    • What if a query needs multiple tools that don't fit binary?
    • What if a new tool emerges that's better for this query?
```

### Why It Fails to Scale
```
Current system bottleneck:
  3 tools:  "is_audio_query" + hardcoded rules work
  5 tools:  Need is_audio_query, is_visual_query, is_motion_query...
  10 tools: Combinatorial explosion of query types
  N tools:  Impossible to maintain

Real-world queries are messy:
  "person sneezing while running"
    → Audio (sneezing) + Visual (running) + Motion (running)
  "crowd cheering at stadium"
    → Audio (cheering) + Visual (crowd) + Scene (stadium)
  "dog barking at mailman"
    → Audio (barking) + Visual (dog) + Scene (mailman)
```

---

## The Solution: Tool-Driven Decisions

### New Approach
```
query_analyzer:
  - Simplified: Just score descriptions
  - No classification needed

tool_planner:
  - NEW: LLM sees query + ALL available tools
  - Decides: Which tools suit THIS query best
  - Scalable: Add a tool? Just register it. LLM automatically considers it.

Example prompt flow:
  LLM: "I see query 'person sneezing while running'"
  LLM: "Available tools:
    - audio: Detects sounds
    - vlm: Analyzes visual content
    - motion: Tracks movement patterns
  LLM: "Decision: This query needs audio (sneezing) + motion (running)
         → assign ['audio', 'motion'] to this video"
```

---

## Data Structure Changes

### Before: AgentState with Query Classification
```python
class AgentState(TypedDict):
    query: str
    top_k: int
    candidates: list[VideoCandidate]
    tool_registry: ToolRegistry

    is_audio_query: bool          # ← Query classification (REMOVED)

    tool_plan: dict[str, list[str]]
    results: list[VideoCandidate]
    total_cost: float
```

### After: AgentState without Classification
```python
class AgentState(TypedDict):
    query: str
    top_k: int
    candidates: list[VideoCandidate]
    tool_registry: ToolRegistry

    # ← No is_audio_query (removed)

    tool_plan: dict[str, list[str]]  # ← LLM decides based on query + tools
    results: list[VideoCandidate]
    total_cost: float
```

---

## Node-by-Node Changes

### Node 1: query_analyzer()

#### Before
```python
def query_analyzer(state: AgentState) -> dict:
    """
    Score descriptions AND detect is_audio_query
    """
    prompt = """
    For each video, assign confidence.
    Also answer: is_audio_query (true/false)?
    Respond: {"scores": {...}, "is_audio_query": bool}
    """
    parsed = json.loads(response)

    return {
        "candidates": updated_candidates,
        "is_audio_query": parsed["is_audio_query"]  # ← Classify
    }
```

#### After
```python
def query_analyzer(state: AgentState) -> dict:
    """
    ONLY score descriptions. No classification.
    Let tools decide suitability in tool_planner.
    """
    prompt = """
    For each video, assign confidence.
    Respond: {"scores": {...}}
    """
    parsed = json.loads(response)

    return {
        "candidates": updated_candidates
        # ← No is_audio_query, no classification
    }
```

**Cost**: Same (~$0.001)
**Purpose**: Score descriptions, let tools handle suitability

---

### Node 2: Router (Unchanged)
```python
def route_after_analysis(state) -> Literal["finalize", "tool_planner"]:
    confident = [c for c in candidates if c.confidence >= 0.75]
    return "finalize" if len(confident) >= top_k else "tool_planner"
```

---

### Node 3: tool_planner()

#### Before
```python
def tool_planner(state: AgentState) -> dict:
    """
    Uses is_audio_query flag to decide tools.
    Hardcoded rules: audio_query → audio tool, else → vlm tool
    """
    is_audio_query = state["is_audio_query"]  # ← Relies on classification

    prompt = f"""
    is_audio_query: {is_audio_query}

    Rules:
    - If audio_query, assign "audio"
    - Else, assign "vlm"

    Return: {{"<video_id>": ["tool1", ...], ...}}
    """

    return {"tool_plan": json.loads(response)}
```

#### After
```python
def tool_planner(state: AgentState) -> dict:
    """
    LLM analyzes query + available tools to decide suitability.
    No hardcoded rules. Scales to any number of tools.
    """
    registry = state["tool_registry"]

    # Get ALL available tools with descriptions
    tools_desc = registry.to_planner_description()
    # "1. audio — Detects sounds. Cost: $0.001"
    # "2. vlm — Analyzes visual content. Cost: $0.020"
    # "3. motion — Tracks movement patterns. Cost: $0.005"
    # etc.

    prompt = f"""
    User query: "{query}"

    {tools_desc}

    For each uncertain video, analyze which tools from the available tools
    would be most suitable for determining if this video matches the query.

    When making decisions:
    - Consider what the query asks for and what each tool can do
    - Recommend the MINIMUM set of tools needed
    - Prefer cheaper tools when suitable
    - Tools may be chained: cheap tool first, expensive tool to verify

    Return: {{"<video_id>": ["tool1", "tool2", ...], ...}}
    """

    return {"tool_plan": json.loads(response)}
```

**Key Differences**:
1. ❌ No `is_audio_query` classification
2. ✅ All tools described dynamically from registry
3. ✅ LLM makes suitability decision per query
4. ✅ Scales to any number of tools

**Cost**: Same (~$0.001)
**Intelligence**: Moves from "is this audio or visual?" to "which tools suit this query?"

---

## Execution Comparison

### Example: Query "person sneezing"

#### Old Approach (Query Classification)
```
[query_analyzer]
  is_audio_query = true  (because "sneezing" is a sound)

[tool_planner]
  prompt: "is_audio_query: true"
  rule: "if audio_query → assign 'audio'"
  decision: ALL uncertain videos → ["audio"]

Problem:
  - If query was "person making noise while eating"
  - is_audio_query = true (still)
  - decision: ALL → ["audio"]
  - But some videos might be purely visual (person with mouth full)
  - Audio tool wasted on visual-only verification
```

#### New Approach (Tool-Driven)
```
[query_analyzer]
  confidence scores only
  (no classification)

[tool_planner]
  LLM sees:
    - Query: "person sneezing"
    - Tools:
      • audio: $0.001, detects sounds (sneezing, coughing, speech)
      • vlm: $0.020, analyzes visual content
    - Video descriptions:
      • v1: "Person in bed, reaching for tissues" → likely audio + visual
      • v2: "Person clapping at concert" → audio but NOT sneezing
      • v3: "Traffic intersection" → no person visible

  LLM decisions:
    v1: ["audio"] (sneezing is audible, tissues context supports)
    v2: ["audio"] (needs to verify no sneezing, just clapping)
    v3: ["vlm"] (need visual confirmation this is relevant at all)

Benefit:
  - Adapts to query specifics
  - Considers tool capabilities
  - Handles edge cases
  - Scales to new tools automatically
```

---

## How to Add New Tools (Now Much Easier)

### Old Way (Query Classification)
```python
# 1. Implement tool
def call_new_tool(video_path, query):
    ...

# 2. Update state.py (maybe add new query type)
class AgentState:
    is_motion_query: bool  # New classification needed?

# 3. Update query_analyzer prompt
prompt = """
    ...
    - is_motion_query (true/false)? Does query mention movement?
    ...
"""

# 4. Update tool_planner logic
if is_motion_query:
    tools = ["motion"]
elif is_audio_query:
    tools = ["audio"]
else:
    tools = ["vlm"]

# 5. Update score fusion (_fuse_score)
def _fuse_score(candidate):
    if motion_score and audio_score and vlm_score:
        return 0.25 * desc + 0.25 * audio + 0.25 * vlm + 0.25 * motion
    elif motion_score and audio_score:
        return ...
    # Combinatorial explosion
```

### New Way (Tool-Driven)
```python
# 1. Implement tool
def call_motion_detector(video_path, query):
    return {"match_score": 0.85, "motion_detected": [...], "cost": 0.005}

# 2. Register tool (one line!)
registry.register(Tool(
    card=ToolCard(
        name="motion",
        description="Detects movement patterns in video (running, jumping, dancing, etc.)",
        cost=0.005,
        suitable_for=["motion_queries", "mixed_queries"]
    ),
    executor=call_motion_detector
))

# Done!
# - query_analyzer: unchanged (no new classification)
# - tool_planner: automatically sees motion tool, LLM decides when to use it
# - tool_executor: automatically looks up and calls motion tool via registry
# - No prompt engineering for query classification
# - No score fusion formula updates (LLM does re-ranking)
```

---

## Prompt Evolution

### Old tool_planner Prompt (Query-Dependent)
```
You are a cost-aware video retrieval agent.

User query: "{query}"
is_audio_query: {is_audio_query}

Available tools (use the cheapest sufficient one):
1. "audio" — Audio Spectrogram Transformer. Cost: $0.001/video.
   Use when: query mentions specific sounds or audio events.
2. "vlm" — Heavy Vision-Language Model via OpenRouter. Cost: $0.020/video.
   Use when: description is visually ambiguous and needs detailed frame analysis.

Rules:
- If the query is audio-related, assign "audio"...
- Assign "vlm" only for purely visual ambiguity...

For each uncertain video below, choose the MINIMUM set of tools needed...
```

**Problem**: Hardcoded tool names, hardcoded rules, requires query classification

### New tool_planner Prompt (Query + Tool-Driven)
```
You are a cost-aware video retrieval agent.

User query: "{query}"

Available tools (use the cheapest sufficient one):
1. "audio" — Audio Spectrogram Transformer. Cost: $0.001/video.
   Suitable for: audio_queries, mixed_queries.
2. "vlm" — Vision-Language Model via OpenRouter. Cost: $0.020/video.
   Suitable for: visual_queries, mixed_queries.

For each uncertain video below, analyze which tools from the available tools
would be most suitable for determining if this video matches the query.

When making decisions:
- Consider what the query is asking for and what each tool can do
- Recommend the MINIMUM set of tools needed to verify the match
- Prefer cheaper tools when suitable, but don't avoid expensive tools if necessary
- Tools may be chained: cheap tool first, expensive tool to verify

For example:
- If query asks about audio content (sounds, music, speech), audio tools are suitable
- If query asks about visual content (people, objects, scenes), visual tools are suitable
- If query is ambiguous or requires both, recommend both

Only use tool names that appear in the available tools above.
```

**Benefit**:
- Works with ANY number of tools
- Tool descriptions are dynamic (from registry)
- LLM decides suitability per query
- No hardcoded rules
- No query classification needed

---

## Summary of Changes

| Aspect | Before | After |
|--------|--------|-------|
| **Query Handling** | Classify into types | Analyze vs. tools |
| **query_analyzer** | Score + classify audio | Score only |
| **is_audio_query** | State field | Removed |
| **tool_planner** | Use classification flag | Use tool descriptions |
| **Scalability** | N tools → N query types | N tools → LLM decides |
| **Adding tools** | Update prompts + logic | Register tool, done |
| **Prompt engineering** | Classify-then-decide | Show tools, LLM chooses |
| **Cost** | Same | Same |

---

## Execution Flow (New)

```
User calls: retrieval_agent({query, candidates, top_k})
    ↓
[Registry injected]
    ↓
[query_analyzer]
  Score descriptions (no classification)
  Cost: $0.001
    ↓
[Router] All confident?
  ├─ YES → [finalize] Return top-k
  └─ NO → continue
    ↓
[tool_planner]
  ✓ LLM sees query
  ✓ LLM sees ALL available tools + descriptions
  ✓ LLM analyzes: Which tools suit this query?
  ✓ LLM returns: tool assignments per video
  Cost: $0.001
    ↓
[tool_executor]
  Lookup tools from registry
  Call tools via unified interface
  Record performance
  Cost: $0.001–$0.02/video
    ↓
[re_ranker]
  Fuse scores (description + tool results)
  LLM breaks ties
  Return top-k results
  Cost: $0.001
    ↓
Final results + costs + evidence
```

---

## Why This Is Better

### 1. **Scalable**
- Adding tool #10 doesn't require changing query classification logic
- LLM naturally adapts to new tools

### 2. **Flexible**
- Handles complex queries that need multiple tools
- No hard constraints like "audio XOR visual"

### 3. **Maintainable**
- No classification code to maintain
- Tool registry is the single source of truth
- Each tool is independent

### 4. **Future-Proof**
- When new tool emerges, just register it
- LLM automatically considers it
- No prompt engineering for classification

### 5. **Aligned with LLM Strengths**
- LLMs excel at reasoning over descriptions
- "Which of these tools fits this query?" is a natural question
- Not forcing boolean classifications

---

## Testing the Change

### Test Case 1: Audio-Heavy Query
```
Query: "person sneezing"
Available tools: [audio ($0.001), vlm ($0.020)]

Expected behavior:
- LLM recommends audio tool (mentions sneezing sound)
- For some videos: escalates to vlm if audio inconclusive
```

### Test Case 2: Visual-Heavy Query
```
Query: "person running on beach"
Available tools: [audio ($0.001), vlm ($0.020), motion ($0.005)]

Expected behavior:
- LLM recommends motion (running = movement)
- May also recommend vlm (beach = visual context)
- Skips audio (running doesn't have distinctive sound)
```

### Test Case 3: Complex Query
```
Query: "person laughing at comedian during standup"
Available tools: [audio, vlm, motion, transcript]

Expected behavior:
- LLM recommends all relevant tools
- audio: laughing sound
- vlm: person + comedian context
- transcript: "standup" mentions
- Skips motion (laughing not movement-based)
```

---

## Files Modified

1. ✅ `agent/state.py` — Removed `is_audio_query` field
2. ✅ `agent/nodes.py` — Updated `query_analyzer` + `tool_planner`

## Syntax Validation
```bash
✓ python3 -m py_compile agent/state.py agent/nodes.py
```

---

## Next Steps (Optional)

If you want to test this with a new tool:

```python
# In agent/graph.py, add to _create_tool_registry():
registry.register(Tool(
    card=ToolCard(
        name="motion",
        description="Detects movement patterns (running, dancing, jumping, etc.)",
        cost=0.005,
        latency_estimate=6.0,
        suitable_for=["motion_queries", "mixed_queries"]
    ),
    executor=call_motion_detector  # implement this
))
```

That's it! No changes to query_analyzer, tool_planner, or state needed.

---

**Status**: ✅ Architecture shift complete. System now scales to any number of tools without query classification bottleneck.
