# Tool Implementation Guide: Agent-Driven Tool Calling

## Overview

The new system moves from **hardcoded escalation logic** to **agent-driven tool selection**. Here's how it works end-to-end.

---

## 1. INITIALIZATION: Set Up Tool Registry

### Step 1a: Define Tool Cards

```python
# agent/tool_cards.py
from agent.tool import ToolCard, Tool
from agent.tools import call_audio_ast, call_vlm_openrouter

# Create metadata cards for each tool
AUDIO_CARD = ToolCard(
    name="audio",
    description="Audio Spectrogram Transformer - analyzes audio for sounds (barking, engines, etc.)",
    cost=0.001,
    latency_estimate=2.5,
    suitable_for=["audio_queries", "mixed_queries"],
    success_rate=0.85,
    false_positive_rate=0.1,
)

VLM_CARD = ToolCard(
    name="vlm",
    description="Vision Language Model - analyzes video frames for visual content",
    cost=0.020,
    latency_estimate=8.0,
    suitable_for=["visual_queries", "mixed_queries", "audio_queries"],  # vlm is fallback
    success_rate=0.92,
    false_positive_rate=0.05,
)

# Wrap functions with metadata
AUDIO_TOOL = Tool(card=AUDIO_CARD, executor=call_audio_ast)
VLM_TOOL = Tool(card=VLM_CARD, executor=call_vlm_openrouter)
```

### Step 1b: Initialize Registry in Search

```python
# search.py

from agent.tool_registry import ToolRegistry
from agent.tool_cards import AUDIO_TOOL, VLM_TOOL

# In the search() function:
registry = ToolRegistry()
registry.register(AUDIO_TOOL)
registry.register(VLM_TOOL)

initial_state: AgentState = {
    "query": query,
    "top_k": TOP_K,
    "candidates": candidates,
    "is_audio_query": False,
    "tool_registry": registry,  # ← PASS REGISTRY TO AGENT
    "tool_plan": {},
    "tool_strategy": "sequential",
    "results": [],
    "total_cost": 0.0,
}

final_state = retrieval_agent.invoke(initial_state)
```

---

## 2. QUERY ANALYSIS: Determine Query Type

The agent first analyzes the query to understand **what kind of search this is**.

```python
# agent/nodes.py - ENHANCED query_analyzer

def query_analyzer(state: AgentState) -> dict:
    """
    Score descriptions + DETERMINE QUERY TYPE.
    This helps the planner know which tools are suitable.
    """
    candidates = state["candidates"]
    query = state["query"]

    descriptions_block = "\n".join(
        f"[{c.video_id}] {c.description}" for c in candidates
    )

    prompt = f"""You are a query classifier and video scorer.

User query: "{query}"

Classify the query and score candidates.

Respond ONLY with JSON:
{{
  "query_type": "audio" | "visual" | "mixed",
  "reasoning": "<why this type>",
  "scores": {{"<video_id>": <0.0-1.0>, ...}},
  "is_audio_query": true|false
}}

Query types:
- "audio": explicitly about sounds (barking, music, sneezing)
- "visual": about appearance/motion (color, shape, movement)
- "mixed": both audio and visual aspects matter
"""

    response = _llm.invoke(prompt)
    parsed = json.loads(response.content)

    # Update candidates with confidence scores
    for c in candidates:
        c.confidence = parsed["scores"].get(c.video_id, 0.0)

    return {
        "candidates": candidates,
        "is_audio_query": parsed["is_audio_query"],
        "query_type": parsed["query_type"],  # ← NEW: used by planner
    }
```

**Example output:**
```json
{
  "query_type": "audio",
  "reasoning": "Query explicitly mentions 'sneezing' which is a specific sound",
  "scores": {"vid_001": 0.92, "vid_002": 0.45, ...},
  "is_audio_query": true
}
```

---

## 3. AGENT PLANNING: LLM Decides Tool Strategy

### Key: The agent now actively reasons about tools

The LLM **sees the tool cards** and **chooses a strategy** based on cost/latency/effectiveness.

```python
# agent/nodes.py - NEW: tool_planner_agent

def tool_planner_agent(state: AgentState) -> dict:
    """
    Agent-driven planning: LLM decides which tools to use and in what order.
    """
    candidates = state["candidates"]
    query = state["query"]
    query_type = state["query_type"]  # from analyzer
    registry: ToolRegistry = state["tool_registry"]

    # Get uncertain videos (those below confidence threshold)
    uncertain = [c for c in candidates if c.confidence < CONFIDENCE_THRESHOLD]

    if not uncertain:
        return {"tool_plan": {}, "tool_strategy": "skip"}

    # ────────────────────────────────────────────────────────────────
    # Get suitable tools from registry based on query type
    # ────────────────────────────────────────────────────────────────
    suitable_tools = registry.get_suitable_tools(query, query_type)

    # Build rich tool descriptions from metadata
    tools_options = []
    for tool in suitable_tools:
        # Include learned performance from registry
        learned_patterns = tool.card.learned_patterns
        learned_str = f"Learned: {learned_patterns}" if learned_patterns else "No learned patterns yet"

        tools_options.append(f"""
Tool: {tool.card.name}
Description: {tool.card.description}
Cost: ${tool.card.cost:.4f} per video
Latency: ~{tool.card.latency_estimate:.1f}s
Success Rate: {tool.card.success_rate:.1%}
False Positive Rate: {tool.card.false_positive_rate:.1%}
{learned_str}
""")

    tools_desc = "\n".join(tools_options)

    # ────────────────────────────────────────────────────────────────
    # Build uncertain videos description
    # ────────────────────────────────────────────────────────────────
    uncertain_block = "\n".join(
        f"[{c.video_id}] confidence={c.confidence:.2f} | {c.description[:100]}..."
        for c in uncertain
    )

    # ────────────────────────────────────────────────────────────────
    # THE PROMPT: Agent reasons about tools strategically
    # ────────────────────────────────────────────────────────────────
    prompt = f"""You are a cost-aware tool planning agent for video retrieval.

User query: "{query}"
Query type: {query_type}
Total uncertain videos: {len(uncertain)}

=== AVAILABLE TOOLS ===
{tools_desc}

=== UNCERTAIN VIDEOS ===
{uncertain_block}

=== YOUR TASK ===
For each uncertain video, decide:
1. **Which tools to run** - choose from available tools to maximize confidence
2. **Execution strategy** - how to run them:
   - "sequential": run audio first (cheap), escalate to vlm if inconclusive
   - "parallel": run all tools at once
   - "adaptive": use learned patterns to pick best tools for this query type
3. **Escalation rules** - when to try additional tools (e.g., "if audio < 0.75, try vlm")

=== OPTIMIZATION GOALS ===
- Minimize cost (prefer cheaper tools)
- Minimize latency (prefer faster tools)
- Maximize accuracy (prefer higher success rate tools)
- Use learned patterns when available

=== EXAMPLES ===

For an "audio" query like "person sneezing":
- Strategy: sequential
- Videos: all → ["audio"]
- Escalation: "if audio score < 0.7, escalate to vlm"
- Reasoning: audio tool is perfect for this, cheaper, learned success rate 0.87 for sneezing queries

For a "visual" query like "red car parked":
- Strategy: sequential
- Videos: all → ["vlm"]
- Escalation: "none needed, vlm is definitive"
- Reasoning: audio irrelevant, vlm handles visual matching, cost acceptable for visual queries

For "mixed" query like "person laughing while watching TV":
- Strategy: adaptive
- Videos: all → ["audio", "vlm"]
- Escalation: "run audio first, if score >= 0.75 skip vlm, else run both"
- Reasoning: both modalities matter, learned data shows audio-first is cost-effective

=== YOUR RESPONSE ===
Respond ONLY with valid JSON (no markdown):
{{
  "strategy": "sequential|parallel|adaptive",
  "strategy_reasoning": "<1-2 sentences explaining why this strategy>",
  "tool_plan": {{
    "<video_id>": {{
      "tools": ["tool1", "tool2"],
      "tool_reasoning": "<why these tools for this video>",
      "sequence": "run tool1, if score >= 0.75 stop, else run tool2",
      "estimated_cost": 0.021,
      "estimated_latency": 10.5
    }},
    ...
  }},
  "overall_plan_cost": 0.105,
  "overall_plan_latency": 10.5
}}
"""

    print(f"\n{'─'*60}")
    print(f"[tool_planner_agent] Planning tools for {len(uncertain)} uncertain videos...")

    response = _llm.invoke(prompt)
    raw = response.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    parsed = json.loads(raw)

    print(f"[tool_planner_agent] Strategy: {parsed['strategy']}")
    print(f"[tool_planner_agent] Reasoning: {parsed['strategy_reasoning']}")
    print(f"[tool_planner_agent] Estimated cost: ${parsed['overall_plan_cost']:.4f}")
    print(f"[tool_planner_agent] Tool assignments:")
    for vid, plan in parsed["tool_plan"].items():
        print(f"  {vid}: {plan['tools']} → {plan['sequence']}")

    return {
        "tool_plan": parsed["tool_plan"],
        "tool_strategy": parsed["strategy"],
    }
```

**Example output for "person sneezing" query:**
```json
{
  "strategy": "sequential",
  "strategy_reasoning": "Audio query with learned success rate 0.87 for sneezing. Cheap, fast, sufficient.",
  "tool_plan": {
    "vid_001": {
      "tools": ["audio"],
      "tool_reasoning": "Audio perfect for detecting sneezing sound",
      "sequence": "run audio, if score >= 0.75 stop, else escalate to vlm",
      "estimated_cost": 0.001,
      "estimated_latency": 2.5
    },
    "vid_002": {
      "tools": ["audio"],
      "sequence": "run audio, if score >= 0.75 stop, else escalate to vlm",
      "estimated_cost": 0.001,
      "estimated_latency": 2.5
    }
  },
  "overall_plan_cost": 0.004,
  "overall_plan_latency": 5.0
}
```

---

## 4. TOOL EXECUTION: Actually Call Tools

Now the executor **runs tools according to the plan** but remains **flexible**.

```python
# agent/nodes.py - ENHANCED tool_executor

def tool_executor(state: AgentState) -> dict:
    """
    Execute tools according to the plan.
    Supports sequential, parallel, and adaptive strategies.
    """
    candidates = state["candidates"]
    tool_plan = state["tool_plan"]
    strategy = state.get("tool_strategy", "sequential")
    query = state["query"]
    registry: ToolRegistry = state["tool_registry"]

    total_cost = state.get("total_cost", 0.0)
    id_to_candidate = {c.video_id: c for c in candidates}

    print(f"\n{'─'*60}")
    print(f"[tool_executor] Strategy: {strategy}")

    for video_id, plan_entry in tool_plan.items():
        candidate = id_to_candidate.get(video_id)
        if not candidate:
            continue

        tools_list = plan_entry["tools"]
        sequence = plan_entry.get("sequence", "")

        print(f"\n[tool_executor] {video_id} — plan: {tools_list}")
        print(f"  sequence: {sequence}")

        video_t0 = time.perf_counter()

        # ────────────────────────────────────────────────────────────────
        # STRATEGY 1: Sequential
        # ────────────────────────────────────────────────────────────────
        if strategy == "sequential":
            _run_sequential(
                candidate, tools_list, query, registry,
                sequence, total_cost
            )

        # ────────────────────────────────────────────────────────────────
        # STRATEGY 2: Parallel
        # ────────────────────────────────────────────────────────────────
        elif strategy == "parallel":
            _run_parallel(candidate, tools_list, query, registry, total_cost)

        # ────────────────────────────────────────────────────────────────
        # STRATEGY 3: Adaptive
        # ────────────────────────────────────────────────────────────────
        elif strategy == "adaptive":
            _run_adaptive(candidate, tools_list, query, registry, total_cost)

        video_secs = time.perf_counter() - video_t0
        print(f"  [video total: {video_secs:.2f}s]")

    print(f"\n[tool_executor] Total cost so far: ${total_cost:.4f}")

    return {
        "candidates": list(id_to_candidate.values()),
        "total_cost": total_cost,
    }


def _run_sequential(candidate, tools_list, query, registry, sequence, total_cost):
    """
    Run tools one at a time. Parse sequence string to handle escalation.

    Example sequence: "run audio, if score >= 0.75 stop, else run vlm"
    """
    for i, tool_name in enumerate(tools_list):
        tool = registry.tools[tool_name]

        print(f"  → {tool_name} ...", end=" ", flush=True)
        t0 = time.perf_counter()

        # ✨ ACTUAL TOOL CALL ✨
        result = tool.call(candidate.video_path, query)

        elapsed = time.perf_counter() - t0
        candidate.tool_results[tool_name] = result
        total_cost += result["cost"]

        score = result.get("match_score", 0.0)
        print(f"score={score:.2f}  cost=${result['cost']:.3f}  time={elapsed:.2f}s")

        # Parse escalation logic from sequence string
        if _should_continue_escalation(sequence, i, score, tools_list):
            continue  # Try next tool
        else:
            break  # Sufficient, stop here


def _run_parallel(candidate, tools_list, query, registry, total_cost):
    """Run all tools concurrently."""
    from concurrent.futures import ThreadPoolExecutor

    print(f"  → Running {len(tools_list)} tools in parallel...")

    with ThreadPoolExecutor(max_workers=len(tools_list)) as executor:
        futures = {}
        for tool_name in tools_list:
            tool = registry.tools[tool_name]
            future = executor.submit(tool.call, candidate.video_path, query)
            futures[tool_name] = future

        # Collect results
        for tool_name, future in futures.items():
            result = future.result()
            candidate.tool_results[tool_name] = result
            total_cost += result["cost"]
            print(f"     {tool_name}: score={result['match_score']:.2f} cost=${result['cost']:.3f}")


def _run_adaptive(candidate, tools_list, query, registry, total_cost):
    """
    Use learned patterns to decide which tools to actually run.
    Example: if learned data shows audio success for this query type,
    skip vlm even though it's in the list.
    """
    query_topic = query.split()[0]  # simplified topic extraction

    actual_tools = []
    for tool_name in tools_list:
        tool = registry.tools[tool_name]

        # Check learned success rate for this tool on this query type
        if query_topic in tool.card.learned_patterns:
            learned_success = tool.card.learned_patterns[query_topic]
            if learned_success > 0.85:  # High success? Use it
                actual_tools.append(tool_name)
        else:
            # No learned data, use default success rate
            if tool.card.success_rate > 0.8:
                actual_tools.append(tool_name)

    print(f"  → Adaptive: selected {actual_tools} based on learned patterns")

    # Run the adapted tool list
    _run_sequential(candidate, actual_tools, query, registry, "", total_cost)
```

---

## 5. LEARNING: Record Performance

After execution, record what worked:

```python
# agent/nodes.py - NEW: learning node

def learn_from_execution(state: AgentState) -> dict:
    """
    After tools run, update the registry with performance data.
    This closes the learning loop.
    """
    candidates = state["candidates"]
    query = state["query"]
    registry: ToolRegistry = state["tool_registry"]

    query_topic = query.split()[0]  # simplified

    print(f"\n{'─'*60}")
    print(f"[learn] Recording tool performance for query topic: {query_topic}")

    for candidate in candidates:
        if not candidate.tool_results:
            continue

        for tool_name, result in candidate.tool_results.items():
            score = result.get("match_score", 0.0)
            was_effective = score > 0.7  # effectiveness threshold

            tool = registry.tools[tool_name]

            # Update learned patterns
            if query_topic not in tool.card.learned_patterns:
                tool.card.learned_patterns[query_topic] = []

            tool.card.learned_patterns[query_topic].append(score)

            # Compute rolling average
            avg_score = sum(tool.card.learned_patterns[query_topic]) / len(tool.card.learned_patterns[query_topic])

            print(f"  {tool_name} on '{query_topic}': score={score:.2f}, avg={avg_score:.2f}")

    return {"tool_registry": registry}
```

---

## 6. Complete Flow: End-to-End Example

### Input Query: "person sneezing"

```
START
  ↓
[query_analyzer]
  Query: "person sneezing"
  Query type: "audio" ← detects audio-focused query
  Uncertain videos: [vid_001, vid_003, vid_005]
  ↓
[tool_planner_agent] ← AGENT DECIDES
  "This is audio. Audio tool is cheap and has 0.87 success on sneezing."
  Plan: all videos → ["audio"]
  Strategy: "sequential"
  Sequence: "if audio >= 0.75, stop. Else run vlm"
  ↓
[tool_executor] ← EXECUTES ACCORDING TO PLAN
  vid_001:
    → audio.call(video_path, "person sneezing")
      score=0.82 (success! stop here)
  vid_003:
    → audio.call(video_path, "person sneezing")
      score=0.68 (inconclusive, escalate)
    → vlm.call(video_path, "person sneezing")
      score=0.75
  vid_005:
    → audio.call(video_path, "person sneezing")
      score=0.91 (success! stop here)
  ↓
[learn] ← UPDATE REGISTRY
  audio on "sneezing": recorded scores [0.82, 0.68, 0.91]
  Updated learned_patterns["sneezing"] = 0.80 average
  ↓
[re_ranker]
  Fuse scores and return top-k
  ↓
END
```

---

## Key Differences

| Aspect | Old Hardcoded | New Agent-Driven |
|--------|---------------|------------------|
| **Tool selection** | `if "audio" in tools` | Agent reads tool cards, reasons about fit |
| **Escalation** | `if score < 0.8: run_vlm=True` | Agent generates escalation rules in plan |
| **Learning** | None | Records performance per query type |
| **Parallelization** | Not supported | Agent can choose parallel/sequential/adaptive |
| **Cost optimization** | None | Agent optimizes across all candidates |
| **Flexibility** | None | Agent can add new tools without code changes |

---

## How to Add a New Tool

**Before (hardcoded):** Modify `tool_executor()`, update escalation logic, test.

**Now (agent-driven):** Just add a ToolCard and let the agent decide!

```python
# agent/tool_cards.py

NEW_TOOL_CARD = ToolCard(
    name="ocr",
    description="Optical Character Recognition - extracts and analyzes text from frames",
    cost=0.005,
    latency_estimate=3.0,
    suitable_for=["text_queries", "mixed_queries"],
    success_rate=0.88,
)

NEW_TOOL = Tool(card=NEW_TOOL_CARD, executor=call_ocr)

# In search.py:
registry.register(NEW_TOOL)

# That's it! Next query, agent sees OCR in tool registry and may choose it automatically.
```

