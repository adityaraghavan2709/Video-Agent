"""
LangGraph node functions for multi-path tool exploration.

Flow: tool_planner → tool_executor → re_ranker

No description scoring — the agent explores videos purely through tools,
running up to MAX_PATHS unique tool paths per video and stopping early
once confident.
"""

from __future__ import annotations
import json
import os
import time

from langchain_openai import ChatOpenAI

from .state import AgentState, VideoCandidate

# ── LLM used for reasoning (cheap, text-only) via OpenRouter ─────────────────
_llm = ChatOpenAI(
    model="google/gemini-2.5-flash-lite",   # swap to any text model on OpenRouter
    temperature=0,
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
)

MAX_PATHS = 5              # maximum exploration paths per video
PATH_CONFIDENCE = 0.80     # stop exploring paths when best score reaches this

# OpenRouter pricing for google/gemini-2.5-flash-lite ($/token)
_REASONING_LLM_COST_PER_INPUT_TOKEN  = 0.10 / 1_000_000
_REASONING_LLM_COST_PER_OUTPUT_TOKEN = 0.40 / 1_000_000


def _llm_cost(response) -> float:
    """Compute the cost of a single LangChain LLM response using its usage metadata."""
    usage = getattr(response, "usage_metadata", None)
    if not usage:
        return 0.0
    input_tokens  = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)
    cost = (input_tokens  * _REASONING_LLM_COST_PER_INPUT_TOKEN
          + output_tokens * _REASONING_LLM_COST_PER_OUTPUT_TOKEN)
    print(f"  [llm_cost] {input_tokens} in + {output_tokens} out = ${cost:.6f}")
    return cost


def _extract_json(raw: str) -> dict:
    """Extract JSON from an LLM response, handling code fences and extra text."""
    raw = raw.strip()

    # Strip markdown code fences: ```json ... ``` or ``` ... ```
    if "```" in raw:
        parts = raw.split("```")
        for part in parts[1:]:  # skip text before first fence
            candidate = part.strip()
            if candidate.startswith("json"):
                candidate = candidate[4:].strip()
            if candidate and candidate[0] in "{[":
                raw = candidate
                break

    # Try to find JSON object in the text
    raw = raw.strip()
    if not raw or raw[0] not in "{[":
        # Look for first { or [ in the string
        for i, ch in enumerate(raw):
            if ch in "{[":
                raw = raw[i:]
                break

    return json.loads(raw)


# ── Node 1: tool_planner ─────────────────────────────────────────────────────

def tool_planner(state: AgentState) -> dict:
    """
    Analyze the query and available tools to generate up to MAX_PATHS
    exploration paths. Each path is a unique combination of tools.

    Paths are query-level (same for all candidate videos) and ordered
    from cheapest / most-likely-to-succeed first.

    The executor will apply these paths to every candidate video,
    stopping early per video once confident.
    """
    query = state["query"]
    registry = state["tool_registry"]

    tools_desc = registry.to_planner_description()

    tool_names = list(registry.tools.keys())

    prompt = f"""You are a cost-aware video retrieval agent.

User query: "{query}"

{tools_desc}

Create exactly {MAX_PATHS} exploration paths to determine if a video matches the query.
Each path is a list of 1 or MORE tools to run together in that exploration step.
The executor will try paths IN ORDER on each candidate video, stopping early once
the best confidence score >= {PATH_CONFIDENCE} is reached.

A path can contain any number of tools (1, 2, 3, or even all {len(tool_names)} tools).
Running multiple tools in one path gives richer evidence for that exploration step.
Tools already run in a previous path are automatically skipped (not re-run).

Rules:
- Create exactly {MAX_PATHS} paths — use all {MAX_PATHS} slots
- Each path must be a UNIQUE combination (no duplicate paths)
- Paths should ESCALATE in breadth and cost:
  * Path 1: 1 cheap tool most likely to answer the query
  * Path 2: 1-2 different or complementary tools
  * Path 3: 2-3 tools combining different modalities (audio + visual)
  * Path 4-5: Broader combinations including expensive tools
- Consider the query carefully:
  * Audio content (sounds, music, speech) → start with audio tools
  * Visual content (objects, people, scenes) → start with yolo / visual tools
  * Complex or ambiguous → combine audio + visual tools in later paths
- Only use tool names from: {tool_names}

Example for a query about "dog barking in park":
{{"paths": [["audio"], ["yolo"], ["audio", "yolo"], ["yolo", "vlm_qwen"], ["audio", "yolo", "vlm_gemini"]]}}

Respond ONLY with valid JSON:
{{"paths": [["tool1"], ["tool2", "tool3"], ["tool1", "tool2", "tool3"], ...]}}
"""

    print(f"\n{'─'*60}")
    print(f"[tool_planner] Query: '{query}'")
    print(f"[tool_planner] Available tools: {list(registry.tools.keys())}")
    print(f"[tool_planner] Generating up to {MAX_PATHS} exploration paths...")

    response = _llm.invoke(prompt)
    raw = response.content.strip()
    print(f"[tool_planner] Raw LLM response:\n{raw[:500]}")

    planner_cost = _llm_cost(response)
    print(f"[tool_planner] LLM call cost: ${planner_cost:.6f}")

    try:
        parsed = _extract_json(raw)
    except json.JSONDecodeError as e:
        print(f"[tool_planner] JSON parse failed: {e}")
        print(f"[tool_planner] Falling back to all tools sequentially")
        all_tools = list(registry.tools.keys())
        parsed = {"paths": [[t] for t in all_tools]}

    paths: list[list[str]] = parsed["paths"][:MAX_PATHS]

    print(f"[tool_planner] {len(paths)} paths planned:")
    for i, path in enumerate(paths, 1):
        est_cost = registry.estimate_cost(path)
        print(f"  path {i}: [{', '.join(path)}]  est_cost=${est_cost:.5f}/video")

    return {"tool_plan": paths, "total_cost": planner_cost}


# ── Node 2: tool_executor ────────────────────────────────────────────────────

def tool_executor(state: AgentState) -> dict:
    """
    Apply exploration paths to every candidate video.

    For each video:
      1. Iterate through paths in order (cheapest first)
      2. Run each tool in the path (skip if already run in a previous path)
      3. Compute best_score = max match_score across ALL tools run so far
      4. If best_score >= PATH_CONFIDENCE → stop early, move to next video
      5. After all paths (or early stop), store best_score as confidence
    """
    candidates = state["candidates"]
    paths = state["tool_plan"]
    query = state["query"]
    registry = state["tool_registry"]
    total_cost = state.get("total_cost", 0.0)

    print(f"\n{'─'*60}")
    print(f"[tool_executor] Running {len(paths)} paths on {len(candidates)} candidates")

    for candidate in candidates:
        print(f"\n  {candidate.video_id}")
        video_t0 = time.perf_counter()
        best_score = 0.0

        for path_idx, path in enumerate(paths, 1):
            print(f"    path {path_idx}/{len(paths)}: [{', '.join(path)}]")

            for tool_name in path:
                # Skip tools already run in a previous path
                if tool_name in candidate.tool_results:
                    prev = candidate.tool_results[tool_name]["match_score"]
                    print(f"      {tool_name}: reusing (score={prev:.2f})")
                    best_score = max(best_score, prev)
                    continue

                tool = registry.tools.get(tool_name)
                if not tool:
                    print(f"      {tool_name}: NOT FOUND, skipping")
                    continue

                print(f"      {tool_name} ...", end=" ", flush=True)
                t0 = time.perf_counter()
                result = tool.call(candidate.video_path, query)
                elapsed = time.perf_counter() - t0

                result["_path_index"] = path_idx
                result["_time_seconds"] = round(elapsed, 2)
                candidate.tool_results[tool_name] = result
                total_cost += result["cost"]
                best_score = max(best_score, result["match_score"])

                print(f"score={result['match_score']:.2f}  cost=${result['cost']:.5f}  ({elapsed:.1f}s)")

                # Print tool-specific details
                if "reason" in result:
                    print(f"             reason: {result['reason']}")
                if "analysis" in result:
                    print(f"             analysis: {result['analysis'][:150]}")
                if "top_labels" in result:
                    print(f"             labels: {[(e['label'], round(e['score'], 2)) for e in result['top_labels'][:3]]}")
                if "objects_detected" in result:
                    print(f"             objects: {result['objects_detected'][:8]}")

                # Record performance
                registry.record_performance(tool_name, query, result["match_score"])

            # Early exit if confident
            if best_score >= PATH_CONFIDENCE:
                print(f"    ✓ best_score={best_score:.2f} >= {PATH_CONFIDENCE} — stopping ({path_idx}/{len(paths)} paths)")
                break

        # Store final score
        candidate.confidence = best_score
        video_secs = time.perf_counter() - video_t0
        tools_used = list(candidate.tool_results.keys())
        print(f"    → final_score={best_score:.2f}  tools={tools_used}  ({video_secs:.1f}s)")

    print(f"\n[tool_executor] Total cost so far: ${total_cost:.5f}")

    return {
        "candidates": candidates,
        "total_cost": total_cost,
    }


# ── Node 3: re_ranker ────────────────────────────────────────────────────────

def re_ranker(state: AgentState) -> dict:
    """
    Rank candidates by their best tool score, with LLM tie-breaking.
    """
    candidates = state["candidates"]
    query = state["query"]
    top_k = state["top_k"]

    # ── Step 1: build evidence block for LLM ─────────────────────────────────
    evidence_block = []
    for c in sorted(candidates, key=lambda x: x.confidence, reverse=True):
        parts = [f"[{c.video_id}] best_score={c.confidence:.3f}"]
        for tool_name, result in c.tool_results.items():
            score_str = f"score={result['match_score']:.2f}"
            detail = ""
            if "reason" in result:
                detail = f"  reason={result['reason'][:100]}"
            elif "analysis" in result:
                detail = f"  analysis={result['analysis'][:100]}"
            elif "objects_detected" in result:
                detail = f"  objects={result['objects_detected'][:5]}"
            parts.append(f"  {tool_name}: {score_str}{detail}")
        evidence_block.append("\n".join(parts))

    prompt = f"""You are a video retrieval re-ranker.

User query: "{query}"

Each candidate video was analyzed by tools. Each has a best_score (0–1) which is
the highest match_score from any tool that ran. Your job:
1. Accept the score ordering unless tool evidence clearly contradicts
   the ranking (e.g. a tool's analysis says "no match" despite a high score).
2. When scores are close, prefer candidates with stronger or more consistent
   tool evidence across multiple tools.
3. Return exactly {top_k} video IDs.

Candidates (pre-sorted by best_score):
{chr(10).join(evidence_block)}

Respond ONLY with valid JSON:
{{"ranked": ["video_id_1", "video_id_2", ...]}}
"""

    print(f"\n{'─'*60}")
    print(f"[re_ranker] Ranking {len(candidates)} candidates for top {top_k}...")

    response = _llm.invoke(prompt)
    raw = response.content.strip()
    print(f"[re_ranker] Raw LLM response:\n{raw[:500]}")

    reranker_cost = _llm_cost(response)
    print(f"[re_ranker] LLM call cost: ${reranker_cost:.6f}")

    try:
        parsed = _extract_json(raw)
        ranked_ids: list[str] = parsed["ranked"][:top_k]
        id_to_candidate = {c.video_id: c for c in candidates}
        results = [id_to_candidate[vid_id] for vid_id in ranked_ids if vid_id in id_to_candidate]
        if not results:
            raise ValueError("empty ranked list")
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        print(f"[re_ranker] LLM parse failed ({e}) — falling back to score order")
        results = sorted(candidates, key=lambda c: c.confidence, reverse=True)[:top_k]

    # ── Display ──────────────────────────────────────────────────────────────
    all_tool_names = sorted({t for c in candidates for t in c.tool_results})
    header = "  ".join(f"{t:>10}" for t in all_tool_names)

    print(f"\n[re_ranker] Score breakdown:")
    print(f"  {'video_id':<22} {header}  {'best':>6}  paths")
    print(f"  {'─'*22} {'─' * (12 * len(all_tool_names))}  {'─'*6}  {'─'*6}")
    for c in sorted(candidates, key=lambda x: x.confidence, reverse=True):
        tool_disps = []
        for t in all_tool_names:
            if t in c.tool_results:
                tool_disps.append(f"{c.tool_results[t]['match_score']:>10.2f}")
            else:
                tool_disps.append(f"{'—':>10}")
        tools_str = "  ".join(tool_disps)
        n_tools = len(c.tool_results)
        print(f"  {c.video_id:<22} {tools_str}  {c.confidence:>6.2f}  {n_tools}")

    print(f"\n[re_ranker] Final top {top_k}:")
    for i, r in enumerate(results, 1):
        print(f"  {i}. {r.video_id:<22} score={r.confidence:.3f}")

    total_cost = state.get("total_cost", 0.0) + reranker_cost
    print(f"\n[re_ranker] Grand total cost (all nodes + tools): ${total_cost:.6f}")

    return {"results": results, "total_cost": total_cost}
