"""
LangGraph node functions for similarity-based tool selection.

Flow: tool_selector → tool_executor → re_ranker

Tools are selected by embedding similarity between the query and tool
descriptions. Selected tools run on all candidates, and videos are ranked
by max tool score.
"""

from __future__ import annotations
import os
import time

import httpx

from .state import AgentState
from .tools import embedding_cost

# ── Embedding config (reuse the same model as search.py) ─────────────────────
OPENROUTER_API_KEY = os.environ["OPENROUTER_API_KEY"]
EMBED_MODEL = "sentence-transformers/all-minilm-l6-v2"

# How many tools to select per query
TOP_K_TOOLS = 2


# ── Embedding helpers ────────────────────────────────────────────────────────

def _get_embeddings(texts: list[str]) -> tuple[list[list[float]], float]:
    """Get embeddings via OpenRouter. Returns (embeddings, cost)."""
    resp = httpx.post(
        "https://openrouter.ai/api/v1/embeddings",
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        },
        json={"model": EMBED_MODEL, "input": texts},
        timeout=30,
    )
    resp.raise_for_status()
    resp_json = resp.json()
    data = resp_json["data"]
    data.sort(key=lambda x: x["index"])
    return [d["embedding"] for d in data], embedding_cost(resp_json)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    return dot / (na * nb + 1e-9)


# ── Node 1: tool_selector ───────────────────────────────────────────────────

def tool_selector(state: AgentState) -> dict:
    """
    Select top-k tools by embedding similarity between query and tool
    descriptions. No LLM call — purely vector-based selection.
    """
    query = state["query"]
    registry = state["tool_registry"]

    tool_names = list(registry.tools.keys())
    tool_descriptions = [registry.tools[name].card.description for name in tool_names]

    # Embed query + all tool descriptions in one batch
    texts = [query] + tool_descriptions
    embeddings, embed_cost = _get_embeddings(texts)
    query_vec = embeddings[0]
    tool_vecs = embeddings[1:]

    # Score each tool by similarity to query
    scored = []
    for name, tool_vec in zip(tool_names, tool_vecs):
        sim = _cosine_similarity(query_vec, tool_vec)
        scored.append((name, sim))

    scored.sort(key=lambda x: x[1], reverse=True)

    # Select top-k tools
    k = min(TOP_K_TOOLS, len(scored))
    selected = [name for name, _ in scored[:k]]

    print(f"\n{'─'*60}")
    print(f"[tool_selector] Query: '{query}'")
    print(f"[tool_selector] Tool similarities:")
    for name, sim in scored:
        marker = " ✓" if name in selected else ""
        print(f"  {name:<15} sim={sim:.4f}{marker}")
    print(f"[tool_selector] Selected {k} tools: {selected}")
    print(f"[tool_selector] Embedding cost: ${embed_cost:.7f}")

    return {
        "selected_tools": selected,
        "total_cost": state.get("total_cost", 0.0) + embed_cost,
    }


# ── Node 2: tool_executor ────────────────────────────────────────────────────

def tool_executor(state: AgentState) -> dict:
    """
    Run all selected tools on every candidate video.
    Each candidate's confidence = max match_score across all tools.
    """
    candidates = state["candidates"]
    selected_tools = state["selected_tools"]
    query = state["query"]
    registry = state["tool_registry"]
    total_cost = state.get("total_cost", 0.0)

    print(f"\n{'─'*60}")
    print(f"[tool_executor] Running {selected_tools} on {len(candidates)} candidates")

    for candidate in candidates:
        print(f"\n  {candidate.video_id}")
        video_t0 = time.perf_counter()
        best_score = 0.0

        for tool_name in selected_tools:
            tool = registry.tools.get(tool_name)
            if not tool:
                print(f"    {tool_name}: NOT FOUND, skipping")
                continue

            print(f"    {tool_name} ...", end=" ", flush=True)
            t0 = time.perf_counter()
            result = tool.call(candidate.video_path, query)
            elapsed = time.perf_counter() - t0

            result["_time_seconds"] = round(elapsed, 2)
            candidate.tool_results[tool_name] = result
            total_cost += result["cost"]
            best_score = max(best_score, result["match_score"])

            print(f"score={result['match_score']:.2f}  cost=${result['cost']:.5f}  ({elapsed:.1f}s)")

            if "reason" in result:
                print(f"           reason: {result['reason']}")
            if "analysis" in result:
                print(f"           analysis: {result['analysis'][:150]}")
            if "top_labels" in result:
                print(f"           labels: {[(e['label'], round(e['score'], 2)) for e in result['top_labels'][:3]]}")
            if "objects_detected" in result:
                print(f"           objects: {result['objects_detected'][:8]}")

            registry.record_performance(tool_name, query, result["match_score"])

        candidate.confidence = best_score
        video_secs = time.perf_counter() - video_t0
        tools_used = list(candidate.tool_results.keys())
        print(f"    → final_score={best_score:.2f}  tools={tools_used}  ({video_secs:.1f}s)")

    print(f"\n[tool_executor] Total cost so far: ${total_cost:.5f}")

    return {
        "candidates": candidates,
        "total_cost": total_cost,
    }


# ── Node 3: re_ranker ───────────────────────────────────────────────────────

def re_ranker(state: AgentState) -> dict:
    """
    Rank candidates by max tool score (confidence). Pure score-based,
    no LLM call.
    """
    candidates = state["candidates"]
    top_k = state["top_k"]

    # Sort by confidence descending
    ranked = sorted(candidates, key=lambda c: c.confidence, reverse=True)
    results = ranked[:top_k]

    # ── Display score breakdown ──────────────────────────────────────────────
    all_tool_names = sorted({t for c in candidates for t in c.tool_results})
    header = "  ".join(f"{t:>10}" for t in all_tool_names)

    print(f"\n{'─'*60}")
    print(f"[re_ranker] Score breakdown:")
    print(f"  {'video_id':<22} {header}  {'best':>6}")
    print(f"  {'─'*22} {'─' * (12 * len(all_tool_names))}  {'─'*6}")
    for c in ranked:
        tool_disps = []
        for t in all_tool_names:
            if t in c.tool_results:
                tool_disps.append(f"{c.tool_results[t]['match_score']:>10.2f}")
            else:
                tool_disps.append(f"{'—':>10}")
        tools_str = "  ".join(tool_disps)
        print(f"  {c.video_id:<22} {tools_str}  {c.confidence:>6.2f}")

    print(f"\n[re_ranker] Final top {top_k}:")
    for i, r in enumerate(results, 1):
        print(f"  {i}. {r.video_id:<22} score={r.confidence:.3f}")

    return {"results": results}
