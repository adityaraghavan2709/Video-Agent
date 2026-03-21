"""
VASTRA search: loads descriptions.json, picks up to 20 candidates via
embedding similarity, runs the multi-path tool agent, returns top 5 with cost.

Usage:
    python search.py "your query here"
    python search.py --evaluate              # run all 4 ground-truth queries, compute mAP@5
"""

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx
from agent import retrieval_agent, VideoCandidate, AgentState

DESCRIPTIONS_FILE = Path("descriptions.json")
TEST_VIDEOS_DIR = Path("test_videos")
LOGS_DIR = Path("logs")
OPENROUTER_API_KEY = os.environ["OPENROUTER_API_KEY"]

# OpenRouter embedding model
EMBED_MODEL = "sentence-transformers/all-minilm-l6-v2"
TOP_CANDIDATES = 20
TOP_K = 5

# ── Ground truth: query → relevant video prefix ──────────────────────────────
GROUND_TRUTH = {
    "A person is sneezing": "c153",
    "A person pushing a running vacuum cleaner": "c137",
    "A person laughing audibly while watching TV": "c131",
    "Water streaming from a faucet into a sink": "c121_c139",
}


# ── Tool result serializer ────────────────────────────────────────────────────

def _serialize_tool_result(result: dict) -> dict:
    """Serialize a tool result dict for JSON logging, keeping all useful fields."""
    out = {}
    for k, v in result.items():
        if k == "tool_name":
            continue  # redundant with the key
        out[k] = v
    return out


# ── Logging helper ───────────────────────────────────────────────────────────

class _Tee:
    """Write to both stdout and a log file."""
    def __init__(self, log_path: Path):
        self._stdout = sys.stdout
        self._file = open(log_path, "w")

    def write(self, text):
        self._stdout.write(text)
        self._file.write(text)

    def flush(self):
        self._stdout.flush()
        self._file.flush()

    def close(self):
        self._file.close()


# ── Embeddings via OpenRouter ─────────────────────────────────────────────────

# OpenRouter pricing for sentence-transformers/all-minilm-l6-v2 ($/token)
_EMBED_COST_PER_TOKEN = 0.005 / 1_000_000


def get_embeddings(texts: list[str]) -> tuple[list[list[float]], float]:
    """Returns (embeddings, cost)."""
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
    embeddings = [d["embedding"] for d in data]

    usage = resp_json.get("usage", {})
    cost = usage.get("total_tokens", 0) * _EMBED_COST_PER_TOKEN
    return embeddings, cost


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    return dot / (na * nb + 1e-9)


def similarity_search(query: str, descriptions: dict[str, str], top_n: int) -> tuple[list[tuple[str, float]], float]:
    """Returns (top_n scored candidates, embedding_cost)."""
    texts = [query] + list(descriptions.values())
    video_ids = list(descriptions.keys())

    embeddings, embed_cost = get_embeddings(texts)
    query_vec = embeddings[0]
    doc_vecs = embeddings[1:]

    scored = [
        (vid_id, cosine_similarity(query_vec, doc_vec))
        for vid_id, doc_vec in zip(video_ids, doc_vecs)
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_n], embed_cost


# ── mAP@5 computation ────────────────────────────────────────────────────────

def average_precision_at_k(ranked_ids: list[str], relevant_prefix: str, k: int = 5) -> float:
    """
    Compute Average Precision at K.

    A video is relevant if its video_id starts with relevant_prefix.
    Precision is computed at every rank (hits / rank) and averaged over k.
    """
    hits = 0
    sum_precisions = 0.0

    for rank, vid_id in enumerate(ranked_ids[:k], 1):
        if vid_id.startswith(relevant_prefix):
            hits += 1
            sum_precisions += hits / rank

    return sum_precisions / hits if hits > 0 else 0.0


# ── Main search function ──────────────────────────────────────────────────────

def search(query: str, relevant_prefix: str | None = None) -> dict:
    """
    Run a single query. Returns a dict with results, cost, time, and optionally AP.
    """
    with open(DESCRIPTIONS_FILE) as f:
        descriptions: dict[str, str] = json.load(f)

    print(f"Embedding similarity search over {len(descriptions)} videos using {EMBED_MODEL}...")
    top_candidates, embed_cost = similarity_search(query, descriptions, TOP_CANDIDATES)
    print(f"Embedding cost: ${embed_cost:.6f}")

    candidates = [
        VideoCandidate(
            video_id=vid_id,
            video_path=str(TEST_VIDEOS_DIR / f"{vid_id}.mp4"),
            description=descriptions[vid_id],
            similarity_score=score,
        )
        for vid_id, score in top_candidates
    ]

    print(f"Top {TOP_CANDIDATES} candidates by similarity:")
    for i, c in enumerate(candidates, 1):
        print(f"  {i:2}. {c.video_id}  sim={c.similarity_score:.3f}")

    print(f"\nRunning agent (top_k={TOP_K})...\n")

    initial_state: AgentState = {
        "query": query,
        "top_k": TOP_K,
        "candidates": candidates,
        "tool_plan": [],
        "results": [],
        "total_cost": embed_cost,  # seed with embedding search cost
    }

    t0 = time.perf_counter()
    final_state = retrieval_agent(initial_state)
    elapsed = time.perf_counter() - t0

    # ── Results ───────────────────────────────────────────────────────────────
    results = final_state["results"]
    tool_plan = final_state.get("tool_plan", [])
    total_cost = final_state["total_cost"]
    ranked_ids = [r.video_id for r in results]

    print("\n" + "=" * 60)
    print(f"Query: '{query}'")
    print(f"Total cost (embedding + LLM + tools): ${total_cost:.6f}")
    print(f"Total time: {elapsed:.1f}s")

    # Show the paths the agent planned
    print(f"\nExploration paths planned ({len(tool_plan)}):")
    for i, path in enumerate(tool_plan, 1):
        print(f"  path {i}: [{', '.join(path)}]")

    print(f"\nTop {TOP_K} results:")
    for i, r in enumerate(results, 1):
        # Check relevance if ground truth provided
        relevant_mark = ""
        if relevant_prefix:
            relevant_mark = " ✓" if r.video_id.startswith(relevant_prefix) else " ✗"

        print(f"\n  {i}. {r.video_id}{relevant_mark}")
        print(f"     similarity={r.similarity_score:.3f}  final_score={r.confidence:.3f}")

        if r.tool_results:
            tools_used = list(r.tool_results.keys())
            print(f"     tools_used={tools_used}  ({len(tools_used)} tools ran)")
            for tool_name, result in r.tool_results.items():
                score = result.get("match_score", 0.0)
                print(f"     [{tool_name}] match_score={score:.2f}", end="")
                if "reason" in result:
                    print(f"  reason: {result['reason'][:100]}")
                elif "analysis" in result:
                    print(f"  analysis: {result['analysis'][:100]}")
                elif "objects_detected" in result:
                    print(f"  objects: {result['objects_detected'][:6]}")
                else:
                    print()
        else:
            print(f"     (no tools ran)")

    # Compute AP if ground truth provided
    ap = None
    if relevant_prefix:
        ap = average_precision_at_k(ranked_ids, relevant_prefix, TOP_K)
        print(f"\nAP@{TOP_K} = {ap:.4f}  (relevant prefix: {relevant_prefix})")

    print("=" * 60)

    return {
        "query": query,
        "ranked_ids": ranked_ids,
        "tool_plan": tool_plan,
        "total_cost": total_cost,
        "time_seconds": elapsed,
        "ap": ap,
        "results": [
            {
                "video_id": r.video_id,
                "final_score": r.confidence,
                "similarity_score": r.similarity_score,
                "tools_used": list(r.tool_results.keys()),
                "paths_explored": max(
                    (res.get("_path_index", 0) for res in r.tool_results.values()),
                    default=0,
                ),
                "tool_outputs": {
                    t: _serialize_tool_result(res)
                    for t, res in r.tool_results.items()
                },
            }
            for r in results
        ],
    }


# ── Evaluate all ground-truth queries ─────────────────────────────────────────

def evaluate():
    """Run all ground-truth queries, compute mAP@5, log everything."""
    LOGS_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"{timestamp}_evaluate.txt"

    original_stdout = sys.stdout
    tee = _Tee(log_path)
    sys.stdout = tee

    try:
        print(f"VASTRA Evaluation — {timestamp}")
        print(f"{'=' * 60}\n")

        all_results = []
        total_cost = 0.0
        total_time = 0.0

        for query, prefix in GROUND_TRUTH.items():
            print(f"\n{'#' * 60}")
            print(f"# Query: {query}")
            print(f"# Relevant prefix: {prefix}")
            print(f"{'#' * 60}\n")

            result = search(query, relevant_prefix=prefix)
            all_results.append(result)
            total_cost += result["total_cost"]
            total_time += result["time_seconds"]

        # ── Compute mAP@5 ────────────────────────────────────────────────────
        aps = [r["ap"] for r in all_results if r["ap"] is not None]
        map_at_5 = sum(aps) / len(aps) if aps else 0.0

        print(f"\n{'=' * 60}")
        print(f"EVALUATION SUMMARY")
        print(f"{'=' * 60}")
        print(f"\nPer-query results:")
        print(f"  {'Query':<50} {'AP@5':>8}  {'Cost':>10}  {'Time':>8}")
        print(f"  {'─'*50} {'─'*8}  {'─'*10}  {'─'*8}")
        for r in all_results:
            ap_str = f"{r['ap']:.4f}" if r['ap'] is not None else "N/A"
            print(f"  {r['query']:<50} {ap_str:>8}  ${r['total_cost']:>9.5f}  {r['time_seconds']:>6.1f}s")

            # Show ranked results with relevance marks
            prefix = GROUND_TRUTH.get(r["query"], "")
            ranked = r["ranked_ids"]
            marks = " ".join(
                f"{vid}{'✓' if vid.startswith(prefix) else '✗'}"
                for vid in ranked
            )
            print(f"    → {marks}")

            # Show paths
            paths_str = " → ".join(f"[{','.join(p)}]" for p in r["tool_plan"])
            print(f"    paths: {paths_str}")

        print(f"\n{'─'*60}")
        print(f"  mAP@{TOP_K}     = {map_at_5:.4f}")
        print(f"  Total cost  = ${total_cost:.5f}")
        print(f"  Total time  = {total_time:.1f}s")
        print(f"{'=' * 60}")

        # ── Save structured results to JSON ──────────────────────────────────
        json_path = LOGS_DIR / f"{timestamp}_evaluate.json"
        summary = {
            "timestamp": timestamp,
            "map_at_5": map_at_5,
            "total_cost": total_cost,
            "total_time_seconds": total_time,
            "queries": all_results,
        }
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2)

        print(f"\nLogs saved to: {log_path}")
        print(f"JSON saved to: {json_path}")

    finally:
        sys.stdout = original_stdout
        tee.close()

    # Print summary to actual stdout too
    print(f"\n{'=' * 60}")
    print(f"mAP@{TOP_K} = {map_at_5:.4f}  |  Cost: ${total_cost:.5f}  |  Time: {total_time:.1f}s")
    print(f"Logs: {log_path}")
    print(f"JSON: {json_path}")
    print(f"{'=' * 60}")

    return summary


# ── Single query with logging ─────────────────────────────────────────────────

def search_with_logging(query: str):
    """Run a single query with logging to file."""
    LOGS_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_query = query.replace(" ", "_")[:40]
    log_path = LOGS_DIR / f"{timestamp}_{safe_query}.txt"

    original_stdout = sys.stdout
    tee = _Tee(log_path)
    sys.stdout = tee

    try:
        # Check if this query has ground truth
        relevant_prefix = GROUND_TRUTH.get(query)
        result = search(query, relevant_prefix=relevant_prefix)
    finally:
        sys.stdout = original_stdout
        tee.close()

    print(f"\nResults logged to: {log_path}")
    return result


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--evaluate":
        evaluate()
    else:
        query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "a person sneezing"
        search_with_logging(query)
