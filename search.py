"""
VASTRA search: loads descriptions.json, picks up to 20 candidates via
embedding similarity, runs the agent, returns top 5 with cost.

Usage:
    python search.py "your query here"
"""

import json
import os
import sys
from pathlib import Path

import httpx
from agent import retrieval_agent, VideoCandidate, AgentState

DESCRIPTIONS_FILE = Path("descriptions.json")
TEST_VIDEOS_DIR = Path("test_videos")
OPENROUTER_API_KEY = os.environ["OPENROUTER_API_KEY"]

# OpenRouter embedding model
EMBED_MODEL = "sentence-transformers/all-minilm-l6-v2"
TOP_CANDIDATES = 20
TOP_K = 5


# ── Embeddings via OpenRouter ─────────────────────────────────────────────────

def get_embeddings(texts: list[str]) -> list[list[float]]:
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
    data = resp.json()["data"]
    data.sort(key=lambda x: x["index"])
    return [d["embedding"] for d in data]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    return dot / (na * nb + 1e-9)


def similarity_search(query: str, descriptions: dict[str, str], top_n: int) -> list[tuple[str, float]]:
    texts = [query] + list(descriptions.values())
    video_ids = list(descriptions.keys())

    embeddings = get_embeddings(texts)
    query_vec = embeddings[0]
    doc_vecs = embeddings[1:]

    scored = [
        (vid_id, cosine_similarity(query_vec, doc_vec))
        for vid_id, doc_vec in zip(video_ids, doc_vecs)
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_n]


# ── Main search function ──────────────────────────────────────────────────────

def search(query: str) -> list[VideoCandidate]:
    with open(DESCRIPTIONS_FILE) as f:
        descriptions: dict[str, str] = json.load(f)

    print(f"Embedding similarity search over {len(descriptions)} videos using {EMBED_MODEL}...")
    top_candidates = similarity_search(query, descriptions, TOP_CANDIDATES)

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
        "is_audio_query": False,
        "audio_keywords": [],
        "tool_plan": {},
        "results": [],
        "total_cost": 0.0,
    }

    final_state = retrieval_agent.invoke(initial_state)

    # ── Results ───────────────────────────────────────────────────────────────
    print("=" * 60)
    print(f"Query: '{query}'")
    print(f"Total tool cost incurred: ${final_state['total_cost']:.4f}")
    print(f"\nTop {TOP_K} results:")
    for i, r in enumerate(final_state["results"], 1):
        print(f"\n  {i}. {r.video_id}")
        print(f"     similarity={r.similarity_score:.3f}  confidence={r.confidence:.2f}")
        print(f"     description: {r.description[:120]}...")
        if r.tool_results:
            for tool_name, result in r.tool_results.items():
                if tool_name == "audio":
                    print(f"     [audio] present={result['present']}  "
                          f"matched={result['matched_keywords']}  "
                          f"score={result['best_match_score']:.2f}")
                elif tool_name == "vlm":
                    print(f"     [vlm] relevant={result['relevant']}  "
                          f"confidence={result['confidence']:.2f}")
                    print(f"     [vlm] {result['analysis'][:150]}...")
    print("=" * 60)

    return final_state["results"]


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "a person sneezing"
    search(query)
