"""
Example usage of the VASTRA retrieval agent.

Replace the VideoCandidate list with the output of your actual similarity search.
"""

from agent import retrieval_agent, VideoCandidate, AgentState


def search(query: str, candidates: list[VideoCandidate], top_k: int = 3) -> list[VideoCandidate]:
    initial_state: AgentState = {
        "query": query,
        "top_k": top_k,
        "candidates": candidates,
        "tool_plan": [],
        "results": [],
        "total_cost": 0.0,
    }

    final_state = retrieval_agent(initial_state)

    # ── Results ──────────────────────────────────────────────────────────────
    results = final_state["results"]
    tool_plan = final_state.get("tool_plan", [])

    print(f"\n[VASTRA] Query: '{query}'")
    print(f"[VASTRA] Total tool cost: ${final_state['total_cost']:.5f}")

    print(f"[VASTRA] Exploration paths planned ({len(tool_plan)}):")
    for i, path in enumerate(tool_plan, 1):
        print(f"  path {i}: [{', '.join(path)}]")

    print(f"[VASTRA] Top {top_k} results:")
    for i, r in enumerate(results, 1):
        tools_used = list(r.tool_results.keys()) if r.tool_results else []
        print(f"  {i}. {r.video_id}  score={r.confidence:.3f}  tools={tools_used}")
        for tool_name, result in r.tool_results.items():
            score = result.get("match_score", 0.0)
            detail = result.get("reason", result.get("analysis", ""))
            if detail:
                detail = f"  {detail[:100]}"
            print(f"     [{tool_name}] match_score={score:.2f}{detail}")

    return results


if __name__ == "__main__":
    # ── Demo with fake candidates ─────────────────────────────────────────────
    mock_candidates = [
        VideoCandidate(
            video_id="vid_001",
            video_path="/tmp/videos/001.mp4",
            description="A golden retriever running on a beach at sunset, waves in background.",
            similarity_score=0.91,
        ),
        VideoCandidate(
            video_id="vid_002",
            video_path="/tmp/videos/002.mp4",
            description="City street at night, cars passing, neon signs.",
            similarity_score=0.85,
        ),
        VideoCandidate(
            video_id="vid_003",
            video_path="/tmp/videos/003.mp4",
            description="A dog playing in a park, possibly barking.",
            similarity_score=0.80,
        ),
        VideoCandidate(
            video_id="vid_004",
            video_path="/tmp/videos/004.mp4",
            description="Outdoor nature scene, unclear animal sounds.",
            similarity_score=0.75,
        ),
        VideoCandidate(
            video_id="vid_005",
            video_path="/tmp/videos/005.mp4",
            description="Waves crashing on rocks, seagulls.",
            similarity_score=0.70,
        ),
    ]

    results = search(
        query="Find videos with a dog barking",
        candidates=mock_candidates,
        top_k=2,
    )
