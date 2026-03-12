"""
LangGraph node functions.

Each node receives the full AgentState and returns a dict of fields to update.
"""

from __future__ import annotations
import json
import os
import time

from langchain_openai import ChatOpenAI

from .state import AgentState, VideoCandidate
from .tools import call_vlm_openrouter, call_audio_ast, COST_VLM_OPENROUTER, COST_AUDIO_AST  # noqa: F401

# ── LLM used for reasoning (cheap, text-only) via OpenRouter ─────────────────
_llm = ChatOpenAI(
    model="google/gemini-2.5-flash-lite",   # swap to any text model on OpenRouter
    temperature=0,
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
)

CONFIDENCE_THRESHOLD = 0.75   # below this → agent seeks more evidence


# ── Node 1: query_analyzer ───────────────────────────────────────────────────

def query_analyzer(state: AgentState) -> dict:
    """
    Score each candidate's description against the query.
    Also detect if the query is audio-related.
    """
    candidates: list[VideoCandidate] = state["candidates"]
    query = state["query"]

    # Build a structured prompt asking the LLM to score all candidates at once
    descriptions_block = "\n".join(
        f"[{c.video_id}] {c.description}" for c in candidates
    )

    prompt = f"""You are a video retrieval assistant.

User query: "{query}"

Below are pre-computed descriptions for candidate videos. For each video, assign:
1. confidence (0.0–1.0): how confident you are this video matches the query based
   solely on its description.

Also answer:
- is_audio_query (true/false): does the query mention or imply anything that
  produces a recognisable sound? This includes:
  * explicit sound words ("barking", "music", "speech", "noise")
  * objects/actions with distinctive sounds ("vacuum cleaner", "running engine",
    "typing", "clapping", "alarm", "phone ringing", "TV playing")
  * environments known for characteristic audio ("kitchen", "construction site",
    "concert", "traffic")
  When in doubt, set true — it is cheaper to run the audio tool than the VLM.

Respond ONLY with valid JSON in this exact schema:
{{
  "scores": {{"<video_id>": <confidence_float>, ...}},
  "is_audio_query": bool
}}

Candidate descriptions:
{descriptions_block}
"""

    print(f"\n{'─'*60}")
    print(f"[query_analyzer] Query: '{query}'")
    print(f"[query_analyzer] Scoring {len(candidates)} candidates from description alone...")

    response = _llm.invoke(prompt)
    raw = response.content.strip()

    # Strip markdown code fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    parsed: dict = json.loads(raw)

    scores: dict[str, float] = parsed.get("scores", {})
    is_audio_query: bool = parsed.get("is_audio_query", False)

    # Apply confidence scores back to candidates
    updated_candidates = []
    for c in candidates:
        c.confidence = scores.get(c.video_id, 0.0)
        updated_candidates.append(c)

    print(f"[query_analyzer] is_audio_query={is_audio_query}")
    print(f"[query_analyzer] Confidence scores per video:")
    for c in sorted(updated_candidates, key=lambda x: x.confidence, reverse=True):
        bar = "█" * int(c.confidence * 20)
        flag = " ✓" if c.confidence >= CONFIDENCE_THRESHOLD else " ?"
        print(f"  {c.video_id:<22} {c.confidence:.2f}  {bar}{flag}")

    return {
        "candidates": updated_candidates,
        "is_audio_query": is_audio_query,
    }


# ── Node 2: tool_planner ─────────────────────────────────────────────────────

def tool_planner(state: AgentState) -> dict:
    """
    For candidates that are uncertain (below CONFIDENCE_THRESHOLD), decide
    which tools to run. Cost-aware ordering:
      - Audio query + uncertain → try audio tool first (cheap)
      - Visual ambiguity or audio insufficient → add VLM (expensive)
    The planner uses a simple LLM call to reason about which tool is needed.
    """
    candidates = state["candidates"]
    is_audio_query = state["is_audio_query"]
    query = state["query"]

    uncertain = [c for c in candidates if c.confidence < CONFIDENCE_THRESHOLD]

    if not uncertain:
        return {"tool_plan": {}}

    # Build tool options description for the LLM
    tools_desc = f"""Available tools (use the cheapest sufficient one):
1. "audio" — Audio Spectrogram Transformer. Cost: ${COST_AUDIO_AST:.3f}/video.
   Use when: query mentions specific sounds or audio events.
2. "vlm" — Heavy Vision-Language Model via OpenRouter. Cost: ${COST_VLM_OPENROUTER:.3f}/video.
   Use when: description is visually ambiguous and needs detailed frame analysis.
"""

    uncertain_block = "\n".join(
        f"[{c.video_id}] confidence={c.confidence:.2f} | description: {c.description}"
        for c in uncertain
    )

    prompt = f"""You are a cost-aware video retrieval agent.

User query: "{query}"
is_audio_query: {is_audio_query}

{tools_desc}

For each uncertain video below, choose the MINIMUM set of tools needed.
Rules:
- If the query is audio-related, assign "audio". The executor will automatically
  escalate to "vlm" if audio confidence is insufficient — do NOT pre-assign "vlm"
  for audio queries unless the description is also visually ambiguous.
- Assign "vlm" only for purely visual ambiguity with no audio relevance.
- If description is sufficient, assign [] (empty list).

Uncertain candidates:
{uncertain_block}

Respond ONLY with valid JSON:
{{"<video_id>": ["tool1", ...], ...}}
"""

    print(f"\n{'─'*60}")
    print(f"[tool_planner] {len(uncertain)} uncertain videos need more evidence:")
    for c in uncertain:
        print(f"  {c.video_id:<22} confidence={c.confidence:.2f}")

    response = _llm.invoke(prompt)
    raw = response.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    tool_plan: dict[str, list[str]] = json.loads(raw)

    print(f"[tool_planner] Tool assignments:")
    for vid_id, tools in tool_plan.items():
        tools_str = ", ".join(tools) if tools else "none (description sufficient)"
        print(f"  {vid_id:<22} → [{tools_str}]")

    return {"tool_plan": tool_plan}


# ── Node 3: tool_executor ────────────────────────────────────────────────────

AUDIO_SUFFICIENT_THRESHOLD = 0.8   # audio confidence above this → skip VLM


def _run_audio(candidate, query: str) -> tuple[dict, float, float]:
    """Run AST + LLM relevance judgement. Returns (result, cost, elapsed_seconds)."""
    t0 = time.perf_counter()
    ast_result = call_audio_ast(candidate.video_path)

    labels_str = "\n".join(
        f"  {e['label']} (score={e['score']:.2f})"
        for e in ast_result["top_labels"]
    )
    relevance_prompt = f"""Query: "{query}"

The Audio Spectrogram Transformer detected these sounds in the video:
{labels_str}

A label with score >= 0.5 is strongly present in the audio.
Based on these detected sounds, give a match_score: the probability (0.0=definitely not, 1.0=definitely yes) that this video's audio matches the query.

Respond ONLY with valid JSON:
{{"match_score": 0.0-1.0, "reason": "<one sentence>"}}"""

    llm_resp = _llm.invoke(relevance_prompt)
    raw = llm_resp.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    relevance = json.loads(raw.strip())

    elapsed = time.perf_counter() - t0
    return {**ast_result, **relevance}, ast_result["cost"], elapsed


def tool_executor(state: AgentState) -> dict:
    """
    Execute tools for each uncertain video with escalation logic:
      1. Run audio tool first (cheap) if assigned.
      2. If audio confidence >= AUDIO_SUFFICIENT_THRESHOLD → resolved, skip VLM.
      3. Otherwise escalate to VLM (expensive).
    """
    candidates = state["candidates"]
    tool_plan = state["tool_plan"]
    query = state["query"]
    total_cost = state.get("total_cost", 0.0)

    id_to_candidate = {c.video_id: c for c in candidates}

    print(f"\n{'─'*60}")
    for video_id, tools in tool_plan.items():
        candidate = id_to_candidate.get(video_id)
        if not candidate or not tools:
            continue

        print(f"[tool_executor] {video_id} — plan: {tools}")
        video_t0 = time.perf_counter()
        run_vlm = "vlm" in tools  # may be upgraded to True after audio

        # ── Step 1: audio (cheap) ─────────────────────────────────────────
        if "audio" in tools:
            print(f"  → audio AST ...", end=" ", flush=True)
            result, cost, audio_secs = _run_audio(candidate, query)
            candidate.tool_results["audio"] = result
            total_cost += cost
            print(f"match_score={result['match_score']:.2f}  cost=${cost:.3f}  time={audio_secs:.2f}s")
            print(f"     reason: {result['reason']}")
            print(f"     top labels: {[(e['label'], e['score']) for e in result['top_labels'][:3]]}")

            if result["match_score"] >= AUDIO_SUFFICIENT_THRESHOLD:
                video_secs = time.perf_counter() - video_t0
                print(f"  ✓ audio match_score {result['match_score']:.2f} >= {AUDIO_SUFFICIENT_THRESHOLD} — skipping VLM  [video total: {video_secs:.2f}s]")
                continue

            # Audio inconclusive — escalate to VLM
            print(f"  ~ audio inconclusive ({result['match_score']:.2f}) — escalating to VLM")
            run_vlm = True

        # ── Step 2: VLM (expensive) — assigned directly or escalated from audio ─
        if run_vlm:
            print(f"  → VLM analysis ...", end=" ", flush=True)
            vlm_t0 = time.perf_counter()
            result = call_vlm_openrouter(candidate.video_path, query)
            vlm_secs = time.perf_counter() - vlm_t0
            candidate.tool_results["vlm"] = result
            total_cost += result["cost"]
            print(f"match_score={result['match_score']:.2f}  cost=${result['cost']:.3f}  time={vlm_secs:.2f}s")
            print(f"     analysis: {result['analysis'][:200]}")

        video_secs = time.perf_counter() - video_t0
        print(f"  [video total: {video_secs:.2f}s]")

    print(f"[tool_executor] Running cost so far: ${total_cost:.4f}")

    return {
        "candidates": list(id_to_candidate.values()),
        "total_cost": total_cost,
    }


# ── Node 4: re_ranker ────────────────────────────────────────────────────────

def _fuse_score(candidate: VideoCandidate) -> float:
    """
    Compute a deterministic fused score from all available evidence.

    Weights:
      description-only (no tools ran): 1.0 × description_confidence
      audio ran:   description 0.3 + audio 0.3  (+ vlm 0.4 if also ran)
      vlm ran:     description 0.3 + vlm 0.7    (audio not run)
      both ran:    description 0.3 + audio 0.3 + vlm 0.4

    VLM contributes match_score directly (0=no match, 1=full match).
    """
    desc = candidate.confidence
    audio = candidate.tool_results.get("audio")
    vlm   = candidate.tool_results.get("vlm")

    vlm_score = vlm["match_score"] if vlm else None
    audio_score = audio["match_score"] if audio else None

    if audio_score is not None and vlm_score is not None:
        score = 0.3 * desc + 0.3 * audio_score + 0.4 * vlm_score
    elif vlm_score is not None:
        score = 0.3 * desc + 0.7 * vlm_score
    elif audio_score is not None:
        score = 0.3 * desc + 0.7 * audio_score
    else:
        score = desc

    return round(score, 4)


def re_ranker(state: AgentState) -> dict:
    """
    Fuse description + audio + VLM scores deterministically, then ask the LLM
    to resolve ties and apply any final reasoning, returning the top-k.
    """
    candidates = state["candidates"]
    query = state["query"]
    top_k = state["top_k"]

    # ── Step 1: compute fused scores ─────────────────────────────────────────
    for c in candidates:
        c.confidence = _fuse_score(c)

    # ── Step 2: build evidence block for LLM tie-breaking ────────────────────
    evidence_block = []
    for c in sorted(candidates, key=lambda x: x.confidence, reverse=True):
        parts = [f"[{c.video_id}] fused_score={c.confidence:.3f}"]
        if "audio" in c.tool_results:
            ar = c.tool_results["audio"]
            parts.append(
                f"  audio: match_score={ar['match_score']:.2f}  reason={ar['reason']}"
            )
        if "vlm" in c.tool_results:
            vr = c.tool_results["vlm"]
            parts.append(
                f"  vlm:   match_score={vr['match_score']:.2f}  analysis={vr['analysis'][:150]}"
            )
        evidence_block.append("\n".join(parts))

    prompt = f"""You are a video retrieval re-ranker.

User query: "{query}"

Each candidate has a pre-computed fused_score (0–1) combining description,
audio, and VLM evidence. Your job:
1. Accept the fused_score ordering unless you see a clear reason to swap adjacent
   candidates (e.g. VLM analysis directly contradicts the query despite a high score).
2. Prefer videos with higher VLM match_score when fused scores are close.
3. Return exactly {top_k} video IDs.

Candidates (pre-sorted by fused_score):
{chr(10).join(evidence_block)}

Respond ONLY with valid JSON:
{{"ranked": ["video_id_1", "video_id_2", ...]}}
"""

    response = _llm.invoke(prompt)
    raw = response.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    try:
        parsed = json.loads(raw)
        ranked_ids: list[str] = parsed["ranked"][:top_k]
        id_to_candidate = {c.video_id: c for c in candidates}
        results = [id_to_candidate[vid_id] for vid_id in ranked_ids if vid_id in id_to_candidate]
        if not results:
            raise ValueError("empty ranked list")
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        print(f"[re_ranker] LLM parse failed ({e}) — falling back to fused score order")
        id_to_candidate = {c.video_id: c for c in candidates}
        results = sorted(candidates, key=lambda c: c.confidence, reverse=True)[:top_k]

    print(f"\n{'─'*60}")
    print(f"[re_ranker] Score breakdown (all candidates):")
    print(f"  {'video_id':<22} {'desc':>6}  {'audio':>6}  {'vlm':>6}  {'fused':>6}  tools")
    print(f"  {'─'*22} {'─'*6}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*20}")
    for c in sorted(candidates, key=lambda x: x.confidence, reverse=True):
        audio = c.tool_results.get("audio")
        vlm   = c.tool_results.get("vlm")

        # raw description score: back-calculate from state before fusion
        # (stored in similarity_score is sim, not desc — desc was overwritten by fusion)
        # We re-derive individual contributions for display only
        audio_disp = f"{audio['match_score']:.2f}" if audio else "  —  "
        vlm_disp   = f"{vlm['match_score']:.2f}" if vlm else "  —  "
        tools_ran  = "/".join(c.tool_results.keys()) or "none"

        print(f"  {c.video_id:<22} {c.similarity_score:>6.2f}  {audio_disp:>6}  {vlm_disp:>6}  {c.confidence:>6.3f}  [{tools_ran}]")

    print(f"\n[re_ranker] Final top {top_k}:")
    for i, r in enumerate(results, 1):
        print(f"  {i}. {r.video_id:<22} fused={r.confidence:.3f}")

    return {"results": results}


# ── Node 5: finalize ─────────────────────────────────────────────────────────

def finalize(state: AgentState) -> dict:
    """
    If all top-k candidates were already confident, just pick the top-k
    by confidence score directly without touching tool results.
    """
    candidates = state["candidates"]
    top_k = state["top_k"]

    sorted_candidates = sorted(candidates, key=lambda c: c.confidence, reverse=True)
    results = sorted_candidates[:top_k]

    print(f"\n{'─'*60}")
    print(f"[finalize] All top-{top_k} candidates were confident — skipping tools.")
    print(f"[finalize] Returning top {top_k} by confidence:")
    for i, r in enumerate(results, 1):
        print(f"  {i}. {r.video_id:<22} confidence={r.confidence:.2f}")

    return {"results": results}
