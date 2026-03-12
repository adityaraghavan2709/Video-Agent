# LLM & Description Dependency Analysis

> **Verdict: Yes, the concern is valid.** The agent has 5 LLM calls per run, and the quality of pre-computed descriptions is load-bearing throughout the entire pipeline. Several critical decisions are made entirely by LLM judgment with no deterministic fallback.

---

## 1. Pre-Computed Descriptions (Foundation dependency)

**Where:** `descriptions.json`, consumed by every node
**Dependency:** Every scoring, planning, and routing decision in the pipeline starts from these ~200-word descriptions. They were generated offline by Gemini 2.5 Flash and are fixed at retrieval time.

**Why this is a problem:**
- If a description omits or misdescribes a key detail (e.g. doesn't mention laughter is audible, or misidentifies a vacuum as a mop), the `query_analyzer` will score that video low from the start
- A video that takes the `finalize` fast path is ranked **entirely** on description quality — no visual or audio evidence ever corrects it
- The description is always 30% of the fused score even when tools ran — a bad description permanently depresses a relevant video's score
- Description quality varies: some are visually detailed, others emphasise setting over action

**Example from logs:** `c131_18` had a description mentioning a man on a couch with an infant — no mention of laughing or TV audio — so `query_analyzer` gave it 0.60. The audio tool later found laughter signals, but the description's 30% weight still dragged the fused score down.

---

## 2. LLM Call 1: `query_analyzer` — Description Scoring (nodes.py:43)

**Model:** Gemini 2.5 Flash Lite
**What it does:** Reads all 20 descriptions and assigns a `confidence` score (0–1) per video in a single call
**Critical decision it makes:** Whether a video clears the 0.75 threshold — which determines if it goes to tools or gets finalized directly

**Why this is a problem:**
- Scores are **subjective LLM judgements**, not computed metrics. The same description can score differently across runs or models
- The 0.75 threshold is hard-coded but the scores it's compared against are soft — a video scoring 0.74 vs 0.76 has a completely different pipeline path (tools vs. no tools)
- The entire `finalize` fast path (which scored perfect AP=1.0 for vacuum and laughing queries in the old run) depends on the LLM being consistently generous with high-confidence videos
- A single prompt processes all 20 descriptions at once — early descriptions in the block may anchor the LLM's scoring scale for later ones (order effects)
- If the LLM returns malformed JSON, `json.loads` raises and the whole run crashes — there is no fallback

**Also decides:** `is_audio_query` — a boolean that gates whether the audio tool is ever considered. If this is wrong (e.g. `False` for a query about vacuum noise), audio is never assigned and VLM bears the full burden.

---

## 3. LLM Call 2: `tool_planner` — Tool Assignment (nodes.py:141)

**Model:** Gemini 2.5 Flash Lite
**What it does:** For each uncertain video, decides `["audio"]`, `["vlm"]`, or `[]`
**Critical decision it makes:** Whether a video gets any tools at all, and which ones

**Why this is a problem:**
- Assigning `[]` means "description is sufficient" — the video's fate is sealed by description alone. In the current run, 15/19 uncertain videos got `[]`, meaning they were rejected purely on description quality
- There is no rule enforcing consistency: two videos with identical confidence scores can get different tool assignments depending on how the LLM reads their descriptions
- The LLM has to reason about cost trade-offs in natural language — this is fragile. A slight rephrasing of the prompt could shift assignments significantly
- If the LLM returns a video ID that doesn't exist in the candidate list, `id_to_candidate.get(video_id)` silently skips it — the video gets no tools and no correction
- If JSON is malformed, the whole node crashes with no fallback

---

## 4. LLM Call 3: Audio Relevance Judgement — `_run_audio` (nodes.py:200)

**Model:** Gemini 2.5 Flash Lite
**What it does:** Receives raw AudioSet labels + scores and returns a `match_score` (0–1)
**Critical decision it makes:** Whether `match_score >= 0.8` (skip VLM) or `< 0.8` (escalate to VLM)

**Why this is a problem:**
- The LLM is interpreting AudioSet label names, which are often generic (`"Speech"`, `"Animal"`, `"Domestic animals, pets"`). The mapping from these labels to query relevance is entirely LLM judgment
- The 0.8 escalation threshold is hard-coded, but `match_score` is a soft LLM estimate — the difference between 0.79 and 0.81 can save or cost $0.02
- In the laughing/TV run, `c131_18` got `match_score=0.70` from audio (below 0.80) and escalated to VLM, which then returned `match_score=0.00` — contradicting the audio signal entirely. The LLM's audio interpretation and the VLM's visual interpretation disagreed, and VLM's 0.4 weight dominated
- AudioSet has 527 classes — the LLM has to bridge the gap between a label like `"Chuckle, chortle"` scoring 0.02 and a query about "audible laughter". Whether it makes that connection depends on the prompt and model

---

## 5. LLM Call 4: VLM — `call_vlm_openrouter` (tools.py:51)

**Model:** Gemini 2.5 Flash
**What it does:** Looks at 16 frames and returns `match_score` (0–1)
**Critical decision it makes:** Contributes 40–70% of the fused score

**Why this is a problem:**
- The VLM only sees 16 static frames — it cannot observe motion, hear audio, or see what happens between frames. A video of someone laughing might only show neutral frames if the laughter happens between sampled frames
- Frame sampling is uniform — it doesn't seek out the most informative moments
- `match_score=0.00` was returned for `c131_18` (a video of a man watching TV with a baby) despite audio evidence of speech/laughter. The VLM saw no laughter in the frames and scored it zero, which dominated the fusion
- The VLM's analysis text (used by re_ranker) is free-form prose — its quality and relevance depends entirely on the model's interpretation of the query

---

## 6. LLM Call 5: `re_ranker` — Final Ordering (nodes.py:350)

**Model:** Gemini 2.5 Flash Lite
**What it does:** Receives candidates pre-sorted by fused score and produces final ranked list
**Critical decision it makes:** The final order returned to the user

**Why this is a problem:**
- In the current run, the re_ranker returned empty/malformed JSON and fell back to fused score order (logged as `"LLM parse failed"`) — meaning this LLM call failed silently and contributed nothing
- When it does work, it can arbitrarily reorder candidates based on qualitative reasoning that is not auditable or reproducible
- The instruction "only swap adjacent candidates" is a soft constraint — the LLM can ignore it
- The re_ranker sees truncated VLM analysis (150 chars) — it may make reordering decisions based on incomplete evidence

---

## Summary Table

| Dependency | Type | Where | Failure Mode |
|---|---|---|---|
| Pre-computed descriptions | Description quality | Every node | Silent: bad description → wrong score throughout |
| `query_analyzer` scoring | LLM judgment | `nodes.py:75` | Crash (bad JSON) or wrong routing (fast path vs tools) |
| `query_analyzer` `is_audio_query` | LLM judgment | `nodes.py:75` | Audio tool never considered if wrong |
| `tool_planner` assignments | LLM judgment | `nodes.py:168` | Videos silently skipped or wrong tool assigned |
| Audio relevance `match_score` | LLM judgment | `nodes.py:211` | Wrong escalation decision ($0.02 wasted or VLM skipped) |
| VLM `match_score` | LLM judgment | `tools.py:72` | Dominates fusion (40–70% weight) with no ground truth |
| `re_ranker` ordering | LLM judgment | `nodes.py:368` | Falls back silently; can arbitrarily reorder |

---

## What Is Actually Deterministic

For completeness, the parts of the pipeline that are **not** LLM-dependent:

- Embedding similarity search (cosine distance — fully deterministic)
- Score fusion formula (`_fuse_score` — pure arithmetic)
- Escalation threshold check (`match_score >= 0.8` — deterministic given the score)
- AudioSet label extraction (local model inference — deterministic given input)
- Frame extraction (OpenCV — deterministic)
- Fallback sort in re_ranker (pure sort — deterministic)

**The deterministic parts handle data movement and arithmetic. Every decision about relevance, routing, and ranking is made by an LLM.**
