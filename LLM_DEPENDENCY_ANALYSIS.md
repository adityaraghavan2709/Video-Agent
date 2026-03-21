# LLM & Description Dependency Analysis

> **Verdict: Yes, the concern is valid.** The agent has multiple LLM calls per run, and every decision about relevance and ranking is made by LLM judgment with no deterministic fallback.

---

## 1. Pre-Computed Descriptions (Foundation dependency)

**Where:** `descriptions.json`, consumed by embedding search
**Dependency:** The embedding similarity search uses these ~200-word descriptions to select the top-20 candidate pool. They were generated offline by Gemini 2.5 Flash and are fixed at retrieval time.

**Why this matters:**
- If a description omits or misdescribes a key detail, that video may not make the top-20 candidate pool
- Once in the pool, descriptions are no longer used for scoring — the agent is purely tool-driven
- Description quality varies: some are visually detailed, others emphasise setting over action

---

## 2. LLM Call 1: `tool_planner` — Path Generation (nodes.py)

**Model:** Gemini 2.5 Flash Lite
**What it does:** Analyzes the query and available tools to generate 5 exploration paths
**Critical decision it makes:** Which tools are tried and in what order — this directly controls cost and accuracy

**Why this is a problem:**
- The LLM must reason about tool suitability from metadata descriptions alone
- Path ordering determines cost — a bad first path wastes money on every candidate
- If the LLM misclassifies a query (e.g. treats an audio query as visual), the cheapest effective tool may not be tried first
- If JSON is malformed, falls back to running all tools sequentially (safe but expensive)
- A slight rephrasing of the prompt could shift path assignments significantly

---

## 3. LLM Call 2: Audio Relevance Judgement — `call_audio_ast` (tools.py)

**Model:** Gemini 2.5 Flash Lite
**What it does:** Receives raw AudioSet labels + scores and returns a `match_score` (0–1)
**Critical decision it makes:** Whether `match_score >= 0.80` (early stop, skip remaining paths) or `< 0.80` (continue to next path)

**Why this is a problem:**
- The LLM interprets AudioSet label names, which are often generic (`"Speech"`, `"Animal"`, `"Domestic animals, pets"`)
- The mapping from these labels to query relevance is entirely LLM judgment
- AudioSet has 527 classes — the LLM must bridge the gap between labels like `"Chuckle, chortle"` scoring 0.02 and a query about "audible laughter"
- The 0.80 early stop threshold is hard-coded, but `match_score` is a soft LLM estimate

---

## 4. LLM Call 3: YOLO Relevance Judgement — `call_yolo_detector` (tools.py)

**Model:** Gemini 2.5 Flash Lite
**What it does:** Receives detected object names and counts, returns a `match_score` (0–1)
**Critical decision it makes:** Same as audio — contributes to early stopping decision

**Why this is a problem:**
- YOLO only detects 80 COCO classes — many query-relevant concepts aren't in the class list
- Object presence doesn't imply action (detecting "person" doesn't confirm "sneezing")
- The LLM must infer activity from static object co-occurrence

---

## 5. LLM Call 4: VLM — `call_vlm_gemini` / `call_vlm_qwen` (tools.py)

**Model:** Gemini 2.5 Flash / Qwen 3.5 Flash
**What it does:** Looks at video frames and returns `match_score` (0–1)
**Critical decision it makes:** Most expensive tool — often the final evidence for ranking

**Why this is a problem:**
- VLMs only see static frames (16 for Gemini, 8 for Qwen) — cannot observe motion or hear audio
- Frame sampling is uniform — it doesn't seek out the most informative moments
- A video of someone laughing might only show neutral frames if the laughter happens between sampled frames
- Qwen is cheaper but less accurate (78% vs 90% success rate)

---

## 6. LLM Call 5: `re_ranker` — Final Ordering (nodes.py)

**Model:** Gemini 2.5 Flash Lite
**What it does:** Receives candidates pre-sorted by `max(match_score)` and produces final ranked list
**Critical decision it makes:** The final order returned to the user

**Why this is a problem:**
- Can return empty/malformed JSON (falls back to score order silently)
- When it does work, it can arbitrarily reorder candidates based on qualitative reasoning
- The re_ranker sees truncated evidence (150 chars) — may make decisions based on incomplete information

---

## Summary Table

| Dependency | Type | Where | Failure Mode |
|---|---|---|---|
| Pre-computed descriptions | Description quality | Embedding search | Silent: bad description → video excluded from candidate pool |
| `tool_planner` paths | LLM judgment | `nodes.py` | Wrong tool order → wasted cost or missed early stop |
| Audio relevance `match_score` | LLM judgment | `tools.py` | Wrong early stop decision |
| YOLO relevance `match_score` | LLM judgment | `tools.py` | Object presence ≠ action relevance |
| VLM `match_score` | LLM judgment | `tools.py` | Frame sampling misses key moments |
| `re_ranker` ordering | LLM judgment | `nodes.py` | Falls back silently; can arbitrarily reorder |

---

## What Is Actually Deterministic

For completeness, the parts of the pipeline that are **not** LLM-dependent:

- Embedding similarity search (cosine distance — fully deterministic)
- Early stop threshold check (`best_score >= 0.80` — deterministic given the score)
- AudioSet label extraction (local model inference — deterministic given input)
- YOLO object detection (local model inference — deterministic given input)
- Frame extraction (OpenCV — deterministic)
- Fallback sort in re_ranker (pure sort — deterministic)
- `confidence = max(match_scores)` (pure arithmetic)

**The deterministic parts handle data movement and arithmetic. Every decision about relevance and ranking is made by an LLM.**
