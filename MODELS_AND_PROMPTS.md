# VASTRA Agent — Models & Prompts Reference

Every model call and prompt used in the agent, in execution order.

---

## 0. Embedding Search (`search.py`)

**Model:** `sentence-transformers/all-minilm-l6-v2`
**Provider:** OpenRouter `/v1/embeddings`
**Input:** Query string + all video descriptions (up to 39 texts in one batch)
**Output:** Embedding vectors → cosine similarity → top-20 candidates

No prompt — pure embedding API call.

---

## 1. tool_planner (`nodes.py`)

**Model:** `google/gemini-2.5-flash-lite`
**Provider:** OpenRouter (via LangChain `ChatOpenAI`)
**Called once per query**

**Prompt:**
```
You are a cost-aware video retrieval agent.

User query: "{query}"

{tools_desc from registry}

Create exactly 5 exploration paths to determine if a video matches the query.
Each path is a list of 1 or MORE tools to run together in that exploration step.
The executor will try paths IN ORDER on each candidate video, stopping early once
the best confidence score >= 0.80 is reached.

A path can contain any number of tools (1, 2, 3, or even all tools).
Running multiple tools in one path gives richer evidence for that exploration step.
Tools already run in a previous path are automatically skipped (not re-run).

Rules:
- Create exactly 5 paths — use all 5 slots
- Each path must be a UNIQUE combination (no duplicate paths)
- Paths should ESCALATE in breadth and cost:
  * Path 1: 1 cheap tool most likely to answer the query
  * Path 2: 1-2 different or complementary tools
  * Path 3: 2-3 tools combining different modalities (audio + visual)
  * Path 4-5: Broader combinations including expensive tools
- Consider the query carefully:
  * Audio content → start with audio tools
  * Visual content → start with yolo / visual tools
  * Complex or ambiguous → combine audio + visual tools in later paths
- Only use tool names from: {tool_names}

Respond ONLY with valid JSON:
{"paths": [["tool1"], ["tool2", "tool3"], ["tool1", "tool2", "tool3"], ...]}
```

**Output schema:**
```json
{
  "paths": [["audio"], ["yolo"], ["audio", "yolo"], ["yolo", "vlm_qwen"], ["audio", "yolo", "vlm_gemini"]]
}
```

---

## 2. Audio AST — `call_audio_ast` (`tools.py`)

**Model:** `MIT/ast-finetuned-audioset-10-10-0.4593`
**Provider:** Local (HuggingFace transformers)
**Called once per video when audio tool is in the active path**

No prompt — pure model inference. Takes the video's audio waveform (16kHz mono), returns top-20 AudioSet classification labels with confidence scores.

Then an LLM judges relevance:

**Audio Relevance Prompt:**
```
Query: "{query}"

The Audio Spectrogram Transformer detected these sounds in the video:
  {label} (score={score})
  ...

A label with score >= 0.5 is strongly present in the audio.
Based on these detected sounds, give a match_score: the probability (0.0=definitely not, 1.0=definitely yes) that this video's audio matches the query.

Respond ONLY with valid JSON:
{"match_score": 0.0-1.0, "reason": "<one sentence>"}
```

**Output schema:**
```json
{
  "match_score": 0.85,
  "reason": "Sneezing detected with high probability.",
  "top_labels": [{"label": "Sneeze", "score": 0.87}, ...],
  "cost": 0.000112
}
```

`cost` = $0.0001 (local AST inference) + actual LLM judgement tokens × flash-lite pricing ($0.10/$0.40 per 1M).

---

## 3. YOLO Object Detection — `call_yolo_detector` (`tools.py`)

**Model:** YOLOv8 Nano (`yolov8n.pt`)
**Provider:** Local (ultralytics)
**Called once per video when yolo tool is in the active path**

No prompt for detection — pure model inference on 8 frames. Collects detected objects across frames.

Then an LLM judges relevance:

**YOLO Relevance Prompt:**
```
Query: "{query}"

Objects detected in video:
{objects_str}

Based on the detected objects, give a match_score: the probability (0.0=not relevant, 1.0=very relevant)
that this video matches the query.

Respond ONLY with valid JSON:
{"match_score": 0.0-1.0, "reason": "<one sentence>"}
```

**Output schema:**
```json
{
  "match_score": 0.72,
  "reason": "Person detected but no vacuum cleaner identified.",
  "objects_detected": ["person", "couch", "tv"],
  "object_counts": {"person": 8, "couch": 4, "tv": 3},
  "cost": 0.000062
}
```

`cost` = $0.00005 (local YOLO inference) + actual LLM judgement tokens × flash-lite pricing ($0.10/$0.40 per 1M).

---

## 4. Gemini VLM — `call_vlm_gemini` (`tools.py`)

**Model:** `google/gemini-2.5-flash`
**Provider:** OpenRouter
**Called once per video when vlm_gemini tool is in the active path**

16 evenly-spaced frames extracted from the video and sent as base64 JPEG images.

**Prompt:**
```
You are a video relevance judge.
User query: '{query}'

Examine the video frames below and determine how well this video
matches the query. Respond ONLY with valid JSON:
{"analysis": "<your reasoning>", "match_score": 0.0-1.0}
Where match_score is 0.0 (completely irrelevant) to 1.0 (100% relevant).

[16 base64 JPEG frames attached as image_url content blocks]
```

**Output schema:**
```json
{
  "match_score": 0.91,
  "analysis": "The video shows a woman using a vacuum cleaner on a carpet...",
  "cost": 0.001843
}
```

`cost` = actual `prompt_tokens` × $0.30/1M + `completion_tokens` × $2.50/1M from the OpenRouter response `usage` field.

---

## 5. Qwen VLM — `call_vlm_qwen` (`tools.py`)

**Model:** `qwen/qwen3.5-flash-02-23`
**Provider:** OpenRouter
**Called once per video when vlm_qwen tool is in the active path**

8 evenly-spaced frames (fewer than Gemini for speed/cost).

**Prompt:** Same as Gemini VLM.

**Output schema:**
```json
{
  "match_score": 0.78,
  "analysis": "Person appears to be sneezing in several frames...",
  "cost": 0.000089
}
```

`cost` = actual `prompt_tokens` × $0.065/1M + `completion_tokens` × $0.26/1M from the OpenRouter response `usage` field.

---

## 6. re_ranker (`nodes.py`)

**Model:** `google/gemini-2.5-flash-lite`
**Provider:** OpenRouter
**Called once per query** (after all tools have run)

Receives candidates sorted by `confidence` (= `max(match_score)` across tools). The LLM's role is to potentially reorder based on tool evidence.

**Prompt:**
```
You are a video retrieval re-ranker.

User query: "{query}"

Each candidate video was analyzed by tools. Each has a best_score (0–1) which is
the highest match_score from any tool that ran. Your job:
1. Accept the score ordering unless tool evidence clearly contradicts
   the ranking (e.g. a tool's analysis says "no match" despite a high score).
2. When scores are close, prefer candidates with stronger or more consistent
   tool evidence across multiple tools.
3. Return exactly {top_k} video IDs.

Candidates (pre-sorted by best_score):
[{video_id}] best_score={score}
  {tool_name}: score={score}  reason={reason}
...

Respond ONLY with valid JSON:
{"ranked": ["video_id_1", "video_id_2", ...]}
```

**Output schema:**
```json
{"ranked": ["c153_27", "c153_6", "c153_38", "c153_35", "c137_9"]}
```

Falls back to score sort if LLM returns empty or malformed JSON.

---

## 7. Description Generation — `generate_descriptions.py`

**Model:** `google/gemini-2.5-flash`
**Provider:** OpenRouter
**One-time offline step — not part of live agent**

Full video file sent as base64-encoded `video_url` content block.

**Prompt:**
```
You are a video description assistant.
Watch this short video clip and listen to its audio.
Write a concise but detailed description of the video in exactly ~200 words.
Cover: what is happening, who/what is in the scene, setting, actions, audio,
notable visual details, and any visible text or objects.
Be factual and specific.
```

---

## Summary Table

| Step | Model | Provider | Input | Output |
|---|---|---|---|---|
| Embedding search | `sentence-transformers/all-minilm-l6-v2` | OpenRouter | Query + descriptions | Similarity scores |
| tool_planner | `gemini-2.5-flash-lite` | OpenRouter | Query + tool registry | 5 exploration paths |
| Audio AST | `MIT/ast-finetuned-audioset-10-10-0.4593` | Local | Audio waveform | Top-20 AudioSet labels + scores |
| Audio judgement | `gemini-2.5-flash-lite` | OpenRouter | Query + AST labels | match_score, reason |
| YOLO detection | `yolov8n` | Local | 8 video frames | Detected objects + counts |
| YOLO judgement | `gemini-2.5-flash-lite` | OpenRouter | Query + detected objects | match_score, reason |
| Gemini VLM | `gemini-2.5-flash` | OpenRouter | Query + 16 video frames | match_score, analysis |
| Qwen VLM | `qwen/qwen3.5-flash-02-23` | OpenRouter | Query + 8 video frames | match_score, analysis |
| re_ranker | `gemini-2.5-flash-lite` | OpenRouter | Query + tool evidence | Ranked top-k video IDs |
| Description gen | `gemini-2.5-flash` | OpenRouter | Full video file | ~200-word description |
