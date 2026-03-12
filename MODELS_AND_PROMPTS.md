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

## 1. query_analyzer (`nodes.py`)

**Model:** `google/gemini-2.5-flash-lite`
**Provider:** OpenRouter (via LangChain `ChatOpenAI`)
**Called once per query**

**Prompt:**
```
You are a video retrieval assistant.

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
{
  "scores": {"<video_id>": <confidence_float>, ...},
  "is_audio_query": bool
}

Candidate descriptions:
[{video_id}] {description}
...
```

**Output schema:**
```json
{
  "scores": {"c153_27": 0.9, "c131_4": 0.6, ...},
  "is_audio_query": true
}
```

---

## 2. tool_planner (`nodes.py`)

**Model:** `google/gemini-2.5-flash-lite`
**Provider:** OpenRouter
**Called once per query** (only if not enough confident candidates)

**Prompt:**
```
You are a cost-aware video retrieval agent.

User query: "{query}"
is_audio_query: {True|False}

Available tools (use the cheapest sufficient one):
1. "audio" — Audio Spectrogram Transformer. Cost: $0.001/video.
   Use when: query mentions specific sounds or audio events.
2. "vlm" — Heavy Vision-Language Model via OpenRouter. Cost: $0.020/video.
   Use when: description is visually ambiguous and needs detailed frame analysis.

For each uncertain video below, choose the MINIMUM set of tools needed.
Rules:
- If the query is audio-related, assign "audio". The executor will automatically
  escalate to "vlm" if audio confidence is insufficient — do NOT pre-assign "vlm"
  for audio queries unless the description is also visually ambiguous.
- Assign "vlm" only for purely visual ambiguity with no audio relevance.
- If description is sufficient, assign [] (empty list).

Uncertain candidates:
[{video_id}] confidence={score} | description: {description}
...

Respond ONLY with valid JSON:
{"<video_id>": ["tool1", ...], ...}
```

**Output schema:**
```json
{
  "c153_35": ["audio"],
  "c137_9":  ["vlm"],
  "c131_34": []
}
```

---

## 3. Audio AST — `call_audio_ast` (`tools.py`)

**Model:** `MIT/ast-finetuned-audioset-10-10-0.4593`
**Provider:** Local (HuggingFace transformers)
**Called once per video assigned `["audio"]`**

No prompt — pure model inference. Takes the video's audio waveform (16kHz mono), returns top-10 AudioSet classification labels with confidence scores.

**Output schema:**
```json
{
  "top_labels": [
    {"label": "Vacuum cleaner", "score": 0.87},
    {"label": "Mechanical fan", "score": 0.43},
    ...
  ],
  "cost": 0.001
}
```

---

## 4. Audio Relevance Judgement (`nodes.py` — `_run_audio`)

**Model:** `google/gemini-2.5-flash-lite`
**Provider:** OpenRouter
**Called once per video that ran the audio tool**

This is the step that bridges the gap between raw AudioSet labels and query relevance — the AST has no concept of the query, so the reasoning LLM interprets its output.

**Prompt:**
```
Query: "{query}"

The Audio Spectrogram Transformer detected these sounds in the video:
  {label} (score={score})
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
  "match_score": 0.10,
  "reason": "No sneezing or related sounds detected; dominant sounds are speech and TV noise."
}
```

`match_score` is a direct match probability (0=definitely not, 1=definitely yes). If `match_score >= 0.8` → VLM is skipped. If `match_score < 0.8` → VLM runs automatically.

---

## 5. VLM — `call_vlm_openrouter` (`tools.py`)

**Model:** `google/gemini-2.5-flash`
**Provider:** OpenRouter
**Called once per video that reaches VLM step** (either directly assigned or escalated from audio)

16 evenly-spaced frames extracted from the video and sent as base64 JPEG images.

**Prompt:**
```
You are a video relevance judge.
User query: '{query}'

Examine the video frames below and determine whether this video matches the query.
Respond ONLY with valid JSON:
{"analysis": "<reasoning>", "match_score": 0.0-1.0}
where match_score is the probability (0=definitely not, 1=definitely yes)
that this video matches the query.

[16 base64 JPEG frames attached as image_url content blocks]
```

**Output schema:**
```json
{
  "analysis": "The video shows a woman using a vacuum cleaner on a carpet...",
  "match_score": 0.91
}
```

`match_score` is used directly in score fusion — no flipping or hard caps applied.

---

## 6. re_ranker (`nodes.py`)

**Model:** `google/gemini-2.5-flash-lite`
**Provider:** OpenRouter
**Called once per query** (after fused scores are computed)

Receives candidates already sorted by deterministic fused score. The LLM's role is narrow — minor reordering only.

**Prompt:**
```
You are a video retrieval re-ranker.

User query: "{query}"

Each candidate has a pre-computed fused_score (0–1) combining description,
audio, and VLM evidence. Your job:
1. Accept the fused_score ordering unless you see a clear reason to swap adjacent
   candidates (e.g. VLM analysis directly contradicts the query despite a high score).
2. Prefer videos with higher VLM match_score when fused scores are close.
3. Return exactly {top_k} video IDs.

Candidates (pre-sorted by fused_score):
[{video_id}] fused_score={score}
  audio: match_score={score}  reason={reason}
  vlm:   match_score={score}  analysis={analysis[:150]}
...

Respond ONLY with valid JSON:
{"ranked": ["video_id_1", "video_id_2", ...]}
```

**Output schema:**
```json
{"ranked": ["c153_27", "c153_6", "c153_38", "c153_35", "c137_9"]}
```

Falls back to fused score sort if LLM returns empty or malformed JSON.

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
| query_analyzer | `gemini-2.5-flash-lite` | OpenRouter | Query + 20 descriptions | Per-video confidence + is_audio_query |
| tool_planner | `gemini-2.5-flash-lite` | OpenRouter | Query + uncertain candidates | Tool plan per video |
| Audio AST | `MIT/ast-finetuned-audioset-10-10-0.4593` | Local | Audio waveform | Top-10 AudioSet labels + scores |
| Audio judgement | `gemini-2.5-flash-lite` | OpenRouter | Query + AST labels | match_score, reason |
| VLM | `gemini-2.5-flash` | OpenRouter | Query + 16 video frames | match_score, analysis |
| re_ranker | `gemini-2.5-flash-lite` | OpenRouter | Query + fused scores + evidence | Ranked top-k video IDs |
| Description gen | `gemini-2.5-flash` | OpenRouter | Full video file | ~200-word description |
