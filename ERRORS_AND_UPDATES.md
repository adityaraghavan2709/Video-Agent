# VASTRA Agent — Errors Encountered & Updates Made

---

## 1. VLM 404 Not Found

**Error:**
```
httpx.HTTPStatusError: Client error '404 Not Found' for url 'https://openrouter.ai/api/v1/chat/completions'
```

**Cause:** The default VLM model slug in `tools.py` was `google/gemini-flash-1.5` which does not exist on OpenRouter. OpenRouter uses a different naming convention.

**Fix:** Changed model to `google/gemini-2.5-flash` which is the correct OpenRouter slug.

---

## 2. KeyError: 'present' in search.py

**Error:**
```
KeyError: 'present'
    print(f"     [audio] present={result['present']} ...")
```

**Cause:** The audio tool was redesigned to remove the old keyword-matching output schema (`present`, `matched_keywords`, `best_match_score`). The new schema uses `relevant`, `confidence`, and `reason`. But `search.py` was still reading the old fields.

**Fix:** Updated `search.py` result printing to use the new audio schema.

---

## 3. Audio Tool Never Called

**Symptom:** The audio tool was never invoked even for queries that clearly implied sound (e.g. "running vacuum cleaner").

**Cause:** The `query_analyzer` prompt only flagged `is_audio_query=True` for explicit sound words like "barking" or "music". Object-based sound queries like "vacuum cleaner" were treated as purely visual.

**Fix:** Rewrote the `is_audio_query` detection prompt to include objects and actions with distinctive sounds. Added *"when in doubt, set true — audio tool is cheaper than VLM"*.

---

## 4. Audio Tool Keyword Matching Was Brittle

**Symptom:** Audio tool used substring matching (`"vacuum cleaner" in label_lower`) against AudioSet label names, which broke on synonyms and paraphrasing.

**Cause:** The original `call_audio_ast` took `audio_keywords` and matched them directly against AudioSet label strings.

**Fix:** Removed all keyword matching from `call_audio_ast`. The tool now returns raw top-10 AudioSet labels and scores only. The reasoning LLM in `tool_executor` judges relevance by reading those labels against the query — far more robust.

---

## 5. VLM Never Called After Audio Was Inconclusive

**Symptom:** Audio ran, came back with low confidence (e.g. 0.10), printed "escalating to VLM", but VLM never ran.

**Cause (1):** The `tool_planner` prompt was updated to say *"do not pre-assign vlm for audio queries"*. So for audio queries, the plan was `["audio"]` only. The `tool_executor` VLM block had `if "vlm" in tools:` — which was never true.

**Fix (1):** Replaced `if "vlm" in tools:` with a `run_vlm` boolean flag. Flag starts as `"vlm" in tools`, and is set to `True` when audio is inconclusive — triggering VLM regardless of the original plan.

**Cause (2):** A separate check `if "vlm" not in tools: continue` silently stopped escalation.

**Fix (2):** Removed that check entirely. Inconclusive audio always escalates to VLM now.

---

## 6. VLM confidence=1.0 with relevant=False Inflating Scores

**Symptom:** VLM returned `relevant=False, confidence=1.00` for a vacuum cleaner video vs a sneezing query. The fused score was incorrectly high because `_fuse_score` used `vlm["confidence"]` directly as a match probability.

**Cause:** The VLM prompt asked for `confidence` without specifying what it represents. The model interpreted it as *"certainty in my verdict"* — so `relevant=False, confidence=1.0` means *"I am 100% sure this does NOT match"*, not *"this is 100% relevant"*.

**Fix (prompt):** Changed VLM prompt to ask for `match_score` explicitly defined as *"probability 0=definitely not, 1=definitely yes that this video matches the query"*.

**Fix (fusion):** Updated `_fuse_score` to flip the score when `relevant=False`:
```python
vlm_score = vlm["confidence"]          # relevant=True  → use directly
vlm_score = 1 - vlm["confidence"]      # relevant=False → flip to match probability
```

---

## 7. stdout Restore Crash After Log File Setup

**Error:**
```
AttributeError: '_io.TextIOWrapper' object has no attribute '_stdout'
    sys.stdout = log_file._stdout
```

**Cause:** The `finally` block tried to restore stdout via `log_file._stdout`, but `log_file` was a plain `TextIOWrapper` with no `_stdout` attribute when accessed directly.

**Fix:** Saved `original_stdout = sys.stdout` before redirecting, and restored it directly in the `finally` block instead of relying on the `_Tee` object.

---

## 8. re_ranker JSONDecodeError — Empty LLM Response

**Error:**
```
json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)
    parsed = json.loads(raw)
```

**Cause:** The re-ranker LLM (`gemini-2.5-flash-lite`) returned an empty response. Likely caused by the evidence block being too long (20 candidates × full VLM analysis text) pushing the prompt near the model's limit.

**Fix:** Wrapped `json.loads` in a try/except. On failure, falls back to sorting candidates by their already-computed fused scores — which is correct since the LLM's role is only tie-breaking.

---

## Summary of All Schema Changes

| Field | Old | New |
|---|---|---|
| Audio tool input | `video_path, audio_keywords` | `video_path` only |
| Audio tool output | `present, matched_keywords, best_match_score, top_labels` | `top_labels, cost` + LLM adds `relevant, confidence, reason` |
| VLM tool output | `analysis, relevant, confidence` (ambiguous meaning) | `analysis, relevant, confidence` (confidence = match probability 0–1) |
| Fused score | used raw `vlm["confidence"]` | flips when `relevant=False` |

---

## Summary of All Design Updates

| Update | Where | What Changed |
|---|---|---|
| Reasoning LLM moved to OpenRouter | `nodes.py` | Was `gpt-4o-mini` via OpenAI, now `gemini-2.5-flash-lite` via OpenRouter |
| Audio tool redesigned | `tools.py`, `nodes.py` | Removed keyword matching; raw AST labels → reasoning LLM judges relevance |
| VLM escalation logic | `nodes.py` `tool_executor` | Added `run_vlm` flag; audio inconclusive always triggers VLM |
| Score fusion | `nodes.py` `_fuse_score` | Deterministic weighted formula replacing pure LLM ranking |
| VLM score inversion | `nodes.py` `_fuse_score` | Flips `confidence` when `relevant=False` |
| Hard veto cap | `nodes.py` `_fuse_score` | VLM rejection caps fused score at 0.4 |
| Per-run logging | `search.py` | `_Tee` class mirrors stdout to timestamped file in `logs/` |
| Total time tracking | `search.py` | Wall-clock time reported in results summary |
| Per-tool time tracking | `nodes.py` `tool_executor` | Each tool call and each video reports elapsed seconds |
| Re-ranker fallback | `nodes.py` `re_ranker` | Falls back to fused score sort on LLM parse failure |
| Score breakdown table | `nodes.py` `re_ranker` | Prints desc/audio/vlm/fused per candidate before final ranking |
| "Description sufficient" clarification | `nodes.py` `tool_planner` | Planner assigns `[]` when description clearly resolves relevance either way — not just when confident it matches |
