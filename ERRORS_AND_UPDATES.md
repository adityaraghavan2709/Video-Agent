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

## 9. tool_planner JSONDecodeError — LLM Response Not Pure JSON

**Error:**
```
json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)
    parsed = json.loads(raw)
During task with name 'tool_planner'
```

**Cause:** The reasoning LLM (`gemini-2.5-flash-lite`) returned a response wrapped in markdown code fences or with extra text before/after the JSON. The simple code fence stripping (`raw.split("```")[1]`) failed on edge cases:
- Response had `\`\`\`json\n{...}\`\`\`` with extra whitespace
- Response had explanatory text before the JSON
- Response was empty or malformed

**Context:** This occurred after the architecture was redesigned to a 3-node linear flow (`tool_planner → tool_executor → re_ranker`) where `tool_planner` generates exploration paths as JSON: `{"paths": [["audio"], ["yolo"], ...]}`.

**Fix:** Added a robust `_extract_json()` helper in `nodes.py` that:
1. Searches through all code fence blocks for valid JSON
2. Scans for the first `{` or `[` character if no fences found
3. Handles `\`\`\`json`, `\`\`\``, and plain text responses

Also added a fallback: if JSON parsing still fails, `tool_planner` defaults to running all available tools sequentially (one per path):
```python
except json.JSONDecodeError:
    all_tools = list(registry.tools.keys())
    parsed = {"paths": [[t] for t in all_tools]}
```

Added debug print (`Raw LLM response:`) to both `tool_planner` and `re_ranker` for diagnosing future parse issues.

---

## 10. Architecture Redesign — Multi-Path Tool Exploration

**Date:** 2026-03-16

**What changed:** Complete rewrite of the agent from a 5-node graph with description scoring and hardcoded escalation to a 3-node linear flow with dynamic multi-path tool exploration.

**Old architecture (5 nodes + routing):**
```
query_analyzer → [router] → finalize (confident)
                           → tool_planner → [router] → tool_executor → re_ranker
```
- `query_analyzer` scored descriptions + classified queries
- Routing decisions based on `CONFIDENCE_THRESHOLD` (0.75)
- Hardcoded `AUDIO_SUFFICIENT_THRESHOLD` (0.8) for escalation
- Fixed score fusion formula: `0.3*desc + 0.3*audio + 0.4*vlm`
- Tool assignments were per-video

**New architecture (3 nodes, linear):**
```
tool_planner → tool_executor → re_ranker
```
- No description scoring — purely tool-driven
- LLM generates up to 5 exploration paths per query (not per video)
- Executor applies paths to all candidates with early stopping (`PATH_CONFIDENCE` = 0.80)
- Score = `max(all tool match_scores)` — no weighted fusion
- Tools reused across paths (skip if already run)

**Files modified:**
| File | Change |
|------|--------|
| `agent/state.py` | `tool_plan` changed from `dict[str, list[str]]` to `list[list[str]]`; removed `is_audio_query` |
| `agent/nodes.py` | Removed `query_analyzer`, `finalize`, `_fuse_score`, `CONFIDENCE_THRESHOLD`, `AUDIO_SUFFICIENT_THRESHOLD`. Added `_extract_json()`, rewritten `tool_planner`, `tool_executor`, `re_ranker` |
| `agent/graph.py` | Removed routing logic, conditional edges. Linear: planner → executor → ranker |
| `search.py` | Removed `is_audio_query`, `audio_keywords` from state. Results show paths + per-tool scores |
| `agent/run.py` | Same state cleanup. Results show paths + tool details |
| `draw_diagram.py` | Rewritten for new 3-node multi-path architecture |
| `agent/tool_registry.py` | Cost format `:.3f` → `:.5f` so LLM can see cost differences |

**Removed constants/functions:**
- `CONFIDENCE_THRESHOLD` (was 0.75)
- `AUDIO_SUFFICIENT_THRESHOLD` (was 0.8)
- `query_analyzer()` node
- `finalize()` node
- `_fuse_score()` function
- `route_after_analysis()` routing
- `route_after_planning()` routing

---

## 11. VLM Simplified — Removed Relevance Flag

**Date:** 2026-03-16

**What changed:** Both VLM tools (`call_vlm_gemini`, `call_vlm_qwen`) were asking the model for `{"relevant": true|false, "confidence": 0.0-1.0}` then deriving `match_score` from those two fields with conditional logic. Simplified to ask for `match_score` directly.

**Old prompt:**
```
Respond ONLY with valid JSON:
{"analysis": "<reasoning>", "relevant": true|false, "confidence": 0.0-1.0}
```
Then in Python: `match_score = confidence if relevant else 1.0 - confidence`

**New prompt:**
```
Respond ONLY with valid JSON:
{"analysis": "<your reasoning>", "match_score": 0.0-1.0}
Where match_score is 0.0 (completely irrelevant) to 1.0 (100% relevant).
```

**Return shape changed from:**
```python
{"match_score", "analysis", "relevant", "confidence", "cost"}
```
**To:**
```python
{"match_score", "analysis", "cost"}
```

---

## 12. Cost Constants Recalibrated

**Date:** 2026-03-16

**What changed:** Costs updated to reflect actual OpenRouter token pricing and local inference complexity.

**Old costs:**
```python
COST_AUDIO_AST = 0.001
COST_VLM_GEMINI = 0.30    # wildly overestimated
COST_VLM_QWEN = 0.10      # wildly overestimated
COST_YOLO = 0.002
```

**New costs (based on actual pricing):**
```python
COST_YOLO = 0.00005        # YOLOv8 nano, 3.2M params, ~3s local
COST_AUDIO_AST = 0.0001    # Audio AST, 83M params, ~5s local
COST_VLM_QWEN = 0.00015    # ~1100 input + ~100 output tokens @ $0.10/$0.40 per M
COST_VLM_GEMINI = 0.0015   # ~4200 input + ~100 output tokens @ $0.30/$2.50 per M
```

**Pricing sources (OpenRouter):**
- Gemini 2.5 Flash: $0.30/M input, $2.50/M output
- Qwen 3.5 Flash: $0.10/M input, $0.40/M output

---

## Summary of All Schema Changes



| Field | Old | Current |
|---|---|---|
| Audio tool input | `video_path, audio_keywords` | `video_path, query` |
| Audio tool output | `present, matched_keywords, best_match_score, top_labels` | `match_score, reason, top_labels, cost` |
| VLM tool output | `analysis, relevant, confidence` | `match_score, analysis, cost` |
| Score computation | Weighted fusion `0.3*desc + 0.7*tool` | `max(all tool match_scores)` |
| Tool plan format | `dict[str, list[str]]` (per-video) | `list[list[str]]` (per-query paths) |
| State fields removed | `is_audio_query`, `audio_keywords` | — |
| Nodes | 5 (`query_analyzer`, `tool_planner`, `tool_executor`, `re_ranker`, `finalize`) | 3 (`tool_planner`, `tool_executor`, `re_ranker`) |

---

## Summary of All Design Updates

| Update | Where | What Changed |
|---|---|---|
| Reasoning LLM moved to OpenRouter | `nodes.py` | Was `gpt-4o-mini` via OpenAI, now `gemini-2.5-flash-lite` via OpenRouter |
| Audio tool redesigned | `tools.py` | Removed keyword matching; AST labels → LLM judges relevance |
| VLM simplified | `tools.py` | Removed `relevant` flag; model returns `match_score` directly |
| 4 tools registered | `tools.py`, `graph.py` | Audio ($0.0001), YOLO ($0.00005), Qwen VLM ($0.00015), Gemini VLM ($0.0015) |
| Tool abstraction layer | `tool.py`, `tool_registry.py` | ToolCard, Tool, ToolRegistry classes |
| Multi-path exploration | `nodes.py` | LLM generates up to 5 paths; executor stops early per video |
| Architecture simplified | `graph.py` | 5 nodes + routing → 3 nodes linear |
| Description scoring removed | `nodes.py` | No `query_analyzer`; purely tool-driven |
| Score = max(tools) | `nodes.py` | Replaced weighted fusion with `max(match_scores)` |
| Costs recalibrated | `tools.py` | Based on actual OpenRouter token pricing + local model complexity |
| Robust JSON parsing | `nodes.py` | `_extract_json()` helper with fallbacks |
| Results show paths | `search.py`, `run.py` | Output displays paths planned + per-tool scores |
| Re-ranker fallback | `nodes.py` | Falls back to score sort on LLM parse failure |
