# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Architecture Overview

**VASTRA** is a cost-aware video retrieval agent built with LangGraph that takes a natural language query and returns the top-5 most relevant videos from a dataset.

### High-Level Flow

```
User Query
    ↓
Embedding Similarity Search (top 20 candidates)
    ↓
LangGraph Agent (3 nodes, linear — no routing):
  1. tool_planner    → LLM generates up to 5 exploration paths (query-level)
  2. tool_executor   → applies paths to all candidates, early stops per video
  3. re_ranker       → LLM final ordering based on tool evidence
    ↓
Top-K Results + Cost + Time
```

## Key Files

| File | Purpose |
|------|---------|
| `search.py` | Entry point — handles embedding search and orchestrates the agent |
| `agent/graph.py` | LangGraph graph definition (linear: planner → executor → ranker) + tool registry setup |
| `agent/nodes.py` | All 3 node functions (tool_planner, tool_executor, re_ranker) |
| `agent/tools.py` | 4 tool implementations: `call_audio_ast`, `call_vlm_gemini`, `call_vlm_qwen`, `call_yolo_detector` |
| `agent/state.py` | `AgentState` TypedDict and `VideoCandidate` dataclass |
| `agent/tool.py` | `ToolCard` (metadata) and `Tool` (executable wrapper) abstractions |
| `agent/tool_registry.py` | `ToolRegistry` — registers tools, generates planner descriptions, tracks performance |
| `descriptions.json` | Pre-computed ~200-word descriptions per video (generated once via Gemini) |
| `generate_descriptions.py` | One-time script to generate `descriptions.json` from videos |
| `draw_diagram.py` | Generates `agent_diagram.png` visualization of the LangGraph |

## Critical Architecture Details

### State Flow
- All data travels through `AgentState` between nodes
- Each `VideoCandidate` carries `tool_results` dict: `{"audio": {...}, "vlm_gemini": {...}, "yolo": {...}}`
- `tool_plan` is `list[list[str]]` — query-level paths, not per-video assignments
- Tools are called directly in `tool_executor` node, not as LangGraph ToolNodes

### Scoring
- **No score fusion formula** — `confidence = max(match_score)` across all tools that ran on a video
- No description scoring — the agent is purely tool-driven
- Re-ranker uses LLM to potentially reorder based on tool evidence

### Multi-Path Exploration
- `tool_planner` generates exactly `MAX_PATHS` (5) exploration paths per query
- Each path is a list of 1+ tools (e.g. `["audio"]`, `["yolo", "vlm_qwen"]`)
- Paths are ordered cheapest-first and escalate in breadth/cost
- Executor applies paths to every candidate, skipping tools already run in prior paths
- Early stopping per video: if `best_score >= PATH_CONFIDENCE` (0.80) → stop exploring

### 4 Tools (registered via ToolRegistry in graph.py)

| Tool | Type | Cost/video | What it does |
|------|------|-----------|--------------|
| `yolo` | Local + API | $0.00005 (local) + LLM judgement tokens | YOLOv8 nano on 8 frames → detected objects → LLM judges relevance |
| `audio` | Local + API | $0.0001 (local) + LLM judgement tokens | Audio Spectrogram Transformer → top-20 sound labels → LLM judges relevance |
| `vlm_qwen` | API | actual tokens × $0.065/$0.26 per 1M | Qwen 3.5 Flash via OpenRouter, 8 frames → match_score + analysis |
| `vlm_gemini` | API | actual tokens × $0.30/$2.50 per 1M | Gemini 2.5 Flash via OpenRouter, 16 frames → match_score + analysis |

### Key Constants
- `MAX_PATHS = 5` (nodes.py) — exploration paths per query
- `PATH_CONFIDENCE = 0.80` (nodes.py) — early stop threshold per video
- `TOP_CANDIDATES = 20` (search.py) — candidate pool from embedding search
- `TOP_K = 5` (search.py) — final results to return

### Models
- **Reasoning LLM**: `google/gemini-2.5-flash-lite` via OpenRouter (tool_planner, re_ranker, audio/yolo relevance judgement)
- **VLM (premium)**: `google/gemini-2.5-flash` via OpenRouter (16 frames per video)
- **VLM (budget)**: `qwen/qwen3.5-flash-02-23` via OpenRouter (8 frames per video)
- **Audio AST**: `MIT/ast-finetuned-audioset-10-10-0.4593` (local inference)
- **YOLO**: `yolov8n` (local inference, YOLOv8 nano)
- **Embedding**: `sentence-transformers/all-minilm-l6-v2` via OpenRouter

## Running the Project

### Setup
```bash
cd "VASTRA AgentV2"
source vastra/bin/activate
export OPENROUTER_API_KEY=your_api_key
```

### Generate Descriptions (one-time)
```bash
python generate_descriptions.py
```
Sends all videos (base64) to Gemini, generates ~200-word descriptions, saves to `descriptions.json`.

### Run a Search
```bash
python search.py "a person sneezing"
python search.py "someone running a vacuum cleaner"
python search.py "person laughing audibly while watching TV"
```
Outputs verbose trace to stdout and logs to `logs/<timestamp>_<query>.txt`.

### Evaluate on Test Set
```bash
python search.py --evaluate
```
Runs all 4 ground-truth queries, computes mAP@5, saves results to `logs/`.

### Generate Agent Diagram
```bash
python draw_diagram.py
```
Saves graph visualization to `agent_diagram.png`.

### Direct Agent Usage (agent/run.py)
```bash
python -m agent.run
```
Example with mock candidates; shows how to import and invoke `retrieval_agent` directly.

## Key Dependencies

- **LangGraph**: agent orchestration (linear graph)
- **LangChain-OpenAI**: LLM integration with OpenRouter
- **OpenCV** (`cv2`): frame extraction from videos
- **torchaudio**: audio waveform extraction
- **torch**: audio classification model inference
- **httpx**: HTTP client for embedding API
- **transformers**: AST model loading
- **ultralytics**: YOLOv8 object detection

All installed in `vastra/` venv (Python 3.12).

## Common Development Tasks

### Understanding Query Flow
Read the nodes in order:
1. `agent/nodes.py:tool_planner()` — generates exploration paths
2. `agent/nodes.py:tool_executor()` — runs tools with early stopping
3. `agent/nodes.py:re_ranker()` — final ordering

### Modifying a Prompt
- Planner and re-ranker prompts are in `agent/nodes.py` as f-strings
- Audio and YOLO relevance judgement prompts are in `agent/tools.py`
- VLM prompts are in `agent/tools.py` (call_vlm_gemini, call_vlm_qwen)
- Update the prompt, run a test query, check `logs/` for output

### Adding a New Tool
1. Implement function in `agent/tools.py` with signature: `fn(video_path, query) -> dict`
2. Return dict must have `match_score: float` (0–1) and `cost: float`
3. Add a cost constant (e.g. `COST_NEW_TOOL = 0.001`)
4. Register the tool in `agent/graph.py:_create_tool_registry()` with a `ToolCard` and `Tool`
5. The planner LLM will automatically see and use the new tool via the registry

### Evaluating on Test Set
Four ground-truth queries (search.py):
- "A person is sneezing" → c153
- "A person pushing a running vacuum cleaner" → c137
- "A person laughing audibly while watching TV" → c131
- "Water streaming from a faucet into a sink" → c121_c139

### Debugging Tool Calls
Check tool output in:
- `[tool_executor]` section of stdout
- `tool_results` dict on final candidates in logs
- Raw LLM responses printed by each node

### Cost Analysis
`total_cost` in final state covers every API call end-to-end. Costs are based on **actual token counts** from API responses, not flat estimates.

| Call | Pricing |
|------|---------|
| Embedding search (`search.py`) | $0.005/1M tokens (`usage.total_tokens`) |
| `tool_planner` LLM | $0.10/1M input, $0.40/1M output (`response.usage_metadata`) |
| YOLO local inference | $0.00005 flat |
| YOLO LLM judgement | $0.10/1M input, $0.40/1M output (added to tool cost) |
| Audio AST local inference | $0.0001 flat |
| Audio LLM judgement | $0.10/1M input, $0.40/1M output (added to tool cost) |
| Qwen VLM | $0.065/1M input, $0.26/1M output (`usage.prompt_tokens`) |
| Gemini VLM | $0.30/1M input, $2.50/1M output (`usage.prompt_tokens`) |
| `re_ranker` LLM | $0.10/1M input, $0.40/1M output (`response.usage_metadata`) |

Pricing constants live in: `search.py:_EMBED_COST_PER_TOKEN`, `nodes.py:_REASONING_LLM_COST_PER_*`, `tools.py:_PRICE`.

## Pre-existing Documentation

- `README.md` — project overview, architecture details, cost model, mAP results
- `MODELS_AND_PROMPTS.md` — all prompts, model configs
- `LLM_DEPENDENCY_ANALYSIS.md` — which nodes depend on LLM outputs
- `LANGGRAPH_EXPLAINED.md` — how the graph works
- `ERRORS_AND_UPDATES.md` — historical bugs and fixes

## Testing Notes

- No formal test suite; evaluation via 4 ground-truth queries (`python search.py --evaluate`)
- Logs are auto-generated per run (timestamped in `logs/`)
- Verbose output to stdout shows full trace (paths, tool scores, timing, final results)
