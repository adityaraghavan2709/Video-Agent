# VASTRA Agent — Cost-Aware Video Retrieval

VASTRA is a cost-aware video retrieval agent built with LangGraph. Given a natural language query, it retrieves the top-k most relevant videos from a dataset by combining embedding similarity search with multi-path tool exploration using 4 analysis tools.

---

## Project Structure

```
VASTRA AgentV2/
├── agent/
│   ├── __init__.py          # Exports retrieval_agent, AgentState, VideoCandidate, etc.
│   ├── state.py             # AgentState TypedDict + VideoCandidate dataclass
│   ├── graph.py             # LangGraph graph definition (linear) + tool registry setup
│   ├── nodes.py             # 3 node functions: tool_planner, tool_executor, re_ranker
│   ├── tools.py             # 4 tool implementations: audio, vlm_gemini, vlm_qwen, yolo
│   ├── tool.py              # ToolCard + Tool abstractions
│   └── tool_registry.py     # ToolRegistry for managing and querying tools
├── test_videos/             # .mp4 video files
├── descriptions.json        # Pre-computed ~200-word descriptions per video
├── logs/                    # Per-run output logs (auto-created)
├── generate_descriptions.py # Script to generate descriptions.json via Gemini
├── search.py                # Entry point — runs a query and returns top-k
├── ERRORS_AND_UPDATES.md    # Error history and fixes
└── README.md                # This file
```

---

## Architecture

### High-Level Flow

```
User Query
    │
    ▼
Embedding Similarity Search  (sentence-transformers/all-minilm-l6-v2 via OpenRouter)
    │  → top 20 candidate videos with descriptions
    ▼
┌─────────────────────────────────────────────────────┐
│              LangGraph Agent (linear)                │
│                                                     │
│  tool_planner                                       │
│      │ LLM generates 5 exploration paths            │
│      │ ordered cheapest → most expensive             │
│      ▼                                              │
│  tool_executor                                      │
│      │ applies paths to all 20 candidates           │
│      │ early stops per video when confident          │
│      ▼                                              │
│  re_ranker                                          │
│      │ LLM final ordering based on tool evidence    │
│      │                                              │
└──────┼──────────────────────────────────────────────┘
       ▼
    Top-K Results + Cost + Time
```

---

## Component Details

### state.py

**`VideoCandidate`** — dataclass representing a single video:
- `video_id` — filename stem (e.g. `c131_4`)
- `video_path` — path to the `.mp4` file
- `description` — pre-computed ~200-word text description
- `similarity_score` — cosine similarity from embedding search
- `confidence` — final score after tool exploration (`max(match_score)` across tools)
- `tool_results` — dict of tool outputs: `{"audio": {...}, "yolo": {...}, "vlm_gemini": {...}}`

**`AgentState`** — LangGraph state TypedDict carrying all data between nodes:
`query`, `top_k`, `candidates`, `tool_registry`, `tool_plan`, `results`, `total_cost`

---

### Node 1: tool_planner

Analyzes the query and available tools (via `ToolRegistry`) to generate exactly 5 exploration paths. Each path is a list of 1+ tools to run together.

The LLM sees tool descriptions, costs, and suitability metadata from the registry. It creates paths that escalate in breadth and cost:
- Path 1: 1 cheap tool most likely to answer the query
- Path 2: 1-2 different or complementary tools
- Path 3+: Broader combinations including expensive tools

Paths are **query-level** (same for all candidates), not per-video.

**Output:** `tool_plan: list[list[str]]` — e.g. `[["audio"], ["yolo"], ["audio", "yolo"], ["yolo", "vlm_qwen"], ["audio", "yolo", "vlm_gemini"]]`

---

### Node 2: tool_executor

Applies exploration paths to every candidate video:

1. For each video, iterate through paths in order (cheapest first)
2. Run each tool in the path (skip if already run in a prior path)
3. Track `best_score = max(match_score)` across ALL tools run so far
4. If `best_score >= 0.80` → stop early, move to next video
5. After all paths (or early stop), set `candidate.confidence = best_score`

**4 Tools available:**

| Tool | Type | Cost | What it does |
|------|------|------|-------------|
| `yolo` | Local + API | $0.00005 (local) + LLM judgement tokens | YOLOv8 nano on 8 frames → object detection → LLM judges relevance |
| `audio` | Local + API | $0.0001 (local) + LLM judgement tokens | Audio Spectrogram Transformer → sound labels → LLM judges relevance |
| `vlm_qwen` | API | actual tokens × $0.065/$0.26 per 1M | Qwen 3.5 Flash VLM, 8 frames → match_score + analysis |
| `vlm_gemini` | API | actual tokens × $0.30/$2.50 per 1M | Gemini 2.5 Flash VLM, 16 frames → match_score + analysis |

All tools return `{match_score: float (0-1), cost: float, ...}`. The `cost` field reflects actual token usage from the API response, not a flat estimate.

---

### Node 3: re_ranker

1. Builds an evidence block for the LLM with all tool scores and reasoning per candidate
2. Sends to LLM for final top-k ordering
3. LLM can override score ordering if tool evidence clearly contradicts the ranking
4. Falls back to score-sorted order if LLM returns empty or malformed JSON

---

## Verbose Output

Every run prints a full trace:

```
[tool_planner] Query: 'a person sneezing'
[tool_planner] 5 paths planned:
  path 1: [audio]  est_cost=$0.00010/video
  path 2: [yolo]  est_cost=$0.00005/video
  path 3: [audio, yolo]  est_cost=$0.00015/video
  path 4: [yolo, vlm_qwen]  est_cost=$0.00020/video
  path 5: [audio, yolo, vlm_gemini]  est_cost=$0.00165/video

[tool_executor] Running 5 paths on 20 candidates
  c153_27
    path 1/5: [audio]
      audio ... score=0.90  cost=$0.00010  (4.2s)
    ✓ best_score=0.90 >= 0.80 — stopping (1/5 paths)
    → final_score=0.90  tools=[audio]  (4.2s)

[re_ranker] Final top 5:
  1. c153_27  score=0.900
  2. c153_6   score=0.850
```

All output is simultaneously saved to `logs/<timestamp>_<query>.txt`.

---

## Pre-computed Descriptions

`descriptions.json` was generated by `generate_descriptions.py` which sends full video files (base64-encoded) to `google/gemini-2.5-flash` via OpenRouter and asks for a ~200-word description covering visual content, actions, setting, and audio. Saves after each video so it can resume if interrupted. This is a one-time offline step.

---

## Reasoning Model

All text reasoning (tool planning, audio/yolo relevance judgement, re-ranking) uses `google/gemini-2.5-flash-lite` via OpenRouter. It is cheap and fast for structured JSON tasks.

---

## Running

```bash
cd "VASTRA AgentV2"
source vastra/bin/activate
export OPENROUTER_API_KEY=your_key

# Generate descriptions (one-time)
python generate_descriptions.py

# Run a search
python search.py "a person sneezing"
python search.py "someone running a vacuum cleaner"

# Evaluate all ground-truth queries
python search.py --evaluate
```

---

## Cost Model

`total_cost` now tracks every API call end-to-end. Costs are computed from **actual token counts** returned by OpenRouter, not flat estimates.

| Operation | Pricing | Notes |
|---|---|---|
| Embedding search | $0.005/1M tokens | `usage.total_tokens` from API response |
| tool_planner LLM | $0.10/1M input, $0.40/1M output | `response.usage_metadata` via LangChain |
| YOLO local inference | $0.00005 flat | Local compute estimate |
| YOLO LLM judgement | $0.10/1M input, $0.40/1M output | Added to YOLO tool cost |
| Audio AST local inference | $0.0001 flat | Local compute estimate |
| Audio LLM judgement | $0.10/1M input, $0.40/1M output | Added to audio tool cost |
| Qwen VLM | $0.065/1M input, $0.26/1M output | `usage.prompt_tokens` + `completion_tokens` from API |
| Gemini VLM | $0.30/1M input, $2.50/1M output | `usage.prompt_tokens` + `completion_tokens` from API |
| re_ranker LLM | $0.10/1M input, $0.40/1M output | `response.usage_metadata` via LangChain |

All LLM models used for reasoning are `google/gemini-2.5-flash-lite`. VLM tools use actual per-call token counts so cost scales with response length.

Typical run cost depends on how many paths each video needs before early stopping. Cheap queries (audio-only resolves) cost much less than complex queries requiring VLM.

---

## Configuration

| Constant | File | Default | Description |
|---|---|---|---|
| `MAX_PATHS` | `nodes.py` | `5` | Exploration paths per query |
| `PATH_CONFIDENCE` | `nodes.py` | `0.80` | Early stop threshold per video |
| `TOP_CANDIDATES` | `search.py` | `20` | Candidate pool size from similarity search |
| `TOP_K` | `search.py` | `5` | Final results to return |
| `EMBED_MODEL` | `search.py` | `sentence-transformers/all-minilm-l6-v2` | OpenRouter embedding model |
| Reasoning LLM | `nodes.py` | `google/gemini-2.5-flash-lite` | Used for all text reasoning |
| VLM (premium) | `tools.py` | `google/gemini-2.5-flash` | Frame-level video analysis |
| VLM (budget) | `tools.py` | `qwen/qwen3.5-flash-02-23` | Cheap visual verification |
| Audio AST | `tools.py` | `MIT/ast-finetuned-audioset-10-10-0.4593` | Audio classification |
| YOLO | `tools.py` | `yolov8n` | Object detection |

---

## Evaluation — mAP@5

### What is mAP?

**AP (Average Precision)** for a single query measures both whether relevant videos were found *and* whether they were ranked highly.

For each relevant video retrieved, compute precision at that rank (hits so far ÷ rank position), then average across all relevant videos retrieved:

```
Sneezing query — relevant = any video with prefix c153

rank 1: c153_27  ✓  hits=1  P@1 = 1/1 = 1.000
rank 2: c153_6   ✓  hits=2  P@2 = 2/2 = 1.000
rank 3: c137_48  ✗  (irrelevant — no precision recorded)
rank 4: c153_38  ✓  hits=3  P@4 = 3/4 = 0.750
rank 5: c153_35  ✓  hits=4  P@5 = 4/5 = 0.800

AP = (1.000 + 1.000 + 0.750 + 0.800) / 4 = 0.8875
```

**mAP** = mean of AP across all queries.

---

### Ground Truth Queries

| Query | Relevant prefix |
|---|---|
| A person is sneezing | c153 |
| A person pushing a running vacuum cleaner | c137 |
| A person laughing audibly while watching TV | c131 |
| Water streaming from a faucet into a sink | c121_c139 |
