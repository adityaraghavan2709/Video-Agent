# VASTRA — Cost-Aware Video Retrieval Agent

VASTRA is a video retrieval agent built with LangGraph. Given a natural language query, it retrieves the top-5 most relevant videos from a dataset by combining embedding similarity search with a 3-node agent that selects and runs analysis tools.

---

## Project Structure

```
VASTRA AgentV3/
├── agent/
│   ├── __init__.py          # Exports retrieval_agent, AgentState, VideoCandidate
│   ├── state.py             # AgentState TypedDict + VideoCandidate dataclass
│   ├── graph.py             # LangGraph graph definition + tool registry
│   ├── nodes.py             # 3 node functions: tool_selector, tool_executor, re_ranker
│   ├── tools.py             # All 4 tool implementations + cost tracking
│   ├── tool.py              # Tool + ToolCard dataclasses
│   └── tool_registry.py     # ToolRegistry — stores and tracks tools
├── test_videos/             # .mp4 video files
├── descriptions.json        # Pre-computed ~200-word descriptions per video
├── logs/                    # Per-run output logs (auto-created)
├── generate_descriptions.py # One-time script to generate descriptions.json
├── search.py                # Entry point — runs a query and returns top-5
└── README.md                # This file
```

---

## Architecture

### High-Level Flow

```
User Query
    │
    ▼
Embedding Similarity Search   (all-minilm-l6-v2 via OpenRouter)
    │  embeds query + all video descriptions
    │  returns top-20 candidates by cosine similarity
    ▼
┌──────────────────────────────────────────────┐
│               LangGraph Agent                │
│                                              │
│  tool_selector                               │
│      │  embeds query + 4 tool descriptions   │
│      │  picks top-2 tools by similarity      │
│      ▼                                       │
│  tool_executor                               │
│      │  runs 2 tools × 20 candidates         │
│      │  candidate score = max(tool scores)   │
│      ▼                                       │
│  re_ranker                                   │
│      │  sorts by score, returns top-5        │
└──────────────────────┬───────────────────────┘
                       ▼
               Top-5 Results + Total Cost + Time
```

---

## Component Details

### state.py

**`VideoCandidate`** — dataclass for a single video:
- `video_id` — filename stem (e.g. `c131_4`)
- `video_path` — path to the `.mp4` file
- `description` — pre-computed ~200-word text description
- `similarity_score` — cosine similarity from the initial embedding search
- `confidence` — final score after tools run (max across all tool scores)
- `tool_results` — dict of tool outputs: `{"audio": {...}, "yolo": {...}, ...}`

**`AgentState`** — LangGraph state TypedDict passed between nodes:
`query`, `top_k`, `candidates`, `tool_registry`, `selected_tools`, `results`, `total_cost`

---

### Node 1: tool_selector

Selects the best 2 tools for the query using **embedding similarity** — no LLM call.

1. Embeds the query and all 4 tool description strings in one batch call
2. Ranks tools by cosine similarity to the query
3. Selects the top-2

The tool descriptions are written to describe what each tool is good at (audio sounds, visual scenes, objects, etc.), so the query naturally matches relevant tools.

---

### Node 2: tool_executor

Runs both selected tools on every one of the 20 candidates.

- Each tool returns a `match_score` (0–1) and a `cost`
- `candidate.confidence` = `max(match_score across tools)`
- `total_cost` accumulates the cost of every tool call

No escalation logic — all selected tools always run on all candidates.

---

### Node 3: re_ranker

Pure score sort — no API calls.

1. Sorts all 20 candidates by `confidence` descending
2. Prints a score breakdown table showing each tool's score per video
3. Returns the top-5

---

## The 4 Tools

### Tool 1: Audio AST (`audio`)
- Extracts audio from the video using torchaudio
- Runs `MIT/ast-finetuned-audioset-10-10-0.4593` **locally** to classify audio into AudioSet labels
- Passes the top-5 labels to `gemini-2.5-flash-lite` via OpenRouter to judge relevance to the query
- Returns: `match_score`, `reason`, `top_labels`
- Cost: local inference (~$0.0001) + actual LLM token cost

### Tool 2: Gemini VLM (`vlm_gemini`)
- Extracts 16 evenly-spaced frames using OpenCV
- Sends frames as base64 JPEGs to `google/gemini-2.5-flash` via OpenRouter
- Returns: `match_score`, `analysis`
- Cost: billed by actual token usage ($0.30/1M input, $2.50/1M output)

### Tool 3: Qwen VLM (`vlm_qwen`)
- Extracts 8 evenly-spaced frames using OpenCV
- Sends frames as base64 JPEGs to `qwen/qwen3.5-flash-02-23` via OpenRouter
- Cheaper and faster alternative to Gemini VLM
- Returns: `match_score`, `analysis`
- Cost: billed by actual token usage ($0.065/1M input, $0.26/1M output)

### Tool 4: YOLO Object Detector (`yolo`)
- Runs YOLOv8 Nano **locally** on 8 frames to detect objects (80+ classes)
- Passes detected object counts to `gemini-2.5-flash-lite` to judge relevance to the query
- Returns: `match_score`, `reason`, `objects_detected`, `object_counts`
- Cost: local inference (~$0.00005) + actual LLM token cost

---

## Cost Tracking

All costs are computed from **actual token usage** returned by the API — no flat-rate estimates.

| API call | Model | Pricing |
|---|---|---|
| Initial embedding search | `all-minilm-l6-v2` | $0.005/1M input tokens |
| Tool selection embedding | `all-minilm-l6-v2` | $0.005/1M input tokens |
| Audio/YOLO LLM judgment | `gemini-2.5-flash-lite` | $0.10/1M in, $0.40/1M out |
| Qwen VLM | `qwen3.5-flash-02-23` | $0.065/1M in, $0.26/1M out |
| Gemini VLM | `gemini-2.5-flash` | $0.30/1M in, $2.50/1M out |
| Local tools (YOLO, Audio AST) | — | Fixed estimate for compute |

`total_cost` in the final state includes every API call made during the run.

---

## Pre-computed Descriptions

`descriptions.json` was generated once by `generate_descriptions.py`, which sends each full video (base64-encoded) to `google/gemini-2.5-flash` and asks for a ~200-word description covering visual content, actions, setting, and audio. The file is gitignored and must be generated locally before running searches.

---

## Running

```bash
cd "VASTRA AgentV3"
source vastra/bin/activate
export OPENROUTER_API_KEY=your_key

# Generate descriptions (one-time)
python generate_descriptions.py

# Run a search
python search.py "a person sneezing"
python search.py "someone running a vacuum cleaner"
python search.py "person laughing audibly while watching TV"

# Run all 4 ground-truth queries and compute mAP@5
python search.py --evaluate
```

---

## Verbose Output

Every run prints a full trace to stdout and saves it to `logs/<timestamp>_<query>.txt`:

```
Embedding similarity search over N videos...
Top 20 candidates by similarity:
   1. c153_27  sim=0.712
   2. c131_4   sim=0.681
   ...

[tool_selector] Tool similarities:
  audio           sim=0.8341 ✓
  vlm_gemini      sim=0.6120 ✓
  yolo            sim=0.5803
  vlm_qwen        sim=0.5541
[tool_selector] Selected 2 tools: ['audio', 'vlm_gemini']

[tool_executor] Running ['audio', 'vlm_gemini'] on 20 candidates
  c153_27
    audio ...  score=0.91  cost=$0.00013  (4.8s)
    vlm_gemini ...  score=0.95  cost=$0.00312  (7.1s)
    → final_score=0.95  tools=['audio', 'vlm_gemini']  (12.1s)
  ...

[tool_executor] Total cost so far: $0.07421

[re_ranker] Score breakdown:
       video_id            audio  vlm_gemini    best
  c153_27                   0.91        0.95    0.95
  c153_6                    0.88        0.92    0.92
  ...

Total cost: $0.07423
Total time: 142.3s
```

---

## Configuration

| Constant | File | Default | Description |
|---|---|---|---|
| `TOP_CANDIDATES` | `search.py` | `20` | Candidate pool from similarity search |
| `TOP_K` | `search.py` | `5` | Final results to return |
| `TOP_K_TOOLS` | `nodes.py` | `2` | Number of tools selected per query |
| `EMBED_MODEL` | `search.py`, `nodes.py` | `sentence-transformers/all-minilm-l6-v2` | Embedding model |

---

## Evaluation — mAP@5

**AP (Average Precision)** measures both whether relevant videos were found and whether they were ranked highly. For each relevant video retrieved, compute precision at that rank (hits so far ÷ rank), then average. **mAP** = mean AP across all queries.

### Ground Truth Queries

| Query | Relevant prefix |
|---|---|
| A person is sneezing | `c153` |
| A person pushing a running vacuum cleaner | `c137` |
| A person laughing audibly while watching TV | `c131` |
| Water streaming from a faucet into a sink | `c121_c139` |

### Baseline Results (mAP@5 = 0.8688)

| Query | R1 | R2 | R3 | R4 | R5 | AP |
|---|---|---|---|---|---|---|
| A person is sneezing | c153_27 ✓ | c153_6 ✓ | c137_48 ✗ | c153_38 ✓ | c153_35 ✗ | 0.9167 |
| A person pushing a running vacuum cleaner | c137_32 ✓ | c153_35 ✗ | c137_49 ✓ | c137_9 ✓ | c137_30 ✓ | 0.8042 |
| A person laughing audibly while watching TV | c131_20 ✓ | c131_13 ✓ | c131_18 ✓ | c137_26 ✗ | c131_4 ✓ | 0.9500 |
| Water streaming from a faucet into a sink | c121_c139_2 ✓ | c153_37 ✗ | c121_c139_3 ✓ | c121_c139_9 ✓ | c121_c139_6 ✓ | 0.8042 |
| **mAP@5** | | | | | | **0.8688** |
