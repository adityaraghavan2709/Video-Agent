# VASTRA Agent — Cost-Aware Video Retrieval

VASTRA is a cost-aware video retrieval agent built with LangGraph. Given a natural language query, it retrieves the top-k most relevant videos from a dataset by combining embedding similarity search, LLM reasoning, and two escalating analysis tools.

---

## Project Structure

```
VASTRA Agent/
├── agent/
│   ├── __init__.py          # Exports retrieval_agent, AgentState, VideoCandidate
│   ├── state.py             # AgentState TypedDict + VideoCandidate dataclass
│   ├── graph.py             # LangGraph graph definition and routing logic
│   ├── nodes.py             # All 5 node functions + score fusion
│   └── tools.py             # Tool 1 (VLM) + Tool 2 (AST) implementations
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
│                   LangGraph Agent                   │
│                                                     │
│  query_analyzer                                     │
│      │ scores all 20 descriptions vs query          │
│      │ detects if query is audio-related            │
│      ▼                                              │
│  [router]                                           │
│      ├── top-k already confident? → finalize        │
│      └── uncertain videos exist?  → tool_planner    │
│                                        │            │
│                                        ▼            │
│                                   tool_planner      │
│                                        │            │
│                                        ▼            │
│                                   tool_executor     │
│                                    (with escalation)│
│                                        │            │
│                                        ▼            │
│                                    re_ranker        │
│                                        │            │
└────────────────────────────────────────┼────────────┘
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
- `similarity_score` — cosine similarity from embedding search (preserved for display)
- `confidence` — agent-assigned relevance score (updated through pipeline; becomes fused score after re_ranker)
- `tool_results` — dict of tool outputs: `{"audio": {...}, "vlm": {...}}`

**`AgentState`** — LangGraph state TypedDict carrying all data between nodes:
`query`, `top_k`, `candidates`, `is_audio_query`, `tool_plan`, `results`, `total_cost`

---

### Node 1: query_analyzer

Sends all 20 candidate descriptions + the query to the reasoning LLM in a single call. Returns:
- `confidence` per video (0–1): how well the description matches the query
- `is_audio_query`: whether the query implies specific sounds. Includes:
  - Explicit sound words ("barking", "music", "speech")
  - Objects with distinctive sounds ("vacuum cleaner", "engine", "alarm")
  - Characteristic environments ("construction site", "concert")
  - When in doubt → `true` (audio tool is cheaper than VLM)

Prints a confidence bar chart for all candidates showing which cleared the threshold.

**Routing after this node:**
- If ≥ top-k videos already have `confidence >= 0.75` → skip all tools → `finalize`
- Otherwise → `tool_planner`

---

### Node 2: tool_planner

For each video below the 0.75 confidence threshold, the LLM decides the minimum tool needed:
- Audio query → assign `["audio"]` ($0.001)
- Visual ambiguity only → assign `["vlm"]` ($0.02)
- Description clearly resolves relevance (either way) → assign `[]`

The planner does **not** assign `["audio", "vlm"]` together — escalation from audio to VLM is handled automatically by the executor. `[]` means *"the description is sufficient to make a decision"* — this includes clearly irrelevant videos where running any tool would waste money.

---

### Node 3: tool_executor

Runs tools with **escalation logic** per video using a `run_vlm` flag:

```
run_vlm = ("vlm" in plan)

1. If "audio" in plan:
   ├── run audio AST + LLM relevance judgement
   ├── audio confidence >= 0.8 → continue (skip VLM)  ✓
   └── audio confidence <  0.8 → set run_vlm = True

2. If run_vlm:
   └── run VLM
```

Each tool call prints its elapsed time. Each video prints its total elapsed time.

**Tool 1 — Audio AST** (`call_audio_ast`):
- Extracts audio waveform from the video using torchaudio
- Runs `MIT/ast-finetuned-audioset-10-10-0.4593` locally to classify audio into top-10 AudioSet labels with confidence scores
- The raw labels are passed to the reasoning LLM which returns a `match_score`: probability (0=definitely not, 1=definitely yes) that the audio matches the query
- Returns: `top_labels`, `match_score` (0–1), `reason`
- Cost: ~$0.001 (local inference)

**Tool 2 — VLM via OpenRouter** (`call_vlm_openrouter`):
- Extracts 16 evenly-spaced frames from the video using OpenCV
- Sends frames as base64 JPEG images to `google/gemini-2.5-flash` via OpenRouter
- Asks for `match_score` explicitly defined as *"probability 0=definitely not, 1=definitely yes"*
- Returns: `analysis`, `match_score` (0–1)
- Cost: ~$0.02 per video

---

### Score Fusion (`_fuse_score`)

After tools run, each candidate gets a deterministic fused score before the re-ranker:

| Tools run | Formula |
|---|---|
| None | `1.0 × desc` |
| Audio only | `0.3 × desc + 0.7 × audio_score` |
| VLM only | `0.3 × desc + 0.7 × vlm_score` |
| Both | `0.3 × desc + 0.3 × audio_score + 0.4 × vlm_score` |

Description contributes 30% when tools ran (weakest signal — pre-computed, not query-specific). VLM gets the highest weight (40%) as the most reliable and expensive signal.

Both `audio_score` and `vlm_score` are direct match probabilities (0=no match, 1=full match) — used as-is with no flipping or hard caps.

---

### Node 4: re_ranker

1. Computes fused scores for all candidates via `_fuse_score`
2. Prints a score breakdown table: `desc | audio | vlm | fused | tools_ran` per candidate
3. Sends candidates (pre-sorted by fused score) to the LLM for final ordering
4. LLM role is narrow: only swap adjacent candidates if VLM analysis clearly contradicts the ordering
5. Falls back to fused score sort if LLM returns empty or malformed JSON

---

### Node 5: finalize

Fast path — used when `query_analyzer` already found enough confident candidates. Sorts by confidence and returns top-k with no tool calls and zero tool cost.

---

## Verbose Output

Every run prints a full trace:

```
[query_analyzer] Confidence scores per video:
  c153_27                0.92  ████████████████████ ✓
  c131_4                 0.61  ████████████         ?

[tool_planner] Tool assignments:
  c131_4             → [audio]
  c137_9             → [vlm]

[tool_executor] c131_4 — plan: ['audio']
  → audio AST ... match_score=0.10  cost=$0.001  time=3.2s
  ~ audio inconclusive (0.10) — escalating to VLM
  → VLM analysis ... match_score=0.81  cost=$0.020  time=6.4s
  [video total: 11.1s]

[re_ranker] Score breakdown:
  video_id                desc   audio    vlm   fused  tools
  c153_27                 0.65    —       0.81  0.760  [vlm]
  c131_4                  0.61   0.10    0.81  0.534  [audio/vlm]

Total time    : 24.3s
Total tool cost: $0.0420
```

All output is simultaneously saved to `logs/<timestamp>_<query>.txt`.

---

## Pre-computed Descriptions

`descriptions.json` was generated by `generate_descriptions.py` which sends full video files (base64-encoded) to `google/gemini-2.5-flash` via OpenRouter and asks for a ~200-word description covering visual content, actions, setting, and audio. Saves after each video so it can resume if interrupted. This is a one-time offline step.

---

## Reasoning Model

All text reasoning (query analysis, tool planning, audio relevance judgement, re-ranking) uses `google/gemini-2.5-flash-lite` via OpenRouter. It is cheap and fast for structured JSON tasks.

---

## Running

```bash
cd "VASTRA Agent"
source vastra/bin/activate
export OPENROUTER_API_KEY=your_key

# Generate descriptions (one-time)
python generate_descriptions.py

# Run a search
python search.py "a person sneezing"
python search.py "someone running a vacuum cleaner"
python search.py "person laughing audibly while watching TV"
```

---

## Cost Model

| Operation | Cost |
|---|---|
| Embedding search (21 texts) | ~$0.0001 |
| query_analyzer LLM call | ~$0.001 |
| tool_planner LLM call | ~$0.001 |
| Audio AST per video (local) | ~$0.001 |
| Audio relevance LLM call | ~$0.001 |
| VLM (Gemini 2.5 Flash) per video | ~$0.020 |
| re_ranker LLM call | ~$0.001 |

A typical run where 5 videos need audio + VLM costs ~$0.11. A run where descriptions alone are sufficient costs ~$0.003.

---

## Configuration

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

If an irrelevant video appears at rank 3, it pushes all subsequent relevant videos to lower ranks, reducing their precision contribution. Good ordering is rewarded, bad ordering is penalised automatically.

**mAP** = mean of AP across all queries.

---

### Results on Test Set (4 queries, top-5 retrieval)

Ground truth: a video is relevant if its ID prefix matches the query's action class.

| Query | R1 | R2 | R3 | R4 | R5 | AP |
|---|---|---|---|---|---|---|
| A person is sneezing | c153_27 ✓ | c153_6 ✓ | c137_48 ✗ | c153_38 ✓ | c153_35 ✗ | 0.9167 |
| A person pushing a running vacuum cleaner | c137_32 ✓ | c153_35 ✗ | c137_49 ✓ | c137_9 ✓ | c137_30 ✓ | 0.8042 |
| A person laughing audibly while watching TV | c131_20 ✓ | c131_13 ✓ | c131_18 ✓ | c137_26 ✗ | c131_4 ✓ | 0.9500 |
| Water streaming from a faucet into a sink | c121_c139_2 ✓ | c153_37 ✗ | c121_c139_3 ✓ | c121_c139_9 ✓ | c121_c139_6 ✓ | 0.8042 |
| **mAP@5** | | | | | | **0.8688** |

### **mAP@5 = 0.8688**

4 irrelevant results across 20 retrieved videos:
- `c137_48` (vacuum class) at rank 3 for the sneezing query
- `c153_35` (sneezing class) at rank 2 for the vacuum query
- `c137_26` (vacuum class) at rank 4 for the laughing/TV query
- `c153_37` (sneezing class) at rank 2 for the faucet query

---

## Configuration

| Constant | File | Default | Description |
|---|---|---|---|
| `CONFIDENCE_THRESHOLD` | `nodes.py` | `0.75` | Below this → video is sent to tool_planner |
| `AUDIO_SUFFICIENT_THRESHOLD` | `nodes.py` | `0.80` | Audio confidence above this → skip VLM |
| `TOP_CANDIDATES` | `search.py` | `20` | Candidate pool size from similarity search |
| `TOP_K` | `search.py` | `5` | Final results to return |
| `EMBED_MODEL` | `search.py` | `sentence-transformers/all-minilm-l6-v2` | OpenRouter embedding model |
| Reasoning LLM | `nodes.py` | `google/gemini-2.5-flash-lite` | Used for all text reasoning nodes |
| VLM | `tools.py` | `google/gemini-2.5-flash` | Used for frame-level video analysis |
