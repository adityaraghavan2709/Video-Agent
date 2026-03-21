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
LangGraph Agent (5 nodes):
  1. query_analyzer      → score descriptions, detect audio-relatedness
  2. [router]            → decision: finalize (confident) or tool_planner (uncertain)
  3. tool_planner        → assign tools (audio, vlm, or none) per video
  4. tool_executor       → run tools with escalation logic
  5. re_ranker           → final ordering
    ↓
Top-K Results + Cost + Time
```

## Key Files

| File | Purpose |
|------|---------|
| `search.py` | Entry point — handles embedding search and orchestrates the agent |
| `agent/graph.py` | LangGraph graph definition and routing logic |
| `agent/nodes.py` | All 5 node functions + score fusion logic (`_fuse_score`) |
| `agent/tools.py` | Tool implementations: `call_audio_ast` (local) and `call_vlm_openrouter` (API) |
| `agent/state.py` | `AgentState` TypedDict and `VideoCandidate` dataclass |
| `descriptions.json` | Pre-computed ~200-word descriptions per video (generated once via Gemini) |
| `generate_descriptions.py` | One-time script to generate `descriptions.json` from videos |
| `draw_diagram.py` | Generates `agent_diagram.png` visualization of the LangGraph |

## Critical Architecture Details

### State Flow
- All data travels through `AgentState` between nodes
- Each `VideoCandidate` carries `tool_results` dict: `{"audio": {...}, "vlm": {...}}`
- Tools are called directly in `tool_executor` node, not as LangGraph ToolNodes

### Score Fusion (`_fuse_score`)
Deterministic formula applied after tools run, before re-ranking:
- **None**: `1.0 × desc`
- **Audio only**: `0.3 × desc + 0.7 × audio`
- **VLM only**: `0.3 × desc + 0.7 × vlm`
- **Both**: `0.3 × desc + 0.3 × audio + 0.4 × vlm`

Both `audio_score` and `vlm_score` are direct match probabilities (0–1), used as-is with no flipping.

### Escalation Logic
Hardcoded in `tool_executor`:
- If audio score ≥ `AUDIO_SUFFICIENT_THRESHOLD` (0.8) → skip VLM
- If audio score < 0.8 → escalate to VLM automatically
- Tool planner only assigns initial tools; escalation is Python logic, not in prompts

### Key Thresholds
- `CONFIDENCE_THRESHOLD = 0.75` (nodes.py) — below this → send to tools
- `AUDIO_SUFFICIENT_THRESHOLD = 0.8` (nodes.py) — audio above this → skip VLM

### Models
- **Reasoning LLM**: `google/gemini-2.5-flash-lite` via OpenRouter (all text nodes)
- **VLM**: `google/gemini-2.5-flash` via OpenRouter (16 frames per video)
- **Audio AST**: `MIT/ast-finetuned-audioset-10-10-0.4593` (local inference)
- **Embedding**: `sentence-transformers/all-minilm-l6-v2` via OpenRouter

## Running the Project

### Setup
```bash
cd "VASTRA Agent"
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

- **LangGraph**: agent orchestration and routing
- **LangChain-OpenAI**: LLM integration with OpenRouter
- **OpenCV** (`cv2`): frame extraction from videos
- **torchaudio**: audio waveform extraction
- **torch**: audio classification model inference
- **httpx**: HTTP client for embedding API
- **transformers** (`torch_transformers`): AST model loading

All installed in `vastra/` venv (Python 3.12).

## Common Development Tasks

### Understanding Query Flow
Read the nodes in order:
1. `agent/nodes.py:query_analyzer()` — sets initial confidence + audio flag
2. Check `agent/graph.py` for routing logic (uses conditional edges)
3. `agent/nodes.py:tool_planner()` — assigns tools
4. `agent/nodes.py:tool_executor()` — runs tools with escalation
5. `agent/nodes.py:re_ranker()` — final ordering

### Modifying a Prompt
- All prompts are in `agent/nodes.py` as f-strings
- Update the prompt, run a test query, check `logs/` for output
- LLM responses are JSON-validated inline; check error messages if parsing fails

### Adding a New Tool
1. Implement function in `agent/tools.py` with signature: `fn(video_candidate, query) -> dict`
2. Return dict must have `match_score: float` (0–1)
3. Update `tool_executor()` to call it (modify the plan-parsing logic)
4. Update `_fuse_score()` to include it in the fusion formula if both are used together
5. Update `tool_planner` prompt to reference the new tool

### Changing Score Thresholds
- `CONFIDENCE_THRESHOLD` (nodes.py:25) — when to send video to tools
- `AUDIO_SUFFICIENT_THRESHOLD` (nodes.py:?) — when audio score is conclusive
- Update, run queries, check mAP on test set

### Evaluating on Test Set
Four ground-truth queries in memory (README.md lines 290–299):
- "A person is sneezing"
- "A person pushing a running vacuum cleaner"
- "A person laughing audibly while watching TV"
- "Water streaming from a faucet into a sink"

Expected mAP@5 ≈ 0.8688 (current baseline).

### Debugging Tool Calls
Check tool output in:
- `[tool_executor]` section of stdout
- `tool_results` dict on final candidates in logs
- Raw LLM responses in nodes (look for `print(response.content)` or add one)

### Cost Analysis
Add up costs in final output or inspect `total_cost` in final state:
- Embedding search: ~$0.0001
- Each reasoning LLM call: ~$0.001
- Audio tool per video: ~$0.001 (local)
- VLM per video: ~$0.020
- Typical full run (5 videos with audio + VLM): ~$0.11

## Pre-existing Documentation

- `README.md` — project overview, architecture details, cost model, mAP results
- `MODELS_AND_PROMPTS.md` — all prompts, model configs, research notes
- `LLM_DEPENDENCY_ANALYSIS.md` — which nodes depend on LLM outputs, decision trees
- `LANGGRAPH_EXPLAINED.md` — how the graph works, conditional edges, state updates
- `ERRORS_AND_UPDATES.md` — historical bugs and fixes
- Memory file: `~/.claude/projects/.../memory/MEMORY.md` — session state and recent runs

## Testing Notes

- No formal test suite; evaluation via 4 ground-truth queries in README
- Logs are auto-generated per run (timestamped in `logs/`)
- Verbose output to stdout shows full trace (descriptions, confidence, tool assignments, timing, final scores)
- To add a test query: add it to README under "Evaluation" section, run manually, record mAP
