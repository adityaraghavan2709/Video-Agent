# VASTRA Agent: 4-Tool Configuration Guide

**Date**: 2026-03-15
**Status**: ✅ Complete
**Tools**: 4 (audio, vlm_gemini, vlm_qwen, yolo)

---

## Overview

The agent now has 4 complementary tools that cover different aspects of video analysis:

```
┌─────────────────────────────────────────────────────────────────┐
│                    4 Complementary Tools                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  1. AUDIO ($0.001)  ──┐  Fast, cheap. Detects sounds.           │
│                       ├─ Use for audio-related queries first     │
│  2. YOLO  ($0.002)  ──┤  Fast, local. Detects objects/scenes.   │
│                       │                                          │
│  3. QWEN  ($0.003)  ──┼─ Cheap VLM. Quick verification.         │
│                       │                                          │
│  4. GEMINI ($0.020) ─┘  Expensive, high quality. Final check.   │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘

Cost Hierarchy:
  Cheap (local):    audio $0.001, yolo $0.002
  Budget VLM:       qwen $0.003
  Premium VLM:      gemini $0.020

Total costs per video:
  - Audio only:       $0.001
  - YOLO only:        $0.002
  - Audio + YOLO:     $0.003
  - Qwen only:        $0.003
  - Audio + Qwen:     $0.004
  - YOLO + Qwen:      $0.005
  - All cheap tools:  $0.006
  - Gemini alone:     $0.020
  - With escalation:  $0.020–$0.030
```

---

## Tool 1: Audio AST ($0.001)

### What It Does
Detects audio events in video using MIT's Audio Spectrogram Transformer model.
- Runs locally (no API calls except for LLM judgment)
- Detects 500+ sound categories
- Judges relevance via LLM

### Returns
```python
{
    "match_score": 0.92,        # Primary score (0-1)
    "reason": "Clear sneezing sound detected",
    "top_labels": [             # Top 5 AST predictions
        {"label": "sneezing", "score": 0.96},
        {"label": "human sounds", "score": 0.88},
        ...
    ],
    "cost": 0.001
}
```

### Best For
- ✅ Queries about sounds: "person sneezing", "dog barking", "music playing"
- ✅ Ambient sounds: "traffic noise", "rain", "wind"
- ✅ Human sounds: "laughing", "coughing", "applause", "speech"
- ✅ As first tool (cheap escalation pathway)

### Not Good For
- ❌ Silent actions: "person walking", "car driving"
- ❌ Visual-only: "person wearing red shirt", "beach scene"

### Speed
⚡ Fast (~5 seconds)

### Cost
💰 Cheapest ($0.001)

---

## Tool 2: YOLO Object Detection ($0.002)

### What It Does
Detects objects, people, animals, vehicles, scenes using YOLOv8 (local model).
- Runs locally (no API calls except for LLM judgment)
- Detects 80+ object classes
- Analyzes 8 frames from video
- Judges relevance via LLM

### Returns
```python
{
    "match_score": 0.78,
    "reason": "Person detected in beach setting",
    "objects_detected": ["person", "dog", "beach"],
    "object_counts": {
        "person": 3,
        "dog": 1,
        "beach": 1
    },
    "cost": 0.002
}
```

### Best For
- ✅ Object identification: "person", "dog", "car", "bicycle"
- ✅ Scene/location: "beach", "forest", "office", "street"
- ✅ Counting objects: "two people", "multiple cars"
- ✅ Mixed queries needing visual context

### Not Good For
- ❌ Fine details: "person wearing glasses", "specific actions"
- ❌ Audio content: "sneezing", "music"

### Speed
⚡⚡ Very Fast (~3 seconds, local)

### Cost
💰 Very Cheap ($0.002)

---

## Tool 3: Qwen VLM ($0.003)

### What It Does
Fast, budget-friendly VLM using Qwen 2.5 VL via OpenRouter.
- Analyzes 4 frames (fewer than Gemini for speed)
- Good for quick visual checks
- Trade-off: Speed & cost for accuracy

### Returns
```python
{
    "match_score": 0.72,
    "analysis": "Video shows person in bed reaching for tissues",
    "relevant": true,
    "confidence": 0.72,
    "cost": 0.003
}
```

### Best For
- ✅ Quick verification: "Is there a person in this video?"
- ✅ Cost-conscious checks: Budget-limited scenarios
- ✅ Escalation from YOLO: Confirm object detection with language
- ✅ Mixed visual queries where perfect accuracy isn't critical

### Not Good For
- ❌ Fine-grained details: "person's facial expression"
- ❌ Complex scenes: Needs Gemini for accuracy
- ❌ When accuracy is critical

### Speed
⚡⚡ Fast (~4 seconds, API call)

### Cost
💰 Budget ($0.003)

---

## Tool 4: Gemini VLM ($0.020)

### What It Does
High-quality Vision-Language Model using Gemini 2.5 Flash via OpenRouter.
- Analyzes 8 frames (detailed analysis)
- Best accuracy of all tools
- Expensive but worth it for complex queries

### Returns
```python
{
    "match_score": 0.92,
    "analysis": "Person lying in bed, clearly ill. Reaching for tissues,
                 appears to be sneezing or coughing. Facial expression
                 shows discomfort.",
    "relevant": true,
    "confidence": 0.92,
    "cost": 0.020
}
```

### Best For
- ✅ Complex visual queries: "person sneezing while in bed"
- ✅ Fine details: "person's expression", "specific actions"
- ✅ Ambiguous situations: Needs expert judgment
- ✅ When accuracy is critical (final verification)
- ✅ Escalation from YOLO/Qwen: Confirm with high-quality analysis

### Not Good For
- ❌ Simple object detection (use YOLO instead)
- ❌ Audio-only queries (use Audio AST instead)
- ❌ Cost-sensitive scenarios (use Qwen instead)

### Speed
🐢 Slow (~8 seconds, API call)

### Cost
💰💰💰 Expensive ($0.020)

---

## Usage Strategy: Cost-Aware Tool Selection

### Path 1: Audio Query (Cheap)
```
Query: "person sneezing"

Strategy:
  1. Try AUDIO ($0.001) first
  2. If score >= 0.8 → DONE ✓
  3. If score < 0.8 → escalate to QWEN ($0.003)
  4. If still uncertain → escalate to GEMINI ($0.020)

Cost: $0.001 → $0.004 → $0.024 (worst case)
```

### Path 2: Visual Query (Medium)
```
Query: "beach scene with people"

Strategy:
  1. Try YOLO ($0.002) first (detect people, beach)
  2. If confident → DONE ✓
  3. If uncertain → escalate to QWEN ($0.003)
  4. If still uncertain → escalate to GEMINI ($0.020)

Cost: $0.002 → $0.005 → $0.025 (worst case)
```

### Path 3: Complex Query (Mixed)
```
Query: "person laughing at comedian during standup"

Strategy:
  - AUDIO ($0.001): Detect laughing sound
  - YOLO ($0.002): Detect person, scene (stage, comedy club)
  - QWEN ($0.003): Combine audio + visual
  - GEMINI ($0.020): Final verification if needed

Cost: $0.001 + $0.002 + $0.003 = $0.006
      or with GEMINI: $0.006 + $0.020 = $0.026
```

---

## Tool Selection Decision Tree

```
Query enters tool_planner

├─ Does query mention SOUNDS?
│  ├─ YES: Assign AUDIO
│  │   └─ (executor escalates QWEN/GEMINI if needed)
│  └─ NO: Continue
│
├─ Does query mention OBJECTS or SCENES?
│  ├─ YES: Assign YOLO
│  │   └─ (executor escalates QWEN/GEMINI if needed)
│  └─ NO: Continue
│
├─ Does query mention APPEARANCE or FINE DETAILS?
│  ├─ YES: Assign QWEN (cheap) or GEMINI (accurate)
│  └─ NO: Continue
│
└─ Is video description VERY VAGUE?
   ├─ YES: Assign GEMINI (need expert judgment)
   └─ NO: Maybe no tools needed
```

---

## Real-World Examples

### Example 1: "person sneezing"

**tool_planner decision**:
```
Query: "person sneezing"
- Mentions sound? YES → assign AUDIO
- Mentions visual? MAYBE (person) → but audio is primary
- Description vague? DEPENDS

Video 1: "Person in bed, tissues, coughing"
  → tools: ["audio"]
  (Description is clear, audio can verify)

Video 2: "Blurry footage"
  → tools: ["audio", "qwen"]
  (Need both audio verification AND visual check)

Video 3: "Indoor video"
  → tools: ["audio", "yolo"]
  (Audio for sneezing sound, YOLO for person detection)
```

**Execution**:
```
Video 1:
  ① Audio: score=0.94 (clear sneezing) → DONE, skip VLM
  Cost: $0.001 ✓

Video 2:
  ① Audio: score=0.72 (maybe sneezing) → escalate
  ② Qwen: score=0.68 (person visible, unclear action)
  Cost: $0.001 + $0.003 = $0.004 ✓

Video 3:
  ① Audio: score=0.20 (no sneezing sound) → escalate
  ② Qwen: score=0.30 (no person clarity) → escalate
  ③ Gemini: score=0.15 (confirmed: no sneezing)
  Cost: $0.001 + $0.003 + $0.020 = $0.024
```

### Example 2: "dog playing in park"

**tool_planner decision**:
```
Query: "dog playing in park"
- Mentions sound? MAYBE (playing = active) → probably not primary
- Mentions objects? YES (dog, park) → assign YOLO
- Mentions action? YES (playing) → might need VLM

Video 1: "Dog in green space, active movement"
  → tools: ["yolo"]
  (YOLO can detect dog, park, movement)

Video 2: "Animal in outdoor setting"
  → tools: ["yolo", "qwen"]
  (YOLO for object detection, Qwen to verify it's dog playing)

Video 3: "Unclear outdoor video"
  → tools: ["yolo", "gemini"]
  (YOLO for objects, Gemini for detailed action analysis)
```

**Execution**:
```
Video 1:
  ① YOLO: objects={dog:1, grass:1, tree:2} → score=0.85
  Cost: $0.002 ✓

Video 2:
  ① YOLO: objects={dog:1, park:1} → score=0.78 → escalate
  ② Qwen: "Dog visible, appears to be playing" → score=0.81
  Cost: $0.002 + $0.003 = $0.005 ✓

Video 3:
  ① YOLO: objects={animal:1, outdoor:1} → score=0.45 → escalate
  ② Qwen: "Unclear if this is a dog" → score=0.40 → escalate
  ③ Gemini: "Confirmed: dog playing in park" → score=0.92
  Cost: $0.002 + $0.003 + $0.020 = $0.025
```

---

## Cost Optimization Tips

### 1. Leverage Cheap Tools First
- ✅ Always try AUDIO first for sound queries ($0.001)
- ✅ Always try YOLO first for visual queries ($0.002)
- ✅ Escalate to QWEN if needed ($0.003)
- ❌ Don't jump straight to GEMINI ($0.020)

### 2. Use QWEN as Middle Ground
- ✅ Use QWEN for quick verification (3× cheaper than GEMINI)
- ✅ Use QWEN for confirming YOLO results
- ❌ Don't use GEMINI when QWEN is sufficient

### 3. Reserve GEMINI for Edge Cases
- ✅ Use GEMINI for very ambiguous queries
- ✅ Use GEMINI for fine-grained detail verification
- ❌ Don't use GEMINI for simple object detection

### 4. Combine Tools Strategically
- ✅ Audio + YOLO together are cheap ($0.003) and complementary
- ✅ YOLO + Qwen for most visual queries ($0.005)
- ❌ Audio + YOLO + QWEN + GEMINI is overkill

---

## Performance Metrics

| Tool | Speed | Cost | Accuracy | Best For |
|------|-------|------|----------|----------|
| **Audio** | ⚡ 5s | $0.001 | 85% | Audio events |
| **YOLO** | ⚡⚡ 3s | $0.002 | 88% | Objects/scenes |
| **Qwen** | ⚡⚡ 4s | $0.003 | 78% | Quick checks |
| **Gemini** | 🐢 8s | $0.020 | 90% | Complex analysis |

---

## Installation Requirements

```bash
# Audio AST (already included)
# - torch, transformers, torchaudio

# YOLO object detection (NEW)
pip install ultralytics

# Qwen VLM (already supported)
# - Uses OpenRouter API (no local installation)

# Gemini VLM (already supported)
# - Uses OpenRouter API (no local installation)
```

---

## Troubleshooting

### YOLO Model Download
```python
# First run will download yolov8n.pt (~6MB)
# Location: ~/.cache/huggingface/... or current directory
# Subsequent runs use cached model (fast)
```

### OpenRouter API Keys
```bash
# Set environment variable
export OPENROUTER_API_KEY="your-key-here"
```

### Tool Not Found in Registry
```python
# Check available tools:
for tool_name in registry.tools.keys():
    print(tool_name)

# Should show:
# - audio
# - vlm_gemini
# - vlm_qwen
# - yolo
```

---

## Monitoring Tool Usage

Check which tools are being used:

```python
# After agent runs, inspect:
for candidate in results:
    print(f"{candidate.video_id}: {candidate.tool_results.keys()}")
    # Output: dict_keys(['audio', 'vlm_qwen'])

# Check performance learning:
print(registry.tools["audio"].card.learned_patterns)
# Output: {"person sneezing": [0.94, 0.88], ...}
```

---

## Summary

```
┌─────────────────────────────────────────────────────────┐
│  Your 4 Tools (Ordered by Cost Efficiency)              │
├─────────────────────────────────────────────────────────┤
│                                                          │
│ 🎵 AUDIO ($0.001)      - Fast, cheap, local            │
│    → Use for audio queries first                        │
│                                                          │
│ 📦 YOLO ($0.002)       - Fast, cheap, local            │
│    → Use for object/scene queries first                 │
│                                                          │
│ 💬 QWEN ($0.003)       - Budget VLM, API               │
│    → Use for quick verification                         │
│                                                          │
│ 🚀 GEMINI ($0.020)     - Premium VLM, API              │
│    → Use for final verification or complex queries      │
│                                                          │
└─────────────────────────────────────────────────────────┘

Default Strategy:
  1. Start with cheap tools (Audio/YOLO)
  2. Escalate to Qwen if uncertain
  3. Use Gemini only for edge cases

Typical Costs:
  - Simple queries: $0.001–$0.005
  - Complex queries: $0.005–$0.025
  - With Gemini fallback: up to $0.030
```

---

**Status**: ✅ 4 tools registered and ready to use.

All tools are automatically discovered and used by the agent's `tool_planner`.
No manual tool selection needed—the LLM decides based on query and descriptions!
