"""
Tool implementations with explicit cost tracking.

Cost hierarchy (cheapest to most expensive):
  1. yolo:          ~$0.00005  (YOLOv8 nano, 3.2M params, local, fastest)
  2. audio_ast:     ~$0.0001   (Audio AST, 83M params, local)
  3. vlm_qwen:      ~$0.00015  (Qwen 3.5 Flash, OpenRouter API, budget)
  4. vlm_gemini:    ~$0.0015   (Gemini 2.5 Flash, OpenRouter API, premium)
"""

from __future__ import annotations
import os
import base64
import json
from pathlib import Path
from typing import Any

import httpx
from langchain_openai import ChatOpenAI

# ── Cost constants ────────────────────────────────────────────────────────────
# Local inference costs (based on model complexity + latency):
#   - YOLO nano: 3.2M params, 3s latency → cheapest
#   - Audio AST: 83M params, 5s latency → cheap but more complex
COST_YOLO = 0.00005                 # per video (YOLOv8 nano, 3.2M params, ~3s)
COST_AUDIO_AST = 0.0001             # per video (Audio AST, 83M params, ~5s)

# ── Per-token pricing (OpenRouter) ───────────────────────────────────────────
# sentence-transformers/all-minilm-l6-v2
_EMBED_INPUT_COST_PER_TOKEN   = 0.005 / 1_000_000

# google/gemini-2.5-flash-lite  (used in audio + yolo LLM judgment)
_FLASH_LITE_INPUT_COST_PER_TOKEN  = 0.10  / 1_000_000
_FLASH_LITE_OUTPUT_COST_PER_TOKEN = 0.40  / 1_000_000

# qwen/qwen3.5-flash-02-23
_QWEN_INPUT_COST_PER_TOKEN   = 0.065 / 1_000_000
_QWEN_OUTPUT_COST_PER_TOKEN  = 0.26  / 1_000_000

# google/gemini-2.5-flash
_FLASH_INPUT_COST_PER_TOKEN  = 0.30  / 1_000_000
_FLASH_OUTPUT_COST_PER_TOKEN = 2.50  / 1_000_000

# Legacy flat constants (kept so graph.py imports don't break; no longer used for billing)
COST_VLM_QWEN   = 0.00015
COST_VLM_GEMINI = 0.0015


def _llm_call_cost(response) -> float:
    """Compute cost of a LangChain LLM response (gemini-2.5-flash-lite) from usage_metadata."""
    usage = getattr(response, "usage_metadata", None) or {}
    input_tokens  = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)
    return (input_tokens  * _FLASH_LITE_INPUT_COST_PER_TOKEN
            + output_tokens * _FLASH_LITE_OUTPUT_COST_PER_TOKEN)


def _httpx_usage_cost(resp_json: dict,
                      input_cost_per_token: float,
                      output_cost_per_token: float) -> float:
    """Compute cost from an OpenRouter httpx chat-completion response JSON."""
    usage = resp_json.get("usage", {})
    input_tokens  = usage.get("prompt_tokens", 0)
    output_tokens = usage.get("completion_tokens", 0)
    return (input_tokens  * input_cost_per_token
            + output_tokens * output_cost_per_token)


def embedding_cost(resp_json: dict) -> float:
    """Compute cost of an OpenRouter embeddings API call."""
    usage = resp_json.get("usage", {})
    input_tokens = usage.get("prompt_tokens", 0)
    return input_tokens * _EMBED_INPUT_COST_PER_TOKEN


# ── LLM for relevance judgment in tools ─────────────────────────────────────────
_llm = ChatOpenAI(
    model="google/gemini-2.5-flash-lite",   # text-only reasoning model
    temperature=0,
    api_key=os.environ.get("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)


# ── Tool 1a: Gemini VLM (Expensive, High Quality) ───────────────────────────

def call_vlm_gemini(
    video_path: str,
    query: str,
    model: str = "google/gemini-2.5-flash",    # High quality but expensive
    frame_count: int = 16,
) -> dict[str, Any]:
    """
    Extracts evenly-spaced frames from a video, sends them to a VLM via
    OpenRouter, and returns a relevance score.

    Returns:
        {
          "match_score": float,   # 0.0–1.0 (0=irrelevant, 1=100% relevant)
          "analysis": str,        # model's detailed reasoning
          "cost": float
        }
    """
    api_key = os.environ["OPENROUTER_API_KEY"]
    frames_b64 = _extract_frames_b64(video_path, frame_count)

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        f"You are a video relevance judge. "
                        f"User query: '{query}'\n\n"
                        "Examine the video frames below and determine how well this video "
                        "matches the query. Respond ONLY with valid JSON: "
                        '{"analysis": "<your reasoning>", "match_score": 0.0-1.0}'
                        "\nWhere match_score is 0.0 (completely irrelevant) to 1.0 (100% relevant)."
                    ),
                },
                *[
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{f}"},
                    }
                    for f in frames_b64
                ],
            ],
        }
    ]

    resp = httpx.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={"model": model, "messages": messages},
        timeout=60,
    )
    resp.raise_for_status()
    resp_json = resp.json()
    content = resp_json["choices"][0]["message"]["content"]

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        # graceful fallback if model didn't follow JSON instruction
        parsed = {"analysis": content, "match_score": 0.0}

    # Ensure match_score is present and valid
    match_score = parsed.get("match_score", 0.0)
    match_score = max(0.0, min(1.0, match_score))  # Clamp to [0, 1]

    return {
        "match_score": match_score,
        "analysis": parsed.get("analysis", ""),
        "cost": _httpx_usage_cost(resp_json, _FLASH_INPUT_COST_PER_TOKEN, _FLASH_OUTPUT_COST_PER_TOKEN),
    }


# ── Tool 1b: Qwen VLM (Cheap, Fast Alternative) ──────────────────────────────

def call_vlm_qwen(
    video_path: str,
    query: str,
    model: str = "qwen/qwen3.5-flash-02-23",  # Fast, cheap model
    frame_count: int = 8,  # Fewer frames to keep it cheap
) -> dict[str, Any]:
    """
    Fast VLM using Qwen via OpenRouter. Cheaper alternative to Gemini.
    Trades some accuracy for cost (good for quick verification).

    Returns:
        {
          "match_score": float,   # 0.0–1.0 (0=irrelevant, 1=100% relevant)
          "analysis": str,        # model's detailed reasoning
          "cost": float
        }
    """
    api_key = os.environ["OPENROUTER_API_KEY"]
    frames_b64 = _extract_frames_b64(video_path, frame_count)

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        f"You are a video relevance judge. "
                        f"User query: '{query}'\n\n"
                        "Examine the video frames below and determine how well this video "
                        "matches the query. Respond ONLY with valid JSON: "
                        '{"analysis": "<your reasoning>", "match_score": 0.0-1.0}'
                        "\nWhere match_score is 0.0 (completely irrelevant) to 1.0 (100% relevant)."
                    ),
                },
                *[
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{f}"},
                    }
                    for f in frames_b64
                ],
            ],
        }
    ]

    resp = httpx.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={"model": model, "messages": messages},
        timeout=60,
    )
    resp.raise_for_status()
    resp_json = resp.json()
    content = resp_json["choices"][0]["message"]["content"]

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        # graceful fallback if model didn't follow JSON instruction
        parsed = {"analysis": content, "match_score": 0.0}

    # Ensure match_score is present and valid
    match_score = parsed.get("match_score", 0.0)
    match_score = max(0.0, min(1.0, match_score))  # Clamp to [0, 1]

    return {
        "match_score": match_score,
        "analysis": parsed.get("analysis", ""),
        "cost": _httpx_usage_cost(resp_json, _QWEN_INPUT_COST_PER_TOKEN, _QWEN_OUTPUT_COST_PER_TOKEN),
    }


def _extract_frames_b64(video_path: str, n: int) -> list[str]:
    """Extract n evenly-spaced frames from video, return as base64 JPEG strings."""
    try:
        import cv2
    except ImportError as e:
        raise ImportError("opencv-python is required for frame extraction: pip install opencv-python") from e

    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        cap.release()
        return []

    indices = [int(i * total / n) for i in range(n)]
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            frames.append(base64.b64encode(buf.tobytes()).decode())
    cap.release()
    return frames


# ── Tool 2: Audio Spectrogram Transformer (AST) ───────────────────────────────

def call_audio_ast(
    video_path: str,
    query: str,
) -> dict[str, Any]:
    """
    Extracts audio from the video, runs MIT's Audio Spectrogram Transformer
    (MIT/ast-finetuned-audioset-10-10-0.4593) to classify the audio, then uses
    an LLM to judge the relevance of detected sounds to the query.

    Returns:
        {
          "match_score": float,      # 0.0–1.0, primary relevance score from LLM
          "reason": str,             # one-sentence explanation
          "top_labels": [{"label": str, "score": float}, ...],  # AST predictions
          "cost": float
        }
    """
    try:
        import torch
        from transformers import AutoFeatureExtractor, ASTForAudioClassification
        import torchaudio
    except ImportError as e:
        raise ImportError(
            "torch, transformers, and torchaudio are required: "
            "pip install torch torchaudio transformers"
        ) from e

    audio_array, sample_rate = _extract_audio(video_path)

    model_name = "MIT/ast-finetuned-audioset-10-10-0.4593"
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
    model = ASTForAudioClassification.from_pretrained(model_name)
    model.eval()

    # AST expects 16kHz mono
    if sample_rate != 16000:
        resampler = torchaudio.transforms.Resample(sample_rate, 16000)
        audio_array = resampler(audio_array)
        sample_rate = 16000

    if audio_array.shape[0] > 1:
        audio_array = audio_array.mean(dim=0, keepdim=True)

    inputs = feature_extractor(
        audio_array.squeeze().numpy(),
        sampling_rate=sample_rate,
        return_tensors="pt",
    )

    with torch.no_grad():
        logits = model(**inputs).logits

    probs = torch.softmax(logits, dim=-1).squeeze()
    top_k = torch.topk(probs, 20)

    id2label = model.config.id2label
    top_labels = [
        {"label": id2label[int(i)], "score": float(probs[int(i)])}
        for i in top_k.indices
    ]

    # ── Step 2: Use LLM to judge relevance of detected sounds to the query ─────
    labels_str = "\n".join(
        f"  {e['label']} (score={e['score']:.2f})"
        for e in top_labels[:5]
    )

    relevance_prompt = f"""Query: "{query}"

The Audio Spectrogram Transformer detected these sounds in the video:
{labels_str}

A label with score >= 0.5 is strongly present in the audio.
Based on these detected sounds, give a match_score: the probability (0.0=definitely not, 1.0=definitely yes) that this video's audio matches the query.

Respond ONLY with valid JSON:
{{"match_score": 0.0-1.0, "reason": "<one sentence>"}}"""

    llm_resp = _llm.invoke(relevance_prompt)
    raw = llm_resp.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    try:
        relevance = json.loads(raw.strip())
    except json.JSONDecodeError:
        # fallback if LLM didn't follow JSON instruction
        relevance = {"match_score": 0.0, "reason": "LLM failed to judge"}

    return {
        "match_score": relevance.get("match_score", 0.0),
        "reason": relevance.get("reason", ""),
        "top_labels": top_labels[:5],
        "cost": COST_AUDIO_AST + _llm_call_cost(llm_resp),
    }


def _extract_audio(video_path: str):
    """Extract audio waveform from video file using torchaudio/ffmpeg backend."""
    try:
        import torchaudio
    except ImportError as e:
        raise ImportError("torchaudio is required: pip install torchaudio") from e

    # torchaudio can read video files directly when ffmpeg backend is available
    waveform, sample_rate = torchaudio.load(video_path)
    return waveform, sample_rate


# ── Tool 3: YOLO Object Detection (Local, Fast) ───────────────────────────────

def call_yolo_detector(video_path: str, query: str) -> dict[str, Any]:
    """
    Detects objects in video frames using YOLOv8 (You Only Look Once).
    Fast local inference for object/scene detection.

    Returns:
        {
          "match_score": float,      # 0.0–1.0, primary relevance score
          "reason": str,             # LLM explanation
          "objects_detected": [str, ...],  # List of detected object names
          "object_counts": dict,     # {"person": 3, "car": 1, ...}
          "cost": float
        }
    """
    try:
        import cv2
        from ultralytics import YOLO
    except ImportError as e:
        raise ImportError(
            "cv2 and ultralytics are required: "
            "pip install opencv-python ultralytics"
        ) from e

    # Load YOLOv8 nano model (fastest, smallest)
    try:
        model = YOLO("yolov8n.pt")  # Will download if not present
    except Exception as e:
        raise RuntimeError(f"Failed to load YOLO model: {e}") from e

    # Extract frames
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {
            "match_score": 0.0,
            "reason": "Could not open video file",
            "objects_detected": [],
            "object_counts": {},
            "cost": COST_YOLO,
        }

    frame_count = 0
    all_objects = {}
    max_frames = 8

    while frame_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        # Run YOLO inference
        try:
            results = model(frame, verbose=False)

            # Extract detected objects
            for r in results:
                if r.boxes is not None and len(r.boxes) > 0:
                    for cls_id in r.boxes.cls:
                        obj_name = model.names[int(cls_id)]
                        all_objects[obj_name] = all_objects.get(obj_name, 0) + 1
        except Exception:
            # Skip frame if inference fails
            pass

        frame_count += 1

    cap.release()

    # Format detected objects for LLM
    if all_objects:
        objects_list = sorted(all_objects.items(), key=lambda x: x[1], reverse=True)
        objects_str = ", ".join([f"{obj}({count}x)" for obj, count in objects_list[:15]])
        top_objects = list(dict(objects_list[:10]).keys())
    else:
        objects_str = "No objects detected"
        top_objects = []

    # Use LLM to judge relevance
    relevance_prompt = f"""
    Query: "{query}"

    Objects detected in video:
    {objects_str}

    Based on the detected objects, give a match_score: the probability (0.0=not relevant, 1.0=very relevant)
    that this video matches the query.

    Consider:
    - Are the detected objects relevant to the query?
    - Do they support or contradict the query?
    - How confident are you?

    Respond ONLY with valid JSON:
    {{"match_score": 0.0-1.0, "reason": "<one sentence>"}}"""

    llm_resp = _llm.invoke(relevance_prompt)
    raw = llm_resp.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    try:
        relevance = json.loads(raw.strip())
    except json.JSONDecodeError:
        relevance = {"match_score": 0.0, "reason": "LLM failed to judge"}

    return {
        "match_score": relevance.get("match_score", 0.0),
        "reason": relevance.get("reason", ""),
        "objects_detected": top_objects,
        "object_counts": dict(sorted(all_objects.items(), key=lambda x: x[1], reverse=True)[:10]),
        "cost": COST_YOLO + _llm_call_cost(llm_resp),
    }
