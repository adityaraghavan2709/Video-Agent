"""
Tool implementations with explicit cost tracking.

Tool costs (approximate):
  - audio_ast:  ~$0.001  (local model, negligible compute cost placeholder)
  - vlm_openrouter: ~$0.01–$0.05 per call depending on model chosen
"""

from __future__ import annotations
import os
import base64
import json
from pathlib import Path
from typing import Any

import httpx

# ── Cost constants ────────────────────────────────────────────────────────────
COST_AUDIO_AST = 0.001      # per video (local inference, just tracking)
COST_VLM_OPENROUTER = 0.02  # per video (adjust to your chosen model's pricing)


# ── Tool 1: OpenRouter heavy VLM ─────────────────────────────────────────────

def call_vlm_openrouter(
    video_path: str,
    query: str,
    model: str = "qwen/qwen3.5-flash-02-23",   # swap to any vision model on OpenRouter
    frame_count: int = 8,
) -> dict[str, Any]:
    """
    Extracts evenly-spaced frames from a video, sends them to a VLM via
    OpenRouter, and returns a relevance analysis.

    Returns:
        {
          "analysis": str,        # model's detailed reasoning
          "relevant": bool,       # model's verdict
          "confidence": float,    # 0.0–1.0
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
                        "Examine the video frames below and determine whether this video "
                        "matches the query. "
                        "Respond ONLY with valid JSON: "
                        '{"analysis": "<reasoning>", "relevant": true|false, "confidence": 0.0-1.0}'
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
    content = resp.json()["choices"][0]["message"]["content"]

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        # graceful fallback if model didn't follow JSON instruction
        parsed = {"analysis": content, "relevant": False, "confidence": 0.0}

    parsed["cost"] = COST_VLM_OPENROUTER
    return parsed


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
    audio_keywords: list[str],
) -> dict[str, Any]:
    """
    Extracts audio from the video, runs MIT's Audio Spectrogram Transformer
    (MIT/ast-finetuned-audioset-10-10-0.4593) to classify the audio, then checks
    whether any of the requested audio_keywords appear in the top predictions.

    Returns:
        {
          "top_labels": [{"label": str, "score": float}, ...],
          "matched_keywords": [str, ...],
          "best_match_score": float,   # 0.0 if no match
          "present": bool,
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

    matched_keywords = []
    best_score = 0.0
    kw_lower = [kw.lower() for kw in audio_keywords]

    for entry in top_labels:
        label_lower = entry["label"].lower()
        for kw in kw_lower:
            if kw in label_lower or label_lower in kw:
                matched_keywords.append(entry["label"])
                best_score = max(best_score, entry["score"])

    return {
        "top_labels": top_labels[:5],
        "matched_keywords": matched_keywords,
        "best_match_score": best_score,
        "present": best_score > 0.5,
        "cost": COST_AUDIO_AST,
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
