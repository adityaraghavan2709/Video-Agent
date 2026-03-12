"""
Generate ~200-word descriptions for all videos in test_videos/
using Gemini 1.5 Flash via OpenRouter with native video and audio processing.
Saves results to descriptions.json
"""

import os
import base64
import json
import httpx
from pathlib import Path

OPENROUTER_API_KEY = os.environ["OPENROUTER_API_KEY"]
# Using Gemini 1.5 Flash for fast, cost-effective multimodal processing
MODEL = "google/gemini-2.5-flash"   
VIDEO_DIR = Path("test_videos")
OUTPUT_FILE = Path("descriptions.json")


def describe_video(video_path: Path) -> str:
    # Read the entire video file and encode to base64
    with open(video_path, "rb") as video_file:
        video_data = video_file.read()
    
    base64_video = base64.b64encode(video_data).decode("utf-8")
    video_url = f"data:video/mp4;base64,{base64_video}"

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "You are a video description assistant. "
                        "Watch this short video clip and listen to its audio. "
                        "Write a concise but detailed description of the video in exactly ~200 words. "
                        "Cover: what is happening, who/what is in the scene, setting, actions, audio, "
                        "notable visual details, and any visible text or objects. "
                        "Be factual and specific."
                    ),
                },
                {
                    "type": "video_url",
                    "video_url": {"url": video_url}
                }
            ],
        }
    ]

    # Increased timeout significantly because uploading full base64 videos 
    # takes longer than sending a few compressed JPEG frames.
    resp = httpx.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        },
        json={"model": MODEL, "messages": messages},
        timeout=120, 
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def main():
    videos = sorted(VIDEO_DIR.glob("*.mp4"))
    print(f"Found {len(videos)} videos in {VIDEO_DIR}/\n")

    # Load existing results so we can resume if interrupted
    if OUTPUT_FILE.exists():
        with open(OUTPUT_FILE) as f:
            descriptions: dict = json.load(f)
        print(f"Resuming — {len(descriptions)} already done.\n")
    else:
        descriptions = {}

    for i, video_path in enumerate(videos, 1):
        vid_id = video_path.stem
        if vid_id in descriptions:
            print(f"[{i}/{len(videos)}] Skipping {vid_id} (already done)")
            continue

        print(f"[{i}/{len(videos)}] Describing {vid_id} ... ", end="", flush=True)
        try:
            desc = describe_video(video_path)
            descriptions[vid_id] = desc
            print(f"done ({len(desc.split())} words)")
        except Exception as e:
            print(f"ERROR: {e}")
            descriptions[vid_id] = f"ERROR: {e}"

        # Save after each video so progress is never lost
        with open(OUTPUT_FILE, "w") as f:
            json.dump(descriptions, f, indent=2)

    print(f"\nAll done. Descriptions saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
