"""
Draws a clean VASTRA agent execution diagram.
Minimal style, clear arrows, linear progression.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(10, 18))
ax.set_xlim(0, 10)
ax.set_ylim(0, 18)
ax.axis("off")
fig.patch.set_facecolor("#0f1117")
ax.set_facecolor("#0f1117")

# Palette
BLUE = "#4f8ef7"
DIM = "#555e75"
WHITE = "#e8eaf0"
GREY = "#8a8fa8"
NODE_BG = "#1a1e2e"
BORDER = "#2e3450"
GREEN = "#4fce7f"


def box(x, y, w, h, title, subtitle="", border=BLUE):
    rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                          boxstyle="round,pad=0.12",
                          facecolor=NODE_BG, edgecolor=border,
                          linewidth=2, zorder=3)
    ax.add_patch(rect)
    ty = y + (0.15 if subtitle else 0)
    ax.text(x, ty, title, ha="center", va="center",
            fontsize=11, fontweight="bold", color=WHITE, zorder=4)
    if subtitle:
        ax.text(x, y - 0.22, subtitle, ha="center", va="center",
                fontsize=8.5, color=GREY, zorder=4)


def arrow(x1, y1, x2, y2, label=""):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=DIM,
                                lw=2, mutation_scale=15), zorder=2)
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx + 0.15, my, label, ha="left", va="center",
                fontsize=8.5, color=GREY, fontstyle="italic")


# ── Title ──────────────────────────────────────────────────────────────────
ax.text(5, 17.4, "VASTRA Agent", ha="center", fontsize=18,
        fontweight="bold", color=WHITE)
ax.text(5, 17.0, "Similarity-Based Tool Selection Pipeline", ha="center",
        fontsize=10, color=GREY)

# ── Nodes (top to bottom) ─────────────────────────────────────────────────
cx = 5

# 1. User Query
box(cx, 16.2, 4.0, 0.7, "User Query", border=DIM)

# 2. Embedding Search
box(cx, 14.7, 5.5, 0.8,
    "Embedding Similarity Search",
    subtitle="query + descriptions → top-20 candidates",
    border=BLUE)

# 3. Tool Selector (with similarity detail)
ts_y = 12.6
ts_h = 2.2
outer_ts = FancyBboxPatch((1.2, ts_y - ts_h/2), 7.6, ts_h,
                           boxstyle="round,pad=0.12",
                           facecolor="#12151d", edgecolor=GREEN,
                           linewidth=2, zorder=1)
ax.add_patch(outer_ts)
ax.text(cx, ts_y + ts_h/2 - 0.35, "tool_selector", ha="center",
        fontsize=11, fontweight="bold", color=WHITE)
ax.text(cx, ts_y + ts_h/2 - 0.7,
        "Embed query + tool descriptions → cosine similarity → pick top-k",
        ha="center", fontsize=8.5, color=GREY)

# Example similarity scores
tools_example = [
    ("audio",      "0.42", True),
    ("yolo",       "0.38", True),
    ("vlm_qwen",   "0.32", False),
    ("vlm_gemini", "0.30", False),
]
start_y = ts_y - 0.15
for i, (name, sim, selected) in enumerate(tools_example):
    sy = start_y - i * 0.35
    color = GREEN if selected else DIM
    marker = "  ✓ selected" if selected else ""
    ax.text(3.0, sy, f"{name:<15} sim={sim}", ha="left", va="center",
            fontsize=9, color=color, zorder=4, family="monospace")
    if marker:
        ax.text(7.0, sy, marker, ha="left", va="center",
                fontsize=8, color=GREEN, fontweight="bold", zorder=4)

# 4. Tool Executor
ex_y = 8.8
ex_h = 3.0
outer_ex = FancyBboxPatch((1.2, ex_y - ex_h/2), 7.6, ex_h,
                           boxstyle="round,pad=0.12",
                           facecolor="#12151d", edgecolor=BLUE,
                           linewidth=2, zorder=1)
ax.add_patch(outer_ex)
ax.text(cx, ex_y + ex_h/2 - 0.35, "tool_executor", ha="center",
        fontsize=11, fontweight="bold", color=WHITE)
ax.text(cx, ex_y + ex_h/2 - 0.7,
        "Run selected tools on every candidate video",
        ha="center", fontsize=8.5, color=GREY)

# Inner: show two tool blocks
tool_block_y = ex_y + 0.1
for i, (tname, desc) in enumerate([
    ("audio", "Audio AST → detect sounds → LLM relevance"),
    ("yolo", "YOLOv8 → detect objects → LLM relevance"),
]):
    by = tool_block_y - i * 0.9
    rect = FancyBboxPatch((2.0, by - 0.25), 6.0, 0.5,
                          boxstyle="round,pad=0.06",
                          facecolor=NODE_BG, edgecolor=BORDER,
                          linewidth=1.5, zorder=3)
    ax.add_patch(rect)
    ax.text(2.3, by, f"{tname}:", ha="left", va="center",
            fontsize=9, color=GREEN, zorder=4, family="monospace",
            fontweight="bold")
    ax.text(4.0, by, desc, ha="left", va="center",
            fontsize=8.5, color=GREY, zorder=4)
    if i == 0:
        arrow(cx, by - 0.25, cx, by - 0.65)

# Confidence note
ax.text(cx, ex_y - ex_h/2 + 0.3,
        "confidence = max(match_score) across all tools",
        ha="center", fontsize=8.5, color=WHITE, fontstyle="italic")

# 5. Re-ranker
box(cx, 5.8, 5.5, 0.9,
    "re_ranker",
    subtitle="Sort candidates by confidence descending → select top-K",
    border=BLUE)

# 6. Results
box(cx, 4.2, 4.5, 0.7, "Top-K Results + Costs", border=DIM)

# ── Main flow arrows ──────────────────────────────────────────────────────
arrow(cx, 15.85, cx, 15.1)         # query → search
arrow(cx, 14.3, cx, ts_y + ts_h/2) # search → selector
arrow(cx, ts_y - ts_h/2, cx, ex_y + ex_h/2)  # selector → executor
arrow(cx, ex_y - ex_h/2, cx, 6.25)  # executor → re_ranker
arrow(cx, 5.35, cx, 4.55)           # re_ranker → results

# ── Footer notes ─────────────────────────────────────────────────────────
ax.text(5, 3.2, "No LLM calls for planning or ranking — pure embeddings + scores",
        ha="center", fontsize=9.5, fontweight="bold", color=WHITE)
ax.text(5, 2.75, "Tool selection: cosine similarity between query and tool descriptions",
        ha="center", fontsize=8.5, color=GREY)
ax.text(5, 2.35, "Tools: Audio AST (local) · YOLO (local) · Qwen VLM (API) · Gemini VLM (API)",
        ha="center", fontsize=8.5, color=GREY)

plt.tight_layout()
plt.savefig("agent_diagram.png", dpi=180, bbox_inches="tight",
            facecolor="#0f1117")
print("Saved agent_diagram.png")
