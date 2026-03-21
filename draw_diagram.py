"""
Draws a clean VASTRA agent execution diagram.
Minimal style, clear arrows, linear progression.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(10, 20))
ax.set_xlim(0, 10)
ax.set_ylim(0, 20)
ax.axis("off")
fig.patch.set_facecolor("#0f1117")
ax.set_facecolor("#0f1117")

# Palette: just two tones + white
BLUE = "#4f8ef7"
DIM = "#555e75"
WHITE = "#e8eaf0"
GREY = "#8a8fa8"
NODE_BG = "#1a1e2e"
BORDER = "#2e3450"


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
ax.text(5, 19.4, "VASTRA Agent", ha="center", fontsize=18,
        fontweight="bold", color=WHITE)
ax.text(5, 19.0, "Cost-Aware Video Retrieval Pipeline", ha="center",
        fontsize=10, color=GREY)

# ── Nodes (top to bottom, evenly spaced) ─────────────────────────────────
cx = 5

# 1. User Query
box(cx, 18.0, 4.0, 0.7, "User Query", border=DIM)

# 2. Embedding Search
box(cx, 16.5, 5.5, 0.8,
    "Embedding Similarity Search",
    subtitle="query + descriptions → top-20 candidates",
    border=BLUE)

# 3. Tool Planner
box(cx, 14.8, 5.5, 1.0,
    "tool_planner",
    subtitle="LLM generates up to 5 paths · each path = 1+ tools",
    border=BLUE)

# 4. Tool Executor (large block)
ex_y = 10.6
ex_h = 6.0
outer = FancyBboxPatch((1.5, ex_y - ex_h/2), 7, ex_h,
                        boxstyle="round,pad=0.12",
                        facecolor="#12151d", edgecolor=BORDER,
                        linewidth=1.5, linestyle="--", zorder=1)
ax.add_patch(outer)
ax.text(2.0, ex_y + ex_h/2 - 0.35, "tool_executor", ha="left",
        fontsize=11, fontweight="bold", color=WHITE)
ax.text(2.0, ex_y + ex_h/2 - 0.7,
        "For each candidate, execute paths in cheapest-first order:",
        ha="left", fontsize=8.5, color=GREY)

# Example paths inside executor (each path = 1+ tools)
py = ex_y + 1.6
paths_example = [
    ("Path 1", "[audio]", "1 cheap tool"),
    ("Path 2", "[yolo]", "1 complementary tool"),
    ("Path 3", "[audio, yolo]", "combine modalities"),
    ("Path 4", "[yolo, vlm_qwen]", "add cheap VLM"),
    ("Path 5", "[audio, yolo, vlm_gemini]", "full expensive sweep"),
]
for i, (path, tools, note) in enumerate(paths_example):
    sy = py - i * 0.95
    # Step box
    rect = FancyBboxPatch((2.2, sy - 0.22), 5.2, 0.44,
                          boxstyle="round,pad=0.06",
                          facecolor=NODE_BG, edgecolor=BORDER,
                          linewidth=1.5, zorder=3)
    ax.add_patch(rect)
    ax.text(2.4, sy, f"{path}:  {tools}", ha="left", va="center",
            fontsize=9, color=WHITE, zorder=4, family="monospace")
    ax.text(7.2, sy, note, ha="left", va="center",
            fontsize=8, color=DIM, fontstyle="italic", zorder=4)

    # Arrow + early-stop check between paths
    if i < len(paths_example) - 1:
        arrow(4.8, sy - 0.22, 4.8, sy - 0.73)
        ax.text(5.0, sy - 0.48, "score < 0.80?", ha="left", va="center",
                fontsize=7.5, color=GREY, fontstyle="italic")

# 5. Re-ranker
box(cx, 6.0, 5.5, 0.9,
    "re_ranker",
    subtitle="Sort by best tool score · LLM tie-break · select top-K",
    border=BLUE)

# 6. Results
box(cx, 4.3, 4.5, 0.7, "Top-K Results + Costs", border=DIM)

# ── Main flow arrows ──────────────────────────────────────────────────────
arrow(cx, 17.65, cx, 16.9)      # query → search
arrow(cx, 16.1, cx, 15.3)       # search → planner
arrow(cx, 14.3, cx, ex_y + ex_h/2)  # planner → executor
arrow(cx, ex_y - ex_h/2, cx, 6.45)  # executor → re_ranker
arrow(cx, 5.55, cx, 4.65)       # re_ranker → results

# ── Footer note ───────────────────────────────────────────────────────────
ax.text(5, 3.2, "Score = max(all tool match_scores per video)", ha="center",
        fontsize=9.5, fontweight="bold", color=WHITE)
ax.text(5, 2.75, "Each path runs 1+ tools · already-run tools are skipped automatically",
        ha="center", fontsize=8.5, color=GREY)
ax.text(5, 2.35, "Early stop: if best_score ≥ 0.80, skip remaining (costlier) paths",
        ha="center", fontsize=8.5, color=GREY)
ax.text(5, 1.95, "Tools: Audio AST (local) · YOLO (local) · Qwen VLM (API) · Gemini VLM (API)",
        ha="center", fontsize=8.5, color=GREY)

plt.tight_layout()
plt.savefig("agent_diagram.png", dpi=180, bbox_inches="tight",
            facecolor="#0f1117")
print("Saved agent_diagram.png")
