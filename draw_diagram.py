"""
Draws a clean, simple VASTRA agent execution diagram.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(11, 18))
ax.set_xlim(0, 11)
ax.set_ylim(0, 18)
ax.axis("off")
fig.patch.set_facecolor("#0f1117")
ax.set_facecolor("#0f1117")

C = {
    "bg":      "#0f1117",
    "node":    "#1e2230",
    "accent":  "#4f8ef7",
    "green":   "#3ecf8e",
    "orange":  "#f7944f",
    "red":     "#f75f5f",
    "purple":  "#9b7ff7",
    "text":    "#e8eaf0",
    "sub":     "#8a8fa8",
    "border":  "#2e3450",
}


def box(ax, x, y, w, h, title, subtitle="", color=C["accent"]):
    rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                          boxstyle="round,pad=0.1",
                          facecolor=C["node"], edgecolor=color,
                          linewidth=2, zorder=3)
    ax.add_patch(rect)
    ty = y + (0.15 if subtitle else 0)
    ax.text(x, ty, title, ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=color, zorder=4)
    if subtitle:
        ax.text(x, y - 0.22, subtitle, ha="center", va="center",
                fontsize=8, color=C["sub"], zorder=4)


def diamond(ax, x, y, w, h, label, color=C["orange"]):
    pts = [(x, y+h/2), (x+w/2, y), (x, y-h/2), (x-w/2, y)]
    ax.add_patch(plt.Polygon(pts, closed=True,
                             facecolor=C["node"], edgecolor=color,
                             linewidth=2, zorder=3))
    ax.text(x, y, label, ha="center", va="center",
            fontsize=9.5, fontweight="bold", color=color, zorder=4)


def arrow(ax, x1, y1, x2, y2, label="", color=C["accent"]):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color,
                                lw=1.8, mutation_scale=14), zorder=2)
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        offset_x = 0.15 if x2 >= x1 else -0.15
        ax.text(mx + offset_x, my, label, ha="left" if x2 >= x1 else "right",
                va="center", fontsize=8.5, color=color, fontweight="bold")


# ── Title ─────────────────────────────────────────────────────────────────────
ax.text(5.5, 17.5, "VASTRA Agent", ha="center", fontsize=16,
        fontweight="bold", color=C["text"])
ax.text(5.5, 17.1, "Cost-Aware Video Retrieval", ha="center",
        fontsize=10, color=C["sub"])

# ── Nodes ─────────────────────────────────────────────────────────────────────
box(ax, 5.5, 16.3, 4.0, 0.65, "User Query", color=C["text"])

box(ax, 5.5, 15.2, 5.0, 0.7,
    "Similarity Search",
    subtitle="Embed query + descriptions → top 20 candidates",
    color=C["accent"])

box(ax, 5.5, 13.95, 5.0, 0.75,
    "query_analyzer",
    subtitle="Score descriptions · detect audio query",
    color=C["accent"])

diamond(ax, 5.5, 12.85, 4.2, 0.75, "≥ 5 confident?")

# Fast path
box(ax, 9.2, 12.85, 2.6, 0.6, "Finalize", subtitle="Skip tools", color=C["green"])

box(ax, 5.5, 11.7, 5.0, 0.75,
    "tool_planner",
    subtitle="Assign cheapest tool per uncertain video",
    color=C["accent"])

diamond(ax, 5.5, 10.65, 4.0, 0.7, "Tools assigned?")

# No tools path
box(ax, 9.2, 10.65, 2.6, 0.6, "Skip ahead", subtitle="No tools needed", color=C["green"])

# tool_executor dashed box
exec_rect = FancyBboxPatch((2.2, 8.35), 6.6, 1.95,
                           boxstyle="round,pad=0.1",
                           facecolor="#13171f", edgecolor=C["border"],
                           linewidth=1.5, linestyle="--", zorder=1)
ax.add_patch(exec_rect)
ax.text(2.6, 10.18, "tool_executor", ha="left", fontsize=9,
        fontweight="bold", color=C["accent"])

box(ax, 4.3, 9.5, 2.8, 0.65,
    "Audio AST",
    subtitle="Local · classify sounds",
    color=C["purple"])

box(ax, 4.3, 8.75, 2.8, 0.6,
    "Reasoning LLM",
    subtitle="match_score: 0–1",
    color=C["purple"])

diamond(ax, 4.3, 8.0, 2.8, 0.6, "match_score ≥ 0.8?")

box(ax, 8.0, 8.75, 2.8, 0.75,
    "VLM",
    subtitle="16 frames · match score",
    color=C["red"])

box(ax, 5.5, 7.0, 5.0, 0.75,
    "re_ranker",
    subtitle="Fuse match_scores · LLM final ordering",
    color=C["accent"])

box(ax, 5.5, 5.9, 4.0, 0.65, "Top-5 Results", color=C["green"])

# ── Arrows ────────────────────────────────────────────────────────────────────
arrow(ax, 5.5, 15.97, 5.5, 15.55)
arrow(ax, 5.5, 14.85, 5.5, 14.32)
arrow(ax, 5.5, 13.57, 5.5, 13.22)

# Router 1: YES → finalize
arrow(ax, 7.6, 12.85, 7.9, 12.85, label="YES", color=C["green"])
# finalize curves down to results
ax.annotate("", xy=(5.5, 6.22), xytext=(9.2, 12.54),
            arrowprops=dict(arrowstyle="-|>", color=C["green"],
                            lw=1.6, mutation_scale=13,
                            connectionstyle="arc3,rad=-0.35"), zorder=2)

# Router 1: NO → tool_planner
arrow(ax, 5.5, 12.47, 5.5, 12.07, label="NO", color=C["orange"])

arrow(ax, 5.5, 11.32, 5.5, 11.0)

# Router 2: YES → tool_executor
arrow(ax, 5.5, 10.3, 5.5, 10.3, color=C["orange"])
arrow(ax, 5.5, 10.3, 5.5, 9.82, label="YES", color=C["orange"])

# Router 2: NO → skip
arrow(ax, 7.5, 10.65, 7.9, 10.65, label="NO", color=C["green"])
ax.annotate("", xy=(8.0, 7.37), xytext=(9.2, 10.34),
            arrowprops=dict(arrowstyle="-|>", color=C["green"],
                            lw=1.5, mutation_scale=12,
                            connectionstyle="arc3,rad=0.35"), zorder=2)

# Audio AST → LLM
arrow(ax, 4.3, 9.17, 4.3, 9.05)

# LLM → decision
arrow(ax, 4.3, 8.45, 4.3, 8.3)

# Decision YES (resolved)
ax.annotate("", xy=(3.1, 7.37), xytext=(3.25, 7.97),
            arrowprops=dict(arrowstyle="-|>", color=C["green"],
                            lw=1.5, mutation_scale=12), zorder=2)
ax.text(2.6, 7.7, "YES", ha="center", fontsize=8.5,
        color=C["green"], fontweight="bold")

# Decision NO → VLM
arrow(ax, 5.7, 8.0, 7.9, 8.55, label="NO", color=C["red"])

# VLM → re_ranker
ax.annotate("", xy=(6.5, 7.37), xytext=(8.0, 8.37),
            arrowprops=dict(arrowstyle="-|>", color=C["red"],
                            lw=1.5, mutation_scale=12,
                            connectionstyle="arc3,rad=0.2"), zorder=2)

# tool_executor → re_ranker
arrow(ax, 5.5, 8.35, 5.5, 7.37)

# re_ranker → results
arrow(ax, 5.5, 6.62, 5.5, 6.22)

# ── Legend ────────────────────────────────────────────────────────────────────
items = [
    (C["accent"],  "LLM node"),
    (C["purple"],  "Audio pipeline"),
    (C["red"],     "VLM (expensive)"),
    (C["green"],   "Fast / resolved"),
    (C["orange"],  "Decision"),
]
lx, ly = 0.2, 5.5
ax.text(lx, ly, "Legend", fontsize=9, fontweight="bold", color=C["text"])
for i, (col, lbl) in enumerate(items):
    y = ly - 0.42 - i * 0.38
    r = FancyBboxPatch((lx, y - 0.11), 0.28, 0.22,
                       boxstyle="round,pad=0.03",
                       facecolor=C["node"], edgecolor=col,
                       linewidth=1.5, zorder=5)
    ax.add_patch(r)
    ax.text(lx + 0.42, y, lbl, ha="left", va="center",
            fontsize=8, color=C["sub"])

plt.tight_layout()
plt.savefig("agent_diagram.png", dpi=180, bbox_inches="tight",
            facecolor=C["bg"])
print("Saved agent_diagram.png")
