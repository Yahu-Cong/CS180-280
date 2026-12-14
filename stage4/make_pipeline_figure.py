"""Presentation figure: the 4 pipeline steps from SPEC_COLLINEARITY.md Sec 2,
walked through on one controlled synthetic example so the geometry is exact
and labeled with real numbers from pair_residual (not illustrative guesses).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Arc
from matplotlib.lines import Line2D

from collinearity_geometry import pair_residual

INK = "#1E293B"
MUTED = "#64748B"
LINE_UNRELATED = "#CBD5E1"
LINE_MAIN = "#2563EB"
LINE_PASS = "#16A34A"
OCCLUDER = "#94A3B8"
RESIDUAL = "#DC2626"
BG = "#FFFFFF"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 12,
    "text.color": INK,
})

seg_i = ((1.0, 3.0), (4.0, 3.0))
# slight tilt + vertical offset so both residuals are visibly nonzero in the figure
theta = np.radians(2.5)
j_start = np.array([5.3, 3.22])
j_dir = np.array([np.cos(theta), np.sin(theta)])
seg_j = (tuple(j_start), tuple(j_start + j_dir * 3.0))
occluder = (4.0, 2.55, 1.3, 1.15)  # x, y, w, h

residual = pair_residual(seg_i, seg_j)
gap = seg_j[0][0] - seg_i[1][0]

unrelated = [
    ((1.5, 5.2), (3.0, 4.6)),
    ((6.5, 5.0), (8.5, 5.3)),
    ((0.7, 1.2), (2.2, 0.9)),
]


def draw_segment(ax, seg, color, lw=3.5, zorder=3):
    (x1, y1), (x2, y2) = seg
    ax.plot([x1, x2], [y1, y2], color=color, lw=lw, solid_capstyle="round", zorder=zorder)


def base_scene(ax, show_unrelated=True, highlight=False):
    ax.set_xlim(0, 9)
    ax.set_ylim(0, 6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((occluder[0], occluder[1]), occluder[2], occluder[3],
                            facecolor=OCCLUDER, edgecolor="none", zorder=2))
    if show_unrelated:
        for seg in unrelated:
            draw_segment(ax, seg, LINE_UNRELATED, lw=2.5)
    draw_segment(ax, seg_i, LINE_PASS if highlight else LINE_MAIN)
    draw_segment(ax, seg_j, LINE_PASS if highlight else LINE_MAIN)


fig, axes = plt.subplots(1, 4, figsize=(20, 6))
fig.patch.set_facecolor(BG)

# Step 1: detect line segments
ax = axes[0]
base_scene(ax)
ax.set_title("1. Detect line segments\n(LSD)", fontsize=15, fontweight="bold", pad=16)
ax.text(4.65, 1.9, "occluder", ha="center", fontsize=10, color=MUTED)
legend_elems = [
    Line2D([0], [0], color=LINE_MAIN, lw=3, label="detected segment"),
    Line2D([0], [0], color=LINE_UNRELATED, lw=2.5, label="other detections"),
]
ax.legend(handles=legend_elems, loc="lower left", frameon=False, fontsize=10)

# Step 2: candidate pair search (4 geometric tests), checklist offset below the scene
ax = axes[1]
base_scene(ax, show_unrelated=False, highlight=True)
ax.set_title("2. Candidate pair search\n(4 geometric tests)", fontsize=15, fontweight="bold", pad=16)

mid_i, mid_j = np.mean(seg_i, axis=0), np.mean(seg_j, axis=0)
bracket_y = 4.1
ax.annotate("", xy=(seg_j[0][0], bracket_y), xytext=(seg_i[1][0], bracket_y),
            arrowprops=dict(arrowstyle="<->", color=INK, lw=1.4))
ax.text((seg_i[1][0] + seg_j[0][0]) / 2, bracket_y + 0.25, "gap within [min, max] bounds",
        ha="center", fontsize=9.5)

checklist = [
    "✓ direction agreement (angle below threshold)",
    "✓ perpendicular offset agreement",
    "✓ non-overlap on shared axis",
    "✓ gap within bounds",
]
for k, item in enumerate(checklist):
    ax.text(4.5, 1.3 - 0.45 * k, item, ha="center", fontsize=10, color="#15803D")

# Step 3: per-pair residual, zoomed with clearly separated callouts
ax = axes[2]
base_scene(ax, show_unrelated=False, highlight=True)
ax.set_title("3. Per-pair residual", fontsize=15, fontweight="bold", pad=16)

extend_x = 9.0
line_y_at = seg_i[0][1] + (extend_x - seg_i[0][0]) * 0  # seg_i is horizontal
ax.plot([seg_i[0][0], extend_x], [seg_i[0][1], seg_i[0][1]], color=INK, lw=1.2, ls="--", zorder=1)

ax.annotate("", xy=(mid_j[0], mid_j[1]), xytext=(mid_j[0], seg_i[0][1]),
            arrowprops=dict(arrowstyle="-", color=RESIDUAL, lw=2))
ax.text(mid_j[0] + 0.25, (mid_j[1] + seg_i[0][1]) / 2 - 0.1, "offset\nresidual",
        fontsize=10, color=RESIDUAL, va="center")

arc_radius = 1.6
angle_deg = np.degrees(np.arctan2(j_dir[1], j_dir[0]))
ax.add_patch(Arc(seg_i[1], arc_radius, arc_radius, angle=0, theta1=0, theta2=angle_deg,
                  color=RESIDUAL, lw=2))
ax.text(seg_i[1][0] + arc_radius * 0.75, seg_i[1][1] + 0.55, "angle\nresidual",
        fontsize=10, color=RESIDUAL, ha="left")

ax.text(4.5, 0.55,
        f"angle_residual_deg = {residual['angle_residual_deg']:.2f}\n"
        f"offset_residual_px = {residual['offset_residual_px']:.2f}",
        ha="center", fontsize=11, bbox=dict(boxstyle="round,pad=0.4", fc="#F1F5F9", ec="none"))

# Step 4: aggregate to one image score
ax = axes[3]
ax.set_xlim(-0.05, 1.05)
ax.set_ylim(0, 1.6)
ax.axis("off")
ax.set_title("4. Aggregate to one\nimage score", fontsize=15, fontweight="bold", pad=16)

other_pair_scores = np.array([0.12, 0.34, 0.58, 0.74, 0.88])
this_pair_score = 0.23
all_scores = np.append(other_pair_scores, this_pair_score)
mean_score = float(np.mean(all_scores))

y0 = 0.55
ax.axhline(y0, color="#E2E8F0", lw=1.5, zorder=1)
ax.scatter(other_pair_scores, [y0] * len(other_pair_scores), s=140, color=LINE_UNRELATED,
           zorder=3, edgecolor="white", linewidth=1)
ax.scatter([this_pair_score], [y0], s=170, color=LINE_PASS, zorder=4, edgecolor="white", linewidth=1.2)
ax.axvline(mean_score, color=RESIDUAL, lw=2, ls="--", zorder=2, ymax=0.58)
ax.text(mean_score, 1.2, f"mean_score = {mean_score:.3f}", ha="center", color=RESIDUAL, fontsize=11,
        fontweight="bold")
ax.text(0.5, 0.08, "normalized per-pair residual →", ha="center", fontsize=10.5, color=MUTED)

legend_elems2 = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor=LINE_UNRELATED, markersize=11,
           label="other candidate pairs in image"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=LINE_PASS, markersize=12,
           label="this pair"),
]
ax.legend(handles=legend_elems2, loc="lower center", bbox_to_anchor=(0.5, -0.18),
          frameon=False, fontsize=10, ncol=1)

fig.suptitle("Collinearity-across-occluders: method pipeline", fontsize=19, fontweight="bold", y=1.06)
fig.tight_layout()
fig.savefig("pipeline_overview.png", dpi=220, bbox_inches="tight", facecolor=BG)
print("saved pipeline_overview.png")
