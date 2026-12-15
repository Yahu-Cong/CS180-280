"""Five small schematics of the hand-written geometric rules, one PNG each (square, white background)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle, FancyArrowPatch
from PIL import Image

INK, MUTED, FILL = "#1F2937", "#6B7280", "#E5E7EB"
GOOD, BAD = "#0D9488", "#C0392B"
OUT = "img/"


def canvas():
    fig, ax = plt.subplots(figsize=(3, 3), dpi=220)
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.subplots_adjust(0, 0, 1, 1); fig.savefig(OUT + name, facecolor="white")
    plt.close(fig)
    Image.open(OUT + name).convert("RGB").save(OUT + name)


def arrow(ax, p, q, color, lw=2.2, style="-|>", ms=14, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, linestyle=ls))


# 1. Object-height consistency: each floor-standing object of known size implies a camera height (horizon)
fig, ax = canvas()
ax.add_patch(Polygon([[0, 0.5], [10, 0.5], [10, 3.2], [0, 3.2]], color=FILL))           # floor
ax.add_patch(Rectangle((1.0, 1.4), 1.6, 3.4, fc="white", ec=INK, lw=2))                    # fridge
ax.add_patch(Rectangle((6.3, 1.0), 1.4, 1.9, fc="white", ec=INK, lw=2))                    # toilet
ax.plot([0.3, 4.6], [5.6, 5.6], color=GOOD, lw=2, ls=(0, (4, 3)))
ax.plot([5.4, 9.7], [8.0, 8.0], color=BAD, lw=2, ls=(0, (4, 3)))
arrow(ax, (3.1, 1.4), (3.1, 5.6), GOOD, style="<|-|>")
arrow(ax, (8.2, 1.0), (8.2, 8.0), BAD, style="<|-|>")
ax.text(0.3, 5.85, "camera 1.4 m", fontsize=10.5, color=GOOD, fontweight="bold")
ax.text(5.4, 8.25, "camera 2.2 m", fontsize=10.5, color=BAD, fontweight="bold")
save(fig, "rule_height.png")

# 2. Wall-corner reprojection: fit a plane to each wall; their intersection should hit the visible corner
fig, ax = canvas()
ax.add_patch(Polygon([[0.5, 1.5], [4.8, 0.8], [4.8, 9.2], [0.5, 8.5]], fc=FILL, ec=INK, lw=1.5))
ax.add_patch(Polygon([[4.8, 0.8], [9.5, 1.8], [9.5, 8.2], [4.8, 9.2]], fc="#F3F4F6", ec=INK, lw=1.5))
ax.plot([4.8, 4.8], [0.8, 9.2], color=INK, lw=3)                                            # visible corner
ax.plot([5.7, 5.4], [0.5, 9.5], color=BAD, lw=2.2, ls=(0, (5, 3)))                         # predicted corner
arrow(ax, (4.9, 5.0), (5.5, 5.0), BAD, style="<|-|>", ms=10, lw=1.6)
ax.text(2.6, 4.9, "wall A\nplane", ha="center", fontsize=10, color=MUTED)
ax.text(7.5, 4.9, "wall B\nplane", ha="center", fontsize=10, color=MUTED)
ax.text(5.9, 0.0, "fitted", fontsize=10, color=BAD)
ax.text(4.6, 0.0, "seen", fontsize=10, color=INK, ha="right")
save(fig, "rule_corner.png")

# 3. Collinearity across occluders: a straight edge hidden by an object should resume on the same line
fig, ax = canvas()
ax.plot([0.3, 3.4], [2.6, 4.4], color=INK, lw=3)                                           # visible left piece
ax.plot([6.6, 9.7], [6.7, 8.5], color=INK, lw=3)                                           # visible right piece (offset)
ax.plot([3.4, 6.6], [4.4, 6.25], color=GOOD, lw=2, ls=(0, (4, 3)))                         # where it should continue
ax.add_patch(Rectangle((3.4, 2.0), 3.2, 5.6, fc=FILL, ec=INK, lw=2))                       # occluding object
ax.text(5.0, 2.4, "object", ha="center", fontsize=10.5, color=MUTED)
arrow(ax, (6.75, 6.3), (6.75, 6.65), BAD, style="<|-|>", ms=8, lw=1.6)
ax.text(7.0, 5.7, "offset", fontsize=10.5, color=BAD, fontweight="bold")
save(fig, "rule_line.png")

# 4. Depth-normal agreement: normal implied by depth vs normal predicted from the image
fig, ax = canvas()
xs = np.linspace(0.5, 9.5, 60)
ax.fill_between(xs, 0.5, 2.6 + 0.9 * np.sin(xs / 2.2), color=FILL)
ax.plot(xs, 2.6 + 0.9 * np.sin(xs / 2.2), color=INK, lw=2.2)
p = (5.0, 2.6 + 0.9 * np.sin(5.0 / 2.2))
arrow(ax, p, (4.4, 8.0), GOOD)
arrow(ax, p, (7.4, 7.3), BAD)
ax.text(1.0, 8.6, "from depth", fontsize=10.5, color=GOOD, fontweight="bold")
ax.text(6.7, 8.0, "from image", fontsize=10.5, color=BAD, fontweight="bold")
ax.text(5.1, 5.0, "angle", fontsize=10.5, color=INK)
ax.text(5, 1.2, "surface", ha="center", fontsize=10, color=MUTED)
save(fig, "rule_normals.png")

# 5. Texture vs. surface orientation: a tiled patch, rectified to a head-on view, should be a regular grid
fig, ax = canvas()
quad = np.array([[0.4, 1.5], [4.2, 2.3], [4.2, 7.7], [0.4, 8.5]])                          # perspective patch
ax.add_patch(Polygon(quad, fc=FILL, ec=INK, lw=1.8))
for t in np.linspace(0, 1, 5)[1:-1]:
    a = quad[0] + t * (quad[1] - quad[0]); b = quad[3] + t * (quad[2] - quad[3])
    ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=1)
    a = quad[0] + t * (quad[3] - quad[0]); b = quad[1] + t * (quad[2] - quad[1])
    ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=1)
arrow(ax, (4.6, 5.0), (5.9, 5.0), MUTED)
ax.add_patch(Rectangle((6.2, 2.9), 3.4, 3.4, fc="white", ec=INK, lw=1.8))
for t in np.linspace(0, 1, 5)[1:-1]:
    ax.plot([6.2 + 3.4 * t] * 2, [2.9, 6.3], color=INK, lw=1)
    ax.plot([6.2, 9.6], [2.9 + 3.4 * t] * 2, color=INK, lw=1)
ax.text(2.3, 0.4, "tiles in view", ha="center", fontsize=10, color=MUTED)
ax.text(7.9, 1.9, "rectified", ha="center", fontsize=10, color=MUTED)
save(fig, "rule_texture.png")
print("ok")
