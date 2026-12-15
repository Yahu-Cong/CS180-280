import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams.update({"font.family": "Arial", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#D1D5DB"})
INK, GRID, RED, BLUE = "#1F2937", "#E5E7EB", "#C0392B", "#2E75B6"
data = {
    "sd3":  {"Walls": 4.29, "Floor": 0.30, "Slanted/curved": -0.18, "Depth edges": -0.57},
    "real": {"Walls": -4.40, "Floor": -0.34, "Tables/counters": -0.93, "Slanted/curved": -0.78, "Depth edges": -1.74},
}
for tag, d in data.items():
    fig, ax = plt.subplots(figsize=(2.9, 1.9), dpi=220)
    labs = list(d)[::-1]; vals = [d[k] for k in labs]
    ax.barh(labs, vals, color=[RED if v > 0 else BLUE for v in vals], height=0.6, edgecolor="white", linewidth=1.5)
    for i, v in enumerate(vals):
        ax.text(v + (0.15 if v >= 0 else -0.15), i, f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right", fontsize=11, color=INK, fontweight="bold")
    ax.axvline(0, color="#9CA3AF", lw=1)
    ax.set_xlim(-7, 6.5); ax.set_xticks([-4, 0, 4]); ax.tick_params(labelsize=8.5, length=0)
    ax.tick_params(axis="y", labelsize=11, colors=INK)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.spines["left"].set_visible(False)
    fig.tight_layout(); fig.savefig(f"img/probe_{tag}_bars.png", facecolor="white"); plt.close(fig)
    Image.open(f"img/probe_{tag}_bars.png").convert("RGB").save(f"img/probe_{tag}_bars.png")
print("ok")
