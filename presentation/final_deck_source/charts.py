import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Arial", "font.size": 15, "axes.edgecolor": "#D1D5DB", "axes.labelcolor": "#4B5563",
                     "xtick.color": "#4B5563", "ytick.color": "#1F2937", "axes.spines.top": False, "axes.spines.right": False})
INK, MUTED, GRID = "#1F2937", "#6B7280", "#E5E7EB"
TEAL, GRAY, AMBER, RED, BLUE = "#0D9488", "#B8BEC6", "#D97706", "#C0392B", "#2E75B6"
OUT = "img/"

def hbar(fname, labels, vals, colors, size, xlim, title, chance=True, fmt="{:.2f}", ticks=None, label_col=None, title_size=15):
    fig, ax = plt.subplots(figsize=size, dpi=200)
    y = range(len(labels))[::-1]
    ax.barh(list(y), vals, color=colors, height=0.62, edgecolor="white", linewidth=2)
    for yi, v in zip(y, vals):
        if label_col is not None:   # fixed value column right of the plot, clear of reference lines
            ax.text(label_col, yi, fmt.format(v), va="center", ha="left", color=INK, fontsize=15, fontweight="bold", clip_on=False)
        elif v >= 0:
            ax.text(v + (xlim[1]-xlim[0])*0.012, yi, fmt.format(v), va="center", ha="left", color=INK, fontsize=15, fontweight="bold")
        else:                       # negative bar: label inside, next to the zero line
            ax.text(v / 2, yi, fmt.format(v), va="center", ha="center", color="white", fontsize=15, fontweight="bold")
    ax.set_yticks(list(y)); ax.set_yticklabels(labels, fontsize=15)
    ax.set_xlim(*xlim); ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", labelsize=12)
    if ticks is not None: ax.set_xticks(ticks)
    ax.grid(axis="x", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    if chance:
        ax.axvline(0.5, color=MUTED, linestyle=(0, (4, 3)), linewidth=1.5)
        ax.text(0.5, len(labels) - 0.45, "chance (0.50)", color=MUTED, fontsize=12, ha="center", va="bottom")
    fig.suptitle(title, x=0.02, y=0.98, ha="left", color=INK, fontsize=title_size)
    fig.tight_layout(); fig.savefig(OUT + fname, facecolor="white", pil_kwargs={}); plt.close(fig)

hbar("chart_rules.png",
     ["Object-height consistency", "Wall-corner reprojection", "Collinearity across occluders", "Depth–normal agreement", "Texture vs. surface*"],
     [0.45, 0.49, 0.50, 0.52, 0.59], [GRAY]*5, (6.6, 4.6), (0, 1), "Pooled test AUROC", ticks=[0, .25, .5, .75, 1], label_col=1.03)

hbar("chart_controls.png",
     ["Six depth statistics\n(scene size, depth range)", "Same 3D model,\nrandom weights", "3D model pretrained on\npoint clouds only (Sonata)",
      "Ours: MoGe-2\nreconstruction", "Ours: different depth\nmodel (Depth Anything V2)"],
     [0.618, 0.771, 0.870, 0.888, 0.884], [GRAY, GRAY, TEAL, TEAL, TEAL], (7.4, 5.1), (0, 1), "Pooled test AUROC", fmt="{:.3f}", ticks=[0, .25, .5, .75, 1], label_col=1.03)

hbar("chart_attribution.png",
     ["Floors", "Slanted / curved surfaces", "Walls & vertical surfaces", "Depth edges (object outlines)", "Tables & counters"],
     [2.04, 1.22, 0.44, 0.17, -1.11], [RED, RED, RED, RED, BLUE], (6.4, 3.4), (-1.5, 2.6),
     "Extra push toward “generated” per point ($\\times 10^{-4}$)", chance=False, fmt="{:+.2f}", title_size=13)

# grouped columns: test vs FLUX
import numpy as np
labs = ["Six depth\nstatistics", "3D model,\nrandom weights", "Ours\n(MoGe-2)", "Ours (Depth\nAnything V2)"]
test = [0.618, 0.771, 0.888, 0.884]; flux = [0.512, 0.685, 0.773, 0.796]
fig, ax = plt.subplots(figsize=(7.6, 5.1), dpi=200)
x = np.arange(len(labs)); w = 0.36
b1 = ax.bar(x - w/2 - 0.01, test, w, color=TEAL, edgecolor="white", linewidth=2, label="Original test set")
b2 = ax.bar(x + w/2 + 0.01, flux, w, color=AMBER, edgecolor="white", linewidth=2, label="FLUX (never seen)")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.015, f"{b.get_height():.2f}", ha="center", va="bottom", color=INK, fontsize=14, fontweight="bold")
ax.axhline(0.5, color=MUTED, linestyle=(0, (4, 3)), linewidth=1.5, label="chance (0.50)")
ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=14); ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 1.05); ax.set_yticks([0, .25, .5, .75, 1]); ax.tick_params(axis="y", labelsize=12)
ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
ax.legend(loc="upper left", frameon=False, fontsize=13, ncol=3, bbox_to_anchor=(0, 1.08))
ax.set_title("AUROC", loc="left", color=INK, fontsize=15, pad=30)
fig.tight_layout(); fig.savefig(OUT + "chart_flux.png", facecolor="white"); plt.close(fig)
print("ok")

from PIL import Image
import glob
for f in glob.glob(OUT + "chart_*.png"):
    Image.open(f).convert("RGB").save(f)
