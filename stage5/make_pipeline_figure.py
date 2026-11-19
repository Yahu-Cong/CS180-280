"""Presentation figure: the pipeline steps from
object_height_consistency_spec.md Sec 2-5, on a controlled synthetic scene
so the geometry is exact, labeled with real numbers from
ohc.geometry.camera_height_ratio / log_height_and_variance (not fabricated).
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(__file__))
from ohc.geometry import (unit, vertical_vp, horizon_line, horizon_point_on_line,
                           camera_height_ratio, log_height_and_variance)

INK = "#1E293B"
MUTED = "#64748B"
BG = "#FFFFFF"
HORIZON = "#F59E0B"
OBJ_A = "#2563EB"
OBJ_B = "#16A34A"
OBJ_C = "#DC2626"
RESIDUAL = "#DC2626"

plt.rcParams.update({"font.family": "sans-serif", "font.size": 12, "text.color": INK})

# --- synthetic scene setup: a tilted camera, three floor-standing objects ---
K = np.array([[500.0, 0, 320.0], [0, 500.0, 240.0], [0, 0, 1.0]])
pitch = np.radians(-14.0)
R = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]]) \
    @ np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]])
cam_height = 1.55


def project(world_pt):
    p_cam = R @ (np.asarray(world_pt) - np.array([0.0, cam_height, 0.0]))
    if p_cam[2] <= 1e-6:
        return None
    ph = K @ p_cam
    return ph[:2] / ph[2]


g = R @ np.array([0.0, -1.0, 0.0])
vz = vertical_vp(K, g)
lh = horizon_line(K, g)

objects_world = [
    ("toilet", 0.75, (-1.6, 3.5), OBJ_A),
    ("refrigerator", 1.75, (1.2, 5.0), OBJ_B),
    ("chair", 0.90, (-0.3, 8.5), OBJ_C),  # farther -> noisier/base near horizon
]

obj_results = []
# fixed, small per-object pixel offsets simulating realistic mask-extraction
# noise, so the aggregate panel shows a non-trivial dispersion rather than
# the exact-zero residual a perfectly noiseless synthetic scene would give.
pixel_noise = {"toilet": (0.0, 0.0), "refrigerator": (1.5, -2.0), "chair": (-3.0, 6.0)}
for name, h_true, (x, z), color in objects_world:
    b_img = project((x, 0.0, z))
    t_img = project((x, h_true, z)) + np.array(pixel_noise[name])
    c_img = horizon_point_on_line(b_img, vz, lh)
    direction = unit(t_img - b_img)
    ratio = camera_height_ratio(b_img, t_img, c_img, vz, direction)
    logH, var = log_height_and_variance(np.log(h_true), 0.1, ratio, b_img, t_img, c_img,
                                         direction, sigma_px=2.0, sigma_hz=1.0)
    obj_results.append(dict(name=name, b=b_img, t=t_img, c=c_img, color=color,
                             logH=logH, var=var, H=np.exp(logH)))

mu = np.average([o["logH"] for o in obj_results], weights=[1 / o["var"] for o in obj_results])
chi2_nu = np.sum([(o["logH"] - mu) ** 2 / o["var"] for o in obj_results]) / (len(obj_results) - 1)

fig, axes = plt.subplots(1, 4, figsize=(21, 6))
fig.patch.set_facecolor(BG)


def draw_scene(ax, highlight_idx=None):
    ax.set_xlim(0, 640)
    ax.set_ylim(480, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    a, b_, c_ = lh
    x0, x1 = 0, 640
    y0, y1 = -(a * x0 + c_) / b_, -(a * x1 + c_) / b_
    ax.plot([x0, x1], [y0, y1], color=HORIZON, lw=2, ls="--", zorder=1)
    ax.text(645, y1, "horizon", color=HORIZON, fontsize=10, va="center")
    for i, o in enumerate(obj_results):
        lw = 4 if highlight_idx in (None, i) else 1.5
        alpha = 1.0 if highlight_idx in (None, i) else 0.3
        ax.plot([o["b"][0], o["t"][0]], [o["b"][1], o["t"][1]], color=o["color"], lw=lw, alpha=alpha,
                 solid_capstyle="round", zorder=3)
        ax.scatter(*o["b"], color=o["color"], s=40, zorder=4, alpha=alpha)


# Step 1: camera
ax = axes[0]
draw_scene(ax)
ax.set_title("1. Camera calibration\n(GeoCalib: K, gravity)", fontsize=14, fontweight="bold", pad=14)
legend = [Line2D([0], [0], color=HORIZON, lw=2, ls="--", label="horizon $l_h$")]
ax.legend(handles=legend, loc="lower left", frameon=False, fontsize=9)

# Step 2: detect + filter floor-standing objects
ax = axes[1]
draw_scene(ax)
ax.set_title("2. Detect + filter\nfloor-standing objects", fontsize=14, fontweight="bold", pad=14)
for o in obj_results:
    ax.text(o["b"][0], o["b"][1] + 18, o["name"], color=o["color"], fontsize=9, ha="center", fontweight="bold")

# Step 3: per-object camera height via cross-ratio
ax = axes[2]
focus = obj_results[0]
draw_scene(ax, highlight_idx=0)
ax.set_title("3. Per-object camera height\n(cross-ratio)", fontsize=14, fontweight="bold", pad=14)
ax.scatter(*focus["c"], color=RESIDUAL, marker="x", s=60, zorder=5)
ax.plot([focus["b"][0], focus["c"][0]], [focus["b"][1], focus["c"][1]], color=RESIDUAL, lw=1, ls=":", zorder=2)
ax.text(focus["c"][0] + 8, focus["c"][1], "c (on horizon)", color=RESIDUAL, fontsize=9)
ax.text(focus["b"][0] - 60, focus["b"][1] + 35,
        f"H = {focus['H']:.2f} m\n(true: {objects_world[0][1]:.2f} m object,\ncam {cam_height:.2f} m)",
        fontsize=10, bbox=dict(boxstyle="round,pad=0.4", fc="#F1F5F9", ec="none"))

# Step 4: aggregate -> dispersion
ax = axes[3]
ax.set_xlim(-0.5, len(obj_results) - 0.5)
ax.axis("off")
ax.set_title("4. Aggregate: dispersion\nacross objects", fontsize=14, fontweight="bold", pad=14)
mu_h = np.exp(mu)
ax.axhline(mu_h, color=MUTED, lw=1.5, ls="--", zorder=1)
ax.text(len(obj_results) - 0.5, mu_h, f"  weighted median = {mu_h:.2f} m", color=MUTED, fontsize=9, va="center")
for i, o in enumerate(obj_results):
    err = np.sqrt(o["var"]) * o["H"]
    ax.errorbar(i, o["H"], yerr=err, fmt="o", color=o["color"], markersize=10, capsize=5, lw=2)
    ax.text(i, o["H"] + err + 0.08, o["name"], ha="center", fontsize=9, color=o["color"])
ax.set_ylim(0, max(o["H"] + np.sqrt(o["var"]) * o["H"] for o in obj_results) + 0.5)
ax.text(len(obj_results) / 2 - 0.5, -0.35, f"$\\chi^2_\\nu$ = {chi2_nu:.2f}\n(higher = more dispersed = predicted generated)",
        ha="center", fontsize=10.5, color=INK,
        bbox=dict(boxstyle="round,pad=0.4", fc="#F1F5F9", ec="none"))

fig.suptitle("Object-height consistency: method pipeline", fontsize=19, fontweight="bold", y=1.05)
fig.tight_layout()
out_path = os.path.join(os.path.dirname(__file__), "pipeline_overview.png")
fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor=BG)
print("saved", out_path)
