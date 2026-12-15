"""Rotation helper and a quick multi-view render of one MoGe-2 point cloud.

Usage: python render_pc.py points.npz out.png
(points.npz comes from moge_reconstruct.py)
"""
import sys
import numpy as np
from PIL import Image


def rot(yaw, pitch):
    """Rotation about the vertical axis (yaw), then the horizontal axis (pitch), in degrees.
    Camera frame is OpenCV: x right, y down, z forward."""
    y, p = np.radians(yaw), np.radians(pitch)
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return Rx @ Ry


def render(npz, yaw, pitch, size=520, splat=2):
    """Orthographic render with a painter's-order z-buffer, points colored by the image."""
    d = np.load(npz)
    P = d['points'].reshape(-1, 3)
    m = d['mask'].reshape(-1).astype(bool)
    C = d['rgb'].reshape(-1, 3)
    P, C = P[m], C[m]
    keep = P[:, 2] < np.percentile(P[:, 2], 98)  # drop the farthest 2% (stray far points)
    P, C = P[keep], C[keep]
    Q = (P - np.median(P, 0)) @ rot(yaw, pitch).T
    ext = np.percentile(np.abs(Q[:, :2]), 99.5) * 1.08
    u = ((Q[:, 0] / ext) * 0.5 + 0.5) * (size - 1)
    v = ((Q[:, 1] / ext) * 0.5 + 0.5) * (size - 1)
    img = np.full((size, size, 3), 255, np.uint8)
    o = np.argsort(-Q[:, 2])  # far first, near points overwrite
    for du in range(splat):
        for dv in range(splat):
            uu = np.clip(u[o].astype(int) + du, 0, size - 1)
            vv = np.clip(v[o].astype(int) + dv, 0, size - 1)
            img[vv, uu] = C[o]
    return Image.fromarray(img)


if __name__ == '__main__':
    npz, out = sys.argv[1], sys.argv[2]
    d = np.load(npz)
    views = [Image.fromarray(d['rgb']).resize((520, 520)), render(npz, 50, -25), render(npz, 0, 75)]
    canvas = Image.new('RGB', (520 * 3 + 20, 520), 'white')
    for i, v in enumerate(views):
        canvas.paste(v, (i * 530, 0))
    canvas.save(out)
