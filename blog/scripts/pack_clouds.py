import base64
import json
import sys
from pathlib import Path

import numpy as np


def pack(path):
    with np.load(path) as data:
        stride = max(1, data["rgb"].shape[0] // 256)
        mask = data["mask"][::stride, ::stride].astype(bool)
        xyz = data["points"][::stride, ::stride][mask]
        rgb = data["rgb"][::stride, ::stride][mask]
    keep = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] <= np.percentile(xyz[:, 2], 99))
    xyz, rgb = xyz[keep], rgb[keep]
    xyz -= (xyz.min(axis=0) + xyz.max(axis=0)) / 2
    xyz *= 32000 / np.abs(xyz).max()
    coords = xyz.astype("<i2").view(np.uint8)
    return base64.b64encode(np.column_stack((coords, rgb)).tobytes()).decode()


clouds = [pack(path) for path in sys.argv[1:]]
Path(__file__).resolve().parents[1].joinpath("clouds.js").write_text(
    "const clouds = " + json.dumps(clouds, indent=2) + ";\n"
)
