"""Stage 2: embed one point cloud with a frozen Concerto or Sonata encoder (package `point-transformer-v3`).

    enc = Encoder("concerto")                       # released weights
    enc = Encoder("concerto", random_seed=0)        # experiment R: same architecture, untrained weights
    v = enc(coord, normal, color)                   # (2 * D,): mean || max of the per-point features

`coord` is (N, 3) metres in a z-up frame, `normal` (N, 3), `color` (N, 3) in 0-255 or None (zeros are passed,
as the package documents for Concerto). The package grid-samples the cloud itself (`grid_size`).
"""
import numpy as np

from .cloud import pool_mean_max


class Encoder:
    def __init__(self, preset, grid_size=0.02, random_seed=None):
        import point_transformer_v3 as ptv3
        import torch

        self.torch, self.grid_size = torch, grid_size
        if random_seed is None:
            self.model = ptv3.load(preset)
        else:                                                    # same architecture, random weights
            torch.manual_seed(random_seed)
            self.model = ptv3.PointTransformerV3.from_preset(preset).cuda().eval()

    def __call__(self, coord, normal, color=None):
        n = len(coord)
        color = np.zeros((n, 3), np.float32) if color is None else color
        with self.torch.no_grad():
            feat = self.model.embed(coord.astype(np.float32), color.astype(np.float32),
                                    normal.astype(np.float32), grid_size=self.grid_size)
        return pool_mean_max(feat.float().cpu().numpy())
