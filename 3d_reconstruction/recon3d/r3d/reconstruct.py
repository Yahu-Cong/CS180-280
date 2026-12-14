"""Stage 1: MoGe-2 reconstruction (point map, mask, normals) and GeoCalib gravity for one image.

    rec = Reconstructor(cfg)
    out = rec(path)      # dict: points (H, W, 3) metres, mask (H, W), normals (H, W, 3), gravity (3,)

Camera frame is OpenCV (x right, y down, z forward). `gravity` is GeoCalib's `vec3d` as returned. Despite the name it
points UP in this frame (level camera: about (0, -1, 0); floor normals agree), so the rotation uses -gravity.
Needs a CUDA GPU.
"""
import numpy as np
from PIL import Image


class Reconstructor:
    def __init__(self, cfg):
        import torch
        from geocalib import GeoCalib
        from moge.model.v2 import MoGeModel

        self.torch, self.cfg = torch, cfg
        self.moge = MoGeModel.from_pretrained(cfg["models"]["reconstruction"]).cuda().eval()
        self.geocalib = GeoCalib().cuda()

    def __call__(self, path):
        torch = self.torch
        torch.manual_seed(self.cfg["models"]["seed"])           # same random numbers for every image
        img = np.asarray(Image.open(path).convert("RGB"))
        x = torch.from_numpy(img).float().cuda().permute(2, 0, 1) / 255.0
        with torch.no_grad():
            out = self.moge.infer(x)                            # points are +inf outside the mask
            gravity = self.geocalib.calibrate(self.geocalib.load_image(path).cuda())["gravity"].vec3d[0]
        mask = out["mask"].cpu().numpy().astype(bool)
        points = out["points"].float().cpu().numpy()
        mask &= np.isfinite(points).all(-1)
        points = np.where(mask[..., None], points, 0.0).astype(np.float32)
        normals = out["normal"].float().cpu().numpy() if "normal" in out else np.zeros_like(points)
        return dict(points=points, mask=mask, normals=normals.astype(np.float16),
                    gravity=gravity.float().cpu().numpy())
