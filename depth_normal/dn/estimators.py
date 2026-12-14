"""The three frozen pretrained models: metric depth, camera intrinsics, surface normals.

Needs a CUDA GPU (about 6 GB). Usage:
    est = Estimators(cfg)
    Z, K, N_P = est(path)       # (H, W) metres, (3, 3), (H, W, 3) camera convention
"""
import numpy as np
from PIL import Image

from .geometry import marigold_to_camera


class Estimators:
    def __init__(self, cfg):
        import torch
        from diffusers import MarigoldNormalsPipeline
        from geocalib import GeoCalib
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.cfg = cfg
        self.torch = torch
        self.depth_proc = AutoImageProcessor.from_pretrained(cfg["models"]["depth"])
        self.depth_net = AutoModelForDepthEstimation.from_pretrained(cfg["models"]["depth"]).cuda().eval()
        self.geocalib = GeoCalib().cuda()
        self.normals = MarigoldNormalsPipeline.from_pretrained(
            cfg["models"]["normals"], torch_dtype=torch.float16).to("cuda")

    def __call__(self, path):
        torch, cfg = self.torch, self.cfg
        torch.manual_seed(cfg["models"]["seed"])      # same random numbers for every image -> reproducible maps
        img = Image.open(path).convert("RGB")
        w, h = img.size

        # 1. metric depth (metres), resized back to the image size
        with torch.no_grad():
            x = self.depth_proc(images=img, return_tensors="pt").to("cuda")
            d = self.depth_net(**x).predicted_depth[None]
            Z = torch.nn.functional.interpolate(d, size=(h, w), mode="bilinear",
                                                align_corners=False)[0, 0].float().cpu().numpy()

        # 2. pinhole intrinsics from GeoCalib
        cam = self.geocalib.calibrate(self.geocalib.load_image(path).cuda())["camera"]
        f, c = cam.f[0].cpu().numpy(), cam.c[0].cpu().numpy()
        K = np.array([[f[0], 0, c[0]], [0, f[1], c[1]], [0, 0, 1]], dtype=np.float32)

        # 3. surface normals predicted directly from the image
        gen = torch.Generator("cuda").manual_seed(cfg["models"]["seed"])   # Marigold starts from noise
        out = self.normals(img, num_inference_steps=cfg["models"]["normals_steps"],
                           ensemble_size=cfg["models"]["normals_ensemble"], generator=gen)
        N_raw = np.asarray(out.prediction[0], dtype=np.float32)
        if N_raw.shape[:2] != (h, w):
            N_raw = np.asarray(Image.fromarray(N_raw).resize((w, h)))
        N_P = marigold_to_camera(N_raw, cfg["geometry"]["marigold_to_camera"])
        return Z, K, N_P
