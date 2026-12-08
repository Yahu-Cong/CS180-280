"""CNNDetection / "CNNSpot" (Wang et al., CVPR 2020): ResNet-50 on RGB with blur + JPEG augmentation.

    python cnnspot.py --data-root DATA --out results [--init scratch|imagenet] [--limit 4]

Trained on our train split only; val picks the epoch; test is evaluated once. Writes cnnspot_<init>_*.csv.
"""
import argparse
import io

import numpy as np
from common import load_config, load_images, load_split, save_results
from PIL import Image
from scipy.ndimage import gaussian_filter
from train_utils import predict, random_crop_flip, train_classifier


def blur_jpeg_augment(cfg):
    """Random crop and flip, then (with probability 0.5 each) Gaussian blur and JPEG recompression."""
    c, crop = cfg["cnnspot"], cfg["train"]["crop"]

    def augment(img, rng):
        img = np.ascontiguousarray(random_crop_flip(img, crop, rng))
        if rng.random() < c["blur_prob"]:
            sigma = rng.uniform(*c["blur_sigma"])
            img = np.stack([gaussian_filter(img[..., k], sigma) for k in range(3)], -1)
        if rng.random() < c["jpeg_prob"]:
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="jpeg", quality=int(rng.integers(*c["jpeg_quality"])))
            img = np.asarray(Image.open(buf).convert("RGB"))
        return img
    return augment


def main(data_root, out, cfg, limit=0, init="scratch"):
    import torch
    import torchvision
    meta = load_split(data_root, limit)
    imgs = load_images(meta, data_root)
    weights = "IMAGENET1K_V1" if init == "imagenet" else None
    net = torchvision.models.resnet50(weights=weights)
    net.fc = torch.nn.Linear(2048, 1)
    net, best = train_classifier(net, imgs, meta.label.values, meta.split.values, blur_jpeg_augment(cfg),
                                 cfg["cnnspot"]["lr"], cfg)
    score = predict(net, imgs, np.arange(len(meta)))
    print(f"best validation AUROC {best:.3f}")
    return save_results(meta, score, out, f"cnnspot_{init}", cfg)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--init", default="scratch", choices=["scratch", "imagenet"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config()
    main(a.data_root, a.out, cfg, a.limit, a.init)
